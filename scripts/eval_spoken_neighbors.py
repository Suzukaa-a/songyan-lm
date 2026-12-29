#!/usr/bin/env python3
"""Test language-gated nearest-neighbour retrieval using labelled train speech only.

Usage: PYTHONPATH=src python scripts/eval_spoken_neighbors.py --keyboard DIR --acoustic DIR \
    --route FILE --speech DIR --golden DIR --out DIR --steps 32 --preflight
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.acoustic_alignment import pronunciation_posterior
from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps, FrameRoute, reweight
from songyan_omni.golden import load_clips, score
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream
from train_aligned import shares


def aligned(speech, raw, sizes, texts, languages):
    """Give each confident reference position one vote, even across long sounds."""
    seq, keep = speech.targets(texts, sizes)
    if not any(seq):
        return None
    row = torch.as_tensor(keep, device=raw.device)
    post, target, _ = pronunciation_posterior(raw[row], [sizes[i] for i in keep], seq)
    confidence, frames = post.max(dim=1)
    kind = speech.languages[target]
    yue = torch.tensor([languages[i] == 'yue' for i in keep], device=raw.device)
    kind = torch.where(yue[:, None] & (kind == 0), 2, kind)
    valid = (confidence >= .65) & (kind >= 0)
    b, j = valid.nonzero(as_tuple=True)
    return row[b], frames[b, j], target[b, j], kind[b, j]


class Neighbors:
    """Center once on the training bank. Compare a joint and a gated lookup on identical keys."""

    def __init__(self, features, targets, languages, k):
        self.keys = []
        self.labels = []
        self.center = features.mean(0, dtype=torch.float32)
        keys = F.normalize(features.float()-self.center).half()
        for lang in range(3):
            mask = languages == lang
            self.keys.append(keys[mask])
            self.labels.append(targets[mask])
        self.k = min(k, min(map(len, self.keys)))
        if self.k == 0:
            raise ValueError("No labelled examples for one of the languages")

    def search(self, query, route, columns):
        q = F.normalize(query.float()-self.center).half()
        similarities, labels = [], []
        for keys, ids in zip(self.keys, self.labels, strict=True):
            sim, idx = (q @ keys.T).topk(self.k, -1)
            similarities.append(sim.float())
            labels.append(ids[idx])
        sim, ids = torch.stack(similarities, 1), torch.stack(labels, 1)
        joint_sim, indices = sim.flatten(1).topk(self.k, -1)
        joint_ids = ids.flatten(1).gather(1, indices)
        rows = torch.arange(len(q), device=q.device)

        def distribution(values, dest):
            weight = (values/.035).softmax(-1)
            return values.new_zeros((len(q), columns)).scatter_add_(1, dest, weight)

        # Combine evidence from nearby phones with the trained acoustic route.
        density = sim[:, :, :min(self.k, 8)].mean(-1)
        group = (density/.035 + route.float().log_softmax(-1)).argmax(-1)
        return distribution(joint_sim, joint_ids), distribution(sim[rows, group], ids[rows, group])


@torch.no_grad()
def collect(args, speech, taps, stream):
    start = monotonic()
    store = defaultdict(list)
    seconds, kept = 0., 0
    for step in range(1, args.steps+1):
        waves, texts, langs, _ = stream.batch()
        seconds += sum(map(len, waves))/16000
        hidden, _, sizes, _ = speech.encode(waves)
        match = aligned(speech, speech.logits(hidden), sizes, texts, langs)
        if match is None:
            continue
        b, t, labels, kind = match
        kept += len(b)
        store["last"].append(hidden[b,t].half())
        store["middle"].append(taps.states[50][b,t].half())
        store["labels"].append(labels)
        store["kind"].append(kind)
        if step in (1, 16, args.steps) or step % 200 == 0:
            print(json.dumps(dict(step=step, hours=round(seconds/3600,2), retained=kept,
                                  peak_gb=round(torch.cuda.max_memory_allocated()/1.e9,2),
                                  elapsed=round(monotonic()-start,1))), flush=True)
            print("Speech shares", shares(stream.counts), flush=True)
    languages = torch.cat(store.pop("kind"))
    labels = torch.cat(store.pop("labels"))
    print("Entries", languages.bincount().tolist(), "distinct labels", labels.unique().numel(), flush=True)
    return {name:Neighbors(torch.cat(group), labels, languages, args.k) for name,group in store.items()}


@torch.inference_mode()
def evaluate(args, speech, taps, head, bank, clips, stage):
    start = monotonic()
    results, stats = defaultdict(list), defaultdict(list)
    examined = 0
    for i in range(0, len(clips), 12):
        batch = clips[i:i+12]
        hidden, _, sizes, _ = speech.encode([c.load() for c in batch])
        route = head(taps.states, sizes)
        values = reweight(speech.logits(hidden), speech.languages, route)
        best = values.argmax(-1)
        valid = torch.arange(best.size(1), device=best.device)[None] < best.new_tensor(sizes)[:,None]
        row, t = ((speech.languages[best] >= 0) & valid).nonzero(as_tuple=True)
        spoken = values[row, t, 1:]
        pair = spoken.topk(2, -1).values
        uncertain = (pair[:,0]-pair[:,1]) < 3.
        row, t = row[uncertain], t[uncertain]
        base = spoken[uncertain].softmax(-1)
        examined += len(row)
        paths = {"original": best}
        for layer, lookup in bank.items():
            features = hidden if layer == "last" else taps.states[50]
            joint, gated = lookup.search(features[row,t], route[row,t], values.size(-1))
            for name, posterior, weight in (("joint",joint,.25), ("gated",gated,.25), ("strong",gated,.45)):
                path = best.clone()
                path[row,t] = ((1.-weight)*base + weight*posterior[:,1:]).argmax(-1)+1
                paths[layer+"_"+name] = path
        for name, path in paths.items():
            changes = (best != path).sum(1).tolist()
            for p, length, n in zip(path.tolist(), sizes, changes, strict=True):
                results[name].append(speech.tokenizer.decode(collapse_path(p[:length], speech.destination)).strip())
                stats[name].append(dict(changes=n))
    print(stage, "lookups", examined, "peak", round(torch.cuda.max_memory_allocated()/1.e9,2))
    for name, text in results.items():
        if stage == "dev":
            components = score(clips, text)["splits"]
            edits = sum(r.get("errors",0) for r in components.values())
            print(name, edits, {k:r.get("errors") for k,r in components.items()}, flush=True)
        else:
            write_predictions(args.out/name, clips, text, stats[name], monotonic()-start)


def run(args):
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    checkpoint = torch.load(args.keyboard/"keyboard.pt", map_location="cpu", mmap=True, weights_only=True)
    print("Keyboard", checkpoint["step"], checkpoint["spec"]["decoder"], flush=True)
    del checkpoint
    payload = torch.load(args.route, map_location="cpu", weights_only=True)
    head = FrameRoute(**payload["spec"]["middle"]).cuda().eval()
    head.load_state_dict({k.removeprefix("middle."):v for k,v in payload["model"].items() if k.startswith("middle.")})
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    depth = sum(len(m) for m in (speech.encoder.encoders0, speech.encoder.encoders, speech.encoder.tp_encoders))
    print("Route",payload["step"],head.spec,"frozen audio",depth,speech.weight.shape,"full attention LoRA off")
    taps = AcousticTaps(speech.encoder, head.spec["depths"])
    stream = SpeechStream(args.speech, 32, workers=8, seed=1131, silence=0., concat=0., hotwords=0.,
                          limit_seconds=18., speech_shares=dict(cmn=20,csw=24,en=40,regional_cmn=5,yue=11))
    try:
        bank = collect(args, speech, taps, stream)
    finally:
        stream.close()
    dev = validation_clips(args.speech)
    evaluate(args, speech, taps, head, bank, dev[:120] if args.preflight else dev, "dev")
    if not args.preflight:
        evaluate(args, speech, taps, head, bank, load_clips(args.golden), "golden")
    taps.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("keyboard", "acoustic", "speech", "route", "golden", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
