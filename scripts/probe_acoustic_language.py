#!/usr/bin/env python3
"""Measure where language becomes separable in the frozen acoustic encoder.

Usage: PYTHONPATH=src python scripts/probe_acoustic_language.py --acoustic DIR --speech DIR \
  --tokenizer FILE --golden DIR --out DIR --batches 640
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from eval_ctc_refinement import validation_clips
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.golden import load_clips
from songyan_omni.prompt_router import route_label
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream


def fit(x, y):
    center = x.mean(0)
    z = x-center
    targets = torch.nn.functional.one_hot(y, 4).float()
    intercept = targets.mean(0)
    gram = z.T @ z
    gram.diagonal().add_(.02*gram.diagonal().mean())
    slopes = torch.linalg.solve(gram, z.T @ (targets-intercept))
    return torch.cat([slopes, (intercept-center@slopes)[None]])


def classify(x, weights):
    return (x @ weights[:-1] + weights[-1]).argmax(-1)


def balanced(truth, guess):
    return torch.stack([(guess[truth == i] == i).float().mean() for i in truth.unique()]).mean().item()


@torch.inference_mode()
def run(args):
    corpus = SpeechStream(args.speech, args.batch, seed=764019, workers=4, silence=0., concat=0.,
                          hotwords=0., dense_csw=.4, limit_seconds=18.,
                          speech_shares=dict(cmn=25, csw=31, en=24, regional_cmn=5, yue=15))
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    encoder = speech.encoder
    blocks = [*encoder.encoders0, *encoder.encoders, *encoder.tp_encoders]
    features, handles = defaultdict(list), []

    def hook(depth):
        def observe(_, __, output):
            states, mask = output[:2]
            keep = mask[:, :, 4:].float()
            mean = (keep @ states[:, 4:]).squeeze(1) / keep.sum(2)
            features[depth].append(torch.cat([states[:, 0], mean], dim=1).float())
        return observe

    for i in (4, 10, 18, 26, 34, 42, 50, 60, 70):
        handles.append(blocks[i-1].register_forward_hook(hook(i)))

    def collect():
        x = {i: torch.cat(rows) for i, rows in features.items()}
        features.clear()
        return x

    def evaluate(clips):
        gold, groups = [], []
        for i in range(0, len(clips), args.batch):
            items = clips[i:i+args.batch]
            speech.encode([c.load() for c in items])
            gold.extend(route_label(c.text, c.lang) for c in items)
            groups.extend(c.split for c in items)
        return collect(), torch.tensor(gold, device="cuda"), groups

    try:
        labels = []
        for i in range(args.batches):
            waves, texts, langs, _ = corpus.batch()
            speech.encode(waves)
            labels.extend(route_label(t, l) for t, l in zip(texts, langs, strict=True))
            if (i+1) % 80 == 0:
                print(i+1, dict(Counter(labels)), torch.cuda.max_memory_allocated()/1.e9, flush=True)
        train = collect()
        y = torch.tensor(labels, device="cuda")
    finally:
        corpus.close()
    args.out.mkdir(exist_ok=True, parents=True)
    validation, truth, _ = evaluate(validation_clips(args.speech))
    probes, summaries = {}, {}
    for i, x in train.items():
        probes[i] = fit(x, y)
        pred = classify(validation[i], probes[i])
        summaries[i] = dict(n=len(truth), validation=balanced(truth, pred))
        print(i, "validation", round(summaries[i]["validation"], 4), flush=True)
    # Choose the readout before loading or scoring the evaluation set.
    winner = max(summaries, key=lambda i: summaries[i]["validation"])
    torch.save({i: w.cpu() for i, w in probes.items()}, args.out / "probes.pt")
    clips = [c for c in load_clips(args.golden) if not c.split.startswith("halluc_")]
    held, truth, splits = evaluate(clips)
    for i, w in probes.items():
        pred = classify(held[i], w)
        distribution = {s: torch.bincount(pred[[j for j, k in enumerate(splits) if k == s]], minlength=4).tolist()
                        for s in sorted(set(splits))}
        summaries[i].update(held_out=balanced(truth, pred), splits=distribution)
    report = dict(labels=["mixed", "cmn", "en", "yue"], training=dict(Counter(labels)), selected=winner,
                  results=summaries)
    (args.out / "separation.json").write_text(json.dumps(report, indent=2))
    for h in handles:
        h.remove()
    print("Selected", winner, summaries[winner], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("acoustic", "speech", "tokenizer", "golden", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--batches", type=int, default=640)
    run(p.parse_args())
