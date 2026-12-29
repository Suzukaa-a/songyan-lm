#!/usr/bin/env python3
"""Measure actual top-two decisions for the next symbol, including language switches.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/profile_language_routing.py \
  --model FILE --tokenizer FILE --speech DIR --typing DIR --out FILE [--pairs FILE]
"""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from songyan_omni.language_routing import assign_pairs, language_targets, token_languages
from songyan_omni.mobile import MobileModel, speech_targets
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import SpeechStream, TypingStream, read_record


class RoutingProfile:
    def __init__(self, model):
        self.model = model
        self.device = model.embed.weight.device
        self.lookup = token_languages(model.tok, self.device)
        self.hooks = [layer.moe.register_forward_pre_hook(self.record(i))
                      for i, layer in enumerate(model.net.layers)]
        self.loads = torch.zeros(len(self.hooks), 6, 8, device=self.device)
        self.gates = torch.zeros(len(self.hooks), 6, 5, device=self.device)

    def record(self, layer):
        def observe(moe, args):
            x = args[0].flatten(0, 1).index_select(0, self.positions)
            with torch.autocast(device_type="cuda", enabled=False):
                scores, language = moe.route_scores(x)
                probs = scores.softmax(-1)
                ids = (probs+moe.expert_bias.float()).topk(moe.top_k, sorted=False).indices
                chosen = torch.zeros_like(probs).scatter_(1, ids, 1./moe.top_k)
                self.loads[layer].addmm_(self.condition.T, chosen)
                if language is not None:
                    q = language.softmax(-1)
                    hits = (q.argmax(1) == self.group).float()
                    plain = F.linear(x.float(), moe.router.weight.float()).softmax(-1)
                    free = (plain+moe.expert_bias.float()).topk(moe.top_k, sorted=False).indices
                    changed = (chosen.gather(1, free) == 0).any(1).float()
                    stats = torch.cat((q, hits[:, None], changed[:, None]), 1)
                    self.gates[layer].addmm_(self.condition.T, stats)
        return observe

    def measure(self, batch, languages, memory=None):
        ids, ix, labels = batch
        group, switches, _ = language_targets(self.lookup, languages, ids.shape[1], ix, labels)
        self.positions, self.group = ix, group
        category = group.clamp_min(0) + 3 * switches
        self.condition = F.one_hot(category, 6).float() * (group >= 0)[:, None]
        self.model.net(ids, audio_memory=memory, return_logits=False)

    def finish(self):
        count = self.loads.sum(2, keepdim=True)
        by_language = (self.loads / count.clamp_min(1.)).cpu()
        hits = count[0, :, 0].cpu().long().tolist()
        n = self.model.net.cfg.language_layers
        gate = (self.gates[-n:] / count[-n:].clamp_min(1.)).cpu() if n else None
        self.loads.zero_()
        self.gates.zero_()
        return by_language, hits, gate

    def close(self):
        for hook in self.hooks:
            hook.remove()


def summary(observed, assignments):
    groups = F.one_hot(torch.tensor(assignments), 4).float()
    report = {}
    for name, (loads, counts, gates) in observed.items():
        probability = loads @ groups
        correct = torch.arange(6) % 3
        own = probability[:, torch.arange(6), correct]
        report[name] = {"counts": counts, "selected_fraction": own.mean(0).tolist(),
                        "by_layer": probability.tolist(), "slots": loads.tolist()}
        if gates is not None:
            report[name]["gates"] = gates.tolist()
            print(name, "gate hits", [round(v, 3) for v in gates.mean(0)[:, 3].tolist()],
                  "top2 changed", [round(v, 3) for v in gates.mean(0)[:, 4].tolist()], flush=True)
        print(name, "positions", counts, "share", [round(v, 3) for v in own.mean(0).tolist()], flush=True)
    return report


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    for key in ("model", "tokenizer", "speech", "typing", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batches", type=int, default=48)
    ap.add_argument("--seed", type=int, default=60219)
    opts = ap.parse_args()
    speech = SpeechStream(opts.speech, opts.batch, seed=opts.seed, workers=4, dense_csw=.65,
                          hotwords=0., concat=0., silence=0.,
                          speech_shares=dict(cmn=25, csw=25, en=20, regional_cmn=5, yue=25))
    typing = TypingStream(opts.typing, seed=opts.seed, token_limit=4096)
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    model = MobileModel.from_checkpoint(opts.model, tok).eval().cuda()
    mel = MelExtractor(device)
    profile = RoutingProfile(model)
    observed = {}

    def audio(waves, refs, languages, contexts):
        memory, _, _ = model.from_audio(waves, mel)
        profile.measure(speech_targets(tok, refs, contexts, device), languages, memory)

    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(opts.batches):
                audio(*speech.batch())
            observed["speech_train"] = profile.finish()
            for _ in range(opts.batches):
                ids, ix, labels, languages = typing.batch(opts.batch*4, device, with_groups=True)
                profile.measure((ids, ix, labels), languages)
            observed["typing_train"] = profile.finish()
            independent = list(map(json.loads, (opts.speech/"independent.jsonl").open()))
            independent.sort(key=lambda r: r["duration"])
            for offset in range(0, len(independent), opts.batch):
                batch = independent[offset:offset+opts.batch]
                audio([read_record(opts.speech, r) for r in batch], [r["text"] for r in batch],
                      [r["lang"] for r in batch], [""]*len(batch))
            observed["speech_independent"] = profile.finish()
    finally:
        profile.close()
        speech.close()
    if opts.pairs:
        assignments = json.loads(opts.pairs.read_text())["assignments"]
    else:
        importance = .65*observed["speech_train"][0][:, :3] + .35*observed["typing_train"][0][:, :3]
        assignments = [assign_pairs(weights) for weights in importance]
    report = summary(observed, assignments)
    opts.out.write_text(json.dumps(dict(assignments=assignments, measurements=report), indent=2))


if __name__ == "__main__":
    main()
