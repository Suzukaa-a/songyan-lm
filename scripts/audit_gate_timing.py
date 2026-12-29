#!/usr/bin/env python3
"""Distinguish wrong script choices from missing acoustic evidence on controlled switches.

Usage: python scripts/audit_gate_timing.py --pool pool --acoustic sense_small \
    --data sourceDev --golden public_eval --base turnRouted/step_001400.pt \
    --shared wholeDepth/step_002500.pt

The positions and languages of the two intact source utterances are known in this
diagnostic. They must never be provided in production or natural-speech scores.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
import math
from pathlib import Path

import torch

from analyze_unified_csw import errors
from audit_whole_switches import pairs
from eval_upper_expert import load_evaluation_trunk
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.frame_route import preferred_script
from songyan_omni.routed_acoustic import acoustic_forward
from train_long_speech import load_detector, detect
from validate_source_speech import conversation


def scripts(pos, boundary, left):
    first = left[:, None]
    return torch.where(pos[None] < boundary[:, None], first, ~first)


def summarize(results, tag, refs, output, voice):
    for text, tokens, ok in zip(output, refs, voice, strict=True):
        results[tag].update(errors(tokens, tokenize_for_mer(text) if ok else []))


def accuracy(counters, layer, prediction, expected, mask):
    for name, subset in (("en", expected), ("zh", ~expected)):
        valid = mask & subset
        values = prediction[valid]
        truth = expected[valid]
        v = counters[layer, name]
        v["n"] += values.numel()
        v["right"] += ((values > 0) == truth).sum().item()
        v["sure"] += (values.abs() > 2).sum().item()


@torch.inference_mode()
def run(args):
    draft, trunk = load_evaluation_trunk(args)
    gate = load_detector(args.pool/"voice.pt")
    examples, _, joined = pairs(list(conversation(args.data, args.golden)))
    joined = sorted((r for r in joined if examples[r[0]][3] != examples[r[1]][3]),
                    key=lambda r: len(examples[r[2]][0]))
    layers, results = defaultdict(Counter), defaultdict(Counter)
    with trunk.attach(draft.speech.encoder) as routes:
        for i in range(0, len(joined), args.batch):
            batch = joined[i:i+args.batch]
            waves = [examples[k][0] for _, _, k in batch]
            refs = [tokenize_for_mer(examples[k][1]) for _, _, k in batch]
            split = torch.tensor([round((len(examples[a][0])+800)/960) for a, _, _ in batch], device="cuda")
            left = torch.tensor([examples[a][3] == "asc_en" for a, _, _ in batch], device="cuda")
            routes.clear()
            z, sizes, h, q = acoustic_forward(draft, waves)
            speech = draft.speech
            voice = (detect(gate, h, q, sizes) >= math.log(.0001/.9999)).tolist()
            pos = torch.arange(z.shape[1], device=z.device)
            expected = scripts(pos, split, left)
            classes = speech.languages[z.argmax(-1)]
            active = (pos[None] < torch.tensor(sizes, device=z.device)[:, None]) & (classes >= 0)
            # Check gates only where the recognizer actually emits a script-bearing token.
            for depth, logits in zip(trunk.spec["layers"], routes, strict=True):
                accuracy(layers, str(depth), logits[..., 1]-logits[..., 0], expected, active)
            route = draft.route(draft.taps.states, sizes)
            accuracy(layers, "frame", preferred_script(route), expected, active)
            accuracy(layers, "readout", torch.where(classes == 1, 1., -1.), expected, active)
            summarize(results, "base", refs, speech.decode(z, sizes), voice)
            # Remove only disallowed spellings. Do not create new spikes or change the voice decision.
            script = speech.languages
            for want_en in (False, True):
                bad = ((script == 1) != want_en) & (script >= 0)
                subset = (expected == want_en) & active & ((classes == 1) != want_en)
                z[subset] = z[subset].masked_fill(bad, -torch.inf)
            summarize(results, "known_script", refs, speech.decode(z, sizes), voice)
            del z, h, q
            with ExitStack() as stack:
                def force(module, inputs, logits):
                    target = torch.stack((~expected, expected), dim=-1)
                    return torch.where(target, 1.75, -1.75).to(logits.dtype)
                for branch in trunk.blocks:
                    hook = branch.gate.register_forward_hook(force)
                    stack.callback(hook.remove)
                routes.clear()
                z, sizes, _, _ = acoustic_forward(draft, waves)
                summarize(results, "known_experts", refs, speech.decode(z, sizes), voice)
                del z
    for depth in sorted({k[0] for k in layers}):
        print("Gate", depth, {lang: (row["n"], round(100*row["right"]/row["n"], 2),
                                     round(100*row["sure"]/row["n"], 2))
                              for (d, lang), row in layers.items() if d == depth}, flush=True)
    for key, r in results.items():
        print("Known", key, r["clips"], "micro", round(100*r["edits"]/r["units"], 3),
              "en_del", r["en_deleted"], "zh_del", r["zh_deleted"], "wrong_script",
              r["en_to_zh"]+r["zh_to_en"], "switch", r["joined_correct"], flush=True)
    draft.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "data", "golden", "base", "shared"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=12)
    run(parser.parse_args())
