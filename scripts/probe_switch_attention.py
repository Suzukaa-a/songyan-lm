#!/usr/bin/env python3
"""Score speech-only attention adjustments without reference cuts or language labels.

Usage: python scripts/probe_switch_attention.py --pool pool --acoustic sense_small \
    --data sourceDev --golden public_eval --base turnRouted/step_001400.pt \
    --shared wholeDepth/step_002500.pt --pairs
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from analyze_unified_csw import errors
from audit_whole_switches import pairs
from eval_upper_expert import load_evaluation_trunk
from songyan_omni.acoustic_prompt import block
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from train_long_speech import load_detector, detect
from validate_source_speech import conversation


def pauses(wave):
    """Return the centers of sustained low-energy regions, in LFR frames."""
    audio = wave[:len(wave)//160*160]
    energy = np.mean(audio.reshape(-1, 160)**2, axis=1)
    quiet = energy < max(1.e-9, .012*np.quantile(energy, .80))
    edges = np.diff(np.pad(quiet.view(np.int8), 1))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return [int(round((a+b)/12)) for a, b in zip(starts, ends)
            if b-a >= 18 and a >= 26 and len(quiet)-b >= 26]


def pause_cost(waves, count, device):
    regions = np.zeros((len(waves), count-4), dtype=np.int32)
    for row, wave in zip(regions, waves):
        for i in pauses(wave):
            row[i:] += 1
    zone = torch.as_tensor(regions, device=device)
    return (zone[:, None] != zone[:, :, None]).float()


def script_cost(gate, valid):
    # Unknown regions should keep their acoustic context. The odds here come
    # from the existing per-frame expert gates, without extra trained weights.
    odds = gate.float().softmax(-1)
    x = (odds[..., 1]-odds[..., 0])*valid
    x = F.avg_pool1d(x[:, None], kernel_size=7, stride=1, padding=3).squeeze(1)
    opposite = (-x.unsqueeze(1)*x.unsqueeze(2)).clamp_min(0.)
    pos = torch.arange(x.shape[1], device=x.device)
    return opposite*((pos[None, :]-pos[:, None]).abs() > 4)


@contextmanager
def adjusted(encoder, routes, mode, penalty):
    """Temporarily affect SANM attention only, leaving padding and convolution intact."""
    state = {}

    def penalty_for(mask, scores):
        idx = len(routes) if mode == "language" else 0
        if idx != state.get("step"):
            if mode == "language":
                cost = script_cost(routes[-1], mask[:, 0, 4:])
            else:
                cost = pause_cost(state["waves"], scores.shape[-1], scores.device)
            state["penalty"] = F.pad(cost, (4, 0, 4, 0)).to(scores.dtype)[:, None]*penalty
            state["step"] = idx
        return state["penalty"]

    with ExitStack() as stack:
        if mode != "baseline":
            for depth in range(37 if mode == "language" else 1, 71):
                att = block(encoder, depth).self_attn
                def bias(value, scores, mask, *args, original=att.forward_attention, **kwargs):
                    return original(value, scores-penalty_for(mask, scores), mask, *args, **kwargs)
                att.forward_attention = bias
                stack.callback(delattr, att, "forward_attention")
        yield state


def measure(ref, hyp, results, base, key):
    target = tokenize_for_mer(ref)
    if not target:
        return
    counts = errors(target, tokenize_for_mer(hyp))
    diff = counts["edits"] - base.setdefault(key, counts["edits"])
    results.update(counts)
    results["sum_mer"] += counts["edits"]/len(target)
    results.update(better=int(diff < 0), worse=int(diff > 0))


@torch.inference_mode()
def run(args):
    draft, trunk = load_evaluation_trunk(args)
    detector = load_detector(args.pool/"voice.pt")
    data = list(conversation(args.data, args.golden))
    cases = [(x[0], x[1], x[3]) for x, _ in data]
    if args.pairs:
        examples, _, merged = pairs(data)
        for a, b, index in merged:
            group = "same" if examples[a][3] == examples[b][3] else "different"
            cases.append((*examples[index][:2], group))
    cases.sort(key=lambda x: len(x[0]))
    baseline = {}
    start = monotonic()
    with trunk.attach(draft.speech.encoder) as routes:
        for case in args.policies:
            name, strength = case.split(":")
            results = defaultdict(Counter)
            with adjusted(draft.speech.encoder, routes, name, float(strength)) as state:
                for i in range(0, len(cases), args.batch):
                    subset = cases[i:i+args.batch]
                    state.clear()
                    state["waves"] = waves = [x[0] for x in subset]
                    routes.clear()
                    z, sizes, h, q = acoustic_forward(draft, waves)
                    if name != "baseline" and "penalty" not in state:
                        raise RuntimeError("The active encoder bypasses SANM score adjustment")
                    voice = detect(detector, h, q, sizes) >= math.log(.0001/.9999)
                    out = draft.speech.decode(z, sizes)
                    for j, ((_, ref, key), hyp, ok) in enumerate(zip(subset, out, voice.tolist(), strict=True)):
                        measure(ref, hyp if ok else "", results[key], baseline, i+j)
                    del z, h, q
            for key, r in sorted(results.items()):
                def rate(num, den):
                    return round(100*r[num]/max(1, r[den]), 3)
                print("Listen", case, key, r["clips"], "macro", rate("sum_mer", "clips"),
                      "micro", rate("edits", "units"), "en_del", rate("en_deleted", "en"),
                      "zh_del", rate("zh_deleted", "zh"), "switch", rate("joined_correct", "transitions"),
                      "better", r["better"], "worse", r["worse"], flush=True)
            print("Finished", case, round(monotonic()-start, 1),
                  "peak", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "data", "golden", "base", "shared"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--pairs", action="store_true")
    p.add_argument("--policies", nargs="+", default=["baseline:0", "language:2", "pause:12", "language:7"])
    run(p.parse_args())
