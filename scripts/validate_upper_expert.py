#!/usr/bin/env python3
"""Check held-out sentences and longer sequences assembled from those same sentences.

Usage: python scripts/validate_upper_expert.py --speech readSpeech --base turnRouted/step_001400.pt \
  --router speechMode/step_000800.pt --pool pool --acoustic sense_small --mixed topMix/step_000900.pt
"""

from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from eval_upper_expert import restore, route_at_trunk
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.routed_acoustic import acoustic_forward
from train_speech_mode import load_trunk
from train_long_speech import load_detector, detect, heldout


@torch.no_grad()
def validate(draft, trunk, experts, router, detector, examples, *, batch=30, predictions=None, mode="normal", query_sink=None):
    # Every model sees the same ordering and padding. Text is read only for scoring.
    groups = defaultdict(list)
    with trunk.attach(draft.speech.encoder) as gates, route_at_trunk(draft, router, experts, mode) as info:
        for i in range(0, len(examples), batch):
            part = examples[i:i+batch]
            gates.clear()
            z, sizes, h, q = acoustic_forward(draft, [r[0] for r in part])
            if query_sink is not None:
                query_sink(q[:, 0])
            ok = detect(detector, h, q, sizes) >= math.log(.0001/.9999)
            decoded = draft.speech.decode(z, sizes)
            for example, enabled, raw, idx in zip(part, ok.tolist(), decoded, info["choice"].tolist(), strict=True):
                wave, text, lang, group = example
                hyp = raw if enabled else ""
                if predictions is not None:
                    predictions.append((hyp, idx))
                value = compute_normalized_mer(text, hyp, lang=lang, yue_semantic_parity=False)
                groups[group].append(100.*value)
                if group == "csw" and len(wave) < 80000:
                    groups["mixed_short"].append(100.*value)
    return {key: np.asarray(row) for key, row in groups.items()}


def show(step, stats, baseline=None):
    print("Held", step, json.dumps({k: round(float(np.mean(v)), 3) for k, v in stats.items()}), flush=True)
    if baseline:
        report = {}
        for key, row in stats.items():
            d = row-baseline[key]
            report[key] = [len(d), round(float(d.mean()), 3),
                           round(float(d.std()/np.sqrt(len(d))), 3),
                           int((d < 0).sum()), int((d > 0).sum())]
        print("Delta", step, "n, pp, se, better, worse", json.dumps(report), flush=True)


def run(args):
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    router, experts = restore(args, draft)
    detector = load_detector(args.pool/"voice.pt")
    start = monotonic()
    examples = heldout(args.speech, 2000, join_limit=32*16000)
    base = validate(draft, trunk, {}, router, detector, examples)
    show("shared", base)
    for k, model in experts.items():
        stats = validate(draft, trunk, {k: model}, router, detector, examples)
        show("mixed" if k == 1 else "english", stats, base)
    draft.close()
    print("Finished", round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("pool", "speech", "acoustic", "base", "router", "mixed", "english"):
        p.add_argument("--"+name, type=Path, required=name not in ("mixed", "english"))
    run(p.parse_args())

