#!/usr/bin/env python3
"""Estimate how much better routing alone could do on independent validation speech.

Usage: python scripts/audit_expert_ceiling.py --data sourceDev --golden public_eval --pool pool \
    --acoustic sense_small --base turnRouted/step_001400.pt --router speechMode/step_000800.pt \
    --mixed topMix/step_001800.pt --english deepEnglish/step_004500.pt
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from eval_upper_expert import restore
from train_long_speech import load_detector
from train_speech_mode import load_trunk
from validate_source_speech import conversation
from validate_upper_expert import validate


def run(args):
    examples = sorted((p for p, _ in conversation(args.data, args.golden)), key=lambda p: len(p[0]))
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    router, experts = restore(args, draft)
    detector = load_detector(args.pool / 'voice.pt')
    scores = {}
    predictions = {}
    for mode, active in [("general", {}), ("always-mixed", {1: experts[1]}), ("always-english", {2: experts[2]}),
                         ("normal", experts)]:
        outputs = []
        scores[mode] = validate(draft, trunk, active, router, detector, examples, mode=mode, predictions=outputs)
        predictions[mode] = outputs
        print("Path", mode, {k: round(float(v.mean()), 3) for k, v in scores[mode].items()}, flush=True)
    draft.close()
    # All hypotheses are fixed before the oracle sees the reference language or errors.
    for k, ideal in (("asc_zh", 0), ("asc_mixed", 1), ("asc_en", 2)):
        rows = [i for i, ex in enumerate(examples) if ex[-1] == k]
        chosen = np.array([predictions["normal"][i][1] for i in rows])
        err = np.stack([scores[m][k] for m in ("general", "always-mixed", "always-english")])
        actual = scores["normal"][k]
        assigned = err[chosen, np.arange(len(rows))]
        changed = sum(len({predictions[m][i][0] for m in predictions}) > 1 for i in rows)
        def mean(values):
            return round(float(np.mean(values)), 3)
        print("Ceiling", k, "n", len(rows), "any path changed", changed, "route", dict(Counter(chosen.tolist())),
              "normal", mean(actual), "language oracle", mean(err[ideal]), "error oracle", mean(err.min(0)),
              "batch difference", mean(np.abs(assigned-actual)), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("data", "golden", "base", "pool", "acoustic", "router", "mixed", "english"):
        p.add_argument("--"+name, type=Path, required=True)
    run(p.parse_args())
