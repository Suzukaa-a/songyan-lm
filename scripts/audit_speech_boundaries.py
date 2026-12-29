#!/usr/bin/env python3
"""Compare identical audio with original sentence boundaries versus one uninterrupted input.

Usage: python scripts/audit_speech_boundaries.py --native native --model modelM \
    --data sourceDev --narration spokenR4 --workers 8

Held article readings have a single stock voice per language. Speech from LibriSpeech
comes from consecutive sections of a single chapter. Never use the boundaries at inference.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compare_acoustic_paths import native_texts
from songyan_omni.data_utils import compute_normalized_mer
from validate_shared_speech import narration_blocks
from validate_source_speech import reading_blocks


def groups(args):
    for rows, lang, voice, kind in narration_blocks(args.narration):
        if len(rows) < 2:
            continue
        # Split each inserted gap at its midpoint so both arms get the same samples.
        audio = [np.pad(w, (1600 if i else 0, 1600 if i+1 < len(rows) else 0))
                 for i, (w, _, _) in enumerate(rows)]
        yield kind, voice, lang, audio, " ".join(text for _, text, _ in rows)
    for rows, speaker, kind in reading_blocks(args.data, args.count):
        if len(rows) >= 2:
            yield kind, speaker, "en", [w for w, _ in rows], " ".join(t for _, t in rows)


def paired(rows, decode):
    cases, groups = [], []
    for kind, speaker, lang, parts, ref in rows:
        start = len(cases)
        cases.append((np.concatenate(parts), ref, lang, kind))
        cases.extend((w, "", lang, kind) for w in parts)
        groups.append((kind, speaker, lang, ref, start, len(cases)))
    order = sorted(range(len(cases)), key=lambda i: -len(cases[i][0]))
    answers = dict(zip(order, decode([cases[i] for i in order]), strict=True))
    values = defaultdict(list)
    for kind, speaker, lang, ref, start, end in groups:
        def mer(text):
            return 100*compute_normalized_mer(ref, text, lang=lang, yue_semantic_parity=False)
        joined = mer(answers[start])
        separate = mer(" ".join(answers[i] for i in range(start+1, end)))
        values[kind].append((speaker, joined, separate))
    return values


def report(values):
    for kind, items in values.items():
        speakers, whole, parts = zip(*items)
        change = np.subtract(whole, parts)
        print("Same recordings", kind, len(items), "speakers", len(set(speakers)),
              "whole", round(float(np.mean(whole)), 3), "separate", round(float(np.mean(parts)), 3),
              "difference", round(float(change.mean()), 3), "whole wins/ties/losses",
              [int(np.sum(sign)) for sign in (change < 0, change == 0, change > 0)], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("native", "model", "narration", "data"):
        parser.add_argument("--"+field, required=True, type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    opts = SimpleNamespace(native=args.native, workers=args.workers, ctc_width=12,
                           lm_weight=.1, lm_bonus=8., speech_lm=False, ctc_gap=2.)
    def recognize(cases):
        # Avoid second-pass review for short clips in the split arm.
        return native_texts(opts, args.model.resolve(), cases, review=None)[1]
    report(paired(groups(args), recognize))

