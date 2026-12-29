#!/usr/bin/env python3
"""Divide unprompted transcription errors into tagged terms, untagged tokens and insertions.

Usage: python scripts/diagnose_context_errors.py --golden DIR --predictions DIR [DIR ...]
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from analyze_unified_csw import align
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips


def profile(clips, path):
    # Predictions are frozen before consulting any annotations. No contexts go to the recognizer.
    hyp = {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, (path/"predictions.jsonl").open())}
    for split in ("contextasr_cmn", "contextasr_en"):
        rows = []
        for clip in clips:
            if clip.split != split:
                continue
            target = tokenize_for_mer(clip.text, lang=clip.lang)
            actual = tokenize_for_mer(hyp[clip.split, clip.uid], lang=clip.lang)
            marks = set()
            for name in clip.entities:
                span = tokenize_for_mer(name, lang=clip.lang)
                if not span:
                    continue
                for i in range(len(target) - len(span) + 1):
                    if target[i:i+len(span)] == span:
                        marks.update(range(i, i+len(span)))
            pos, ins, distance = align(target, actual)
            term = sum(pos[i] is None or actual[pos[i]] != target[i] for i in marks)
            other = distance - len(ins) - term
            rows.append([distance, term, other, len(ins), len(marks), len(target)])
        a = np.asarray(rows)
        contrib = (100*a[:, :5]/a[:, 5:]).mean(0)
        print(path.name, split, "MER / marked / other / insertion / annotated share",
              *np.round(contrib, 3), "clips with marks", int((a[:, 4] > 0).sum()), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--golden", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path, nargs="+")
    options = parser.parse_args()
    rows = load_clips(options.golden, context=True)
    for directory in options.predictions:
        profile(rows, directory)

