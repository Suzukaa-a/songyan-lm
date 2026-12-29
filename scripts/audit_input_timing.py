#!/usr/bin/env python3
"""Test whether frame alignment or speaking rate causes deletions in held-out speech.

Usage: python scripts/audit_input_timing.py --data sourceDev --golden public_eval \
    --narration spokenR4 --pool pool --acoustic sense_small --base turnRouted/step_001400.pt \
    --shared sharedDepth/step_002500.pt
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from analyze_unified_csw import align
from eval_upper_expert import load_evaluation_trunk
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.speech_tempo import tempo
from train_long_speech import detect, load_detector
from validate_shared_speech import narration
from validate_source_speech import conversation, readings


def edit_components(text, answer, lang):
    ref = tokenize_for_mer(text, lang=lang)
    hyp = tokenize_for_mer(answer, lang=lang)
    matches, extra, edits = align(ref, hyp)
    return np.asarray([edits, matches.count(None), len(extra)]) * (100. / max(1, len(ref)))


def views(wave, key):
    if key == "original":
        return wave
    if key == "pad":
        return np.pad(wave, (1920, 1920))
    if key == "offset":
        # The same total silence as pad, with the stacked input displaced by half a frame.
        return np.pad(wave, (2400, 1440))
    if key == "resample":
        from scipy.signal import resample_poly
        return resample_poly(wave, 25, 22)
    if key in ("slow", "fast"):
        return tempo(wave, .88 if key == "slow" else 1.12)
    raise ValueError(key)


@torch.no_grad()
def assess(draft, trunk, detector, cases, key, batch):
    answers = defaultdict(list)
    with trunk.attach(draft.speech.encoder) as gates:
        for i in range(0, len(cases), batch):
            subset = cases[i:i+batch]
            gates.clear()
            logits, lengths, hidden, queries = acoustic_forward(draft, [views(c[0], key) for c in subset])
            spoken = detect(detector, hidden, queries, lengths) >= np.log(.0001/.9999)
            decoded = draft.speech.decode(logits, lengths)
            for (_, text, lang, group), voice, answer in zip(subset, spoken.tolist(), decoded, strict=True):
                answers[group].append(edit_components(text, answer if voice else "", lang))
            del logits, hidden, queries
    return {k: np.stack(v) for k, v in answers.items()}


def run(args):
    cases = [x for x, _ in conversation(args.data, args.golden)]
    cases += [x for x in narration(args.narration) if x[3].endswith("_long")]
    cases += [x for x, _ in readings(args.data, 100)]
    # Preserve the entire recording and keep all views inside the attention window.
    cases = sorted((x for x in cases if 8000 <= len(x[0]) <= 29*16000), key=lambda c: len(c[0]))
    draft, trunk = load_evaluation_trunk(args)
    detector = load_detector(args.pool/"voice.pt")
    try:
        original = assess(draft, trunk, detector, cases, "original", args.batch)
        for name, stats in original.items():
            print("Original", name, len(stats), np.round(stats.mean(0), 3).tolist(), flush=True)
        for key in args.views:
            results = assess(draft, trunk, detector, cases, key, args.batch)
            for name, stats in results.items():
                change = stats - original[name]
                delta = change[:, 0]
                print("Change", key, name, "MER, deleted, inserted, se, better, worse",
                      np.round(change.mean(0), 3).tolist(), round(float(delta.std()/np.sqrt(len(delta))), 3),
                      int((delta < 0).sum()), int((delta > 0).sum()), flush=True)
    finally:
        draft.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "golden", "narration", "pool", "acoustic", "base", "shared"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--batch", type=int, default=22)
    p.add_argument("--views", nargs="+", default=["pad", "offset", "slow", "fast", "resample"])
    run(p.parse_args())
