#!/usr/bin/env python3
"""Compare intact and pause-cut versions of the same public long recordings.

Usage: python scripts/audit_utterance_length.py --golden public_eval --baseline goldTalkOnce \
    --native nativeCue/libsongyan_mobile.so --model talkRouteM --seconds 8 --workers 8
Use --compare DIR instead of --model and --native to compare two completed evaluations.
"""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import numpy as np

from analyze_unified_csw import align
from songyan_omni.golden import load_clips
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.utterance import join_text, split_wave

PANELS = ("contextasr_cmn", "contextasr_en")


def read(root):
    with (root/"predictions.jsonl").open() as f:
        return {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, f) if r["split"] in PANELS}


def cut(args, clips):
    from eval_mobile_runtime import Session
    thread, workers = threading.local(), []
    start = time.monotonic()
    def init():
        s = Session(args.native, args.model/"keyboard.sym", 1024)
        s.attach(args.model/"audio.syma")
        workers.append(s)
        thread.session = s

    def transcribe(c):
        s = thread.session
        waves = split_wave(c.load(), args.seconds)
        texts = []
        for wave in waves:
            s.prepare_audio(wave, review=None)
            text, stop = s.transcribe_ranked(12, .1, 8., False, max_gap=2.)
            s.clear_audio()
            if stop:
                raise RuntimeError("A segment reached the decoding limit")
            texts.append(text)
        return join_text(texts), len(waves)

    rows = {}
    count = 0
    try:
        with ThreadPoolExecutor(args.workers, initializer=init) as pool:
            for c, (text, n) in zip(clips, pool.map(transcribe, clips), strict=True):
                rows[c.split, c.uid] = text
                count += n
                if len(rows) % 40 == 0:
                    print("Pause cuts", len(rows), "segments", count, "seconds", round(time.monotonic()-start, 1), flush=True)
    finally:
        for s in workers:
            s.close()
    return rows


def details(c, text):
    ref, hyp = [tokenize_for_mer(t, lang=c.lang) for t in (c.text, text)]
    positions, inserted, edits = align(ref, hyp)
    counts = np.zeros(3)
    for i, j in enumerate(positions):
        if j is None or ref[i] != hyp[j]:
            counts[3*i//len(ref)] += 1
    for i, j in inserted:
        counts[min(2, 3*i//len(ref))] += 1
    # Each third contributes to the same clip-level error rate (including insertions).
    return 100*np.array([edits, positions.count(None), len(inserted), *counts])/len(ref)


def report(clips, a, b):
    samples = defaultdict(list)
    for c in clips:
        key = c.split, c.uid
        scores = np.stack((details(c, a[key]), details(c, b[key])))
        span = "under15" if c.seconds < 15 else "15to25" if c.seconds < 25 else "25plus"
        for group in ("all", span):
            samples[c.split, group].append(scores)
    rng = np.random.default_rng(7315)
    for (k, g), values in sorted(samples.items()):
        m = np.stack(values)
        d = m[:, 1, 0]-m[:, 0, 0]
        ci = np.quantile(rng.choice(d, size=(5000, len(d))).mean(-1), [.025,.975])
        print("Long paired", k, g, len(d), "MER del ins thirds", np.round(m.mean(0), 3).tolist(),
              "delta", round(float(d.mean()), 3), "CI", np.round(ci, 3).tolist(), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--golden", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--seconds", type=float, default=8.)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    selected = [c for c in load_clips(args.golden) if c.split in PANELS]
    print("Duration quantiles", {k: np.round(np.quantile([c.seconds for c in selected if c.split == k],
          [0,.25,.5,.75,1]), 2).tolist() for k in PANELS}, flush=True)
    left = read(args.baseline)
    right = read(args.compare) if args.compare else cut(args, selected)
    report(selected, left, right)
