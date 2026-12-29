#!/usr/bin/env python3
"""Check both ends of captioned short training speech before using it for switches.

Usage: python scripts/prepare_short_speech.py --expanded pairedAll \
    --eligible spokenReview/train_rows.jsonl.gz --out shortNatural
The eligible index contains only pre-screened training rows with exact agreement
between the caption and FireRed. No silence is appended to rescue a bad cut.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np

from songyan_omni.data_utils import check_audio_hygiene
from songyan_omni.speech_curriculum import short_recordings
from songyan_omni.unified_batches import read_record


def edge_quality(wave):
    ok, reason, _ = check_audio_hygiene(wave, min_dur=1.3, max_dur=6.2)
    if not ok:
        return reason
    # A quiet 25 ms dip at each cut is measured relative to the active voice.
    # Include the actual last sample even when the duration is not frame-aligned.
    power = np.square(wave)
    frames = power[:(len(wave)//400)*400].reshape(-1, 400).mean(axis=1)
    floor, voice = np.percentile(frames, [10, 80])
    if floor > voice * .085:
        return "background"
    if max(frames[0], power[-400:].mean()) > voice * .12:
        return "active_edge"
    return "keep"


def examine(expanded, item):
    i, key, kind, r = item
    w = read_record(expanded, r)
    return (i, key, kind), len(w), edge_quality(w)


def run(args):
    start = monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = short_recordings(args.expanded, args.eligible)
    stats = Counter()
    samples = 0
    with ThreadPoolExecutor(args.workers) as pool, gzip.open(args.out/"intact.jsonl.gz", "wt") as out:
        for n, (loc, size, status) in enumerate(pool.map(partial(examine, args.expanded), rows), 1):
            stats[status] += 1
            if status == "keep":
                stats["spoken"] += loc[2]
                samples += size
                print(json.dumps(loc, separators=(",", ":")), file=out)
            if n % 15000 == 0:
                print("Scanned", n, stats, "seconds", round(monotonic()-start, 1), flush=True)
    print("Intact", stats, "hours", round(samples/57600000, 3),
          "bytes", (args.out/"intact.jsonl.gz").stat().st_size, flush=True)


def transcribed(args):
    # The original caption already agrees with the autoregressive decoder.
    # Listen independently with the parallel CTC head before retaining a clip.
    import torch
    from songyan_omni.cross_tokenizer import FireRedAcoustics
    from songyan_omni.data_utils import tokenize_for_mer
    from analyze_unified_csw import align

    model = FireRedAcoustics(args.teacher, torch.device("cuda"))
    rows = sorted(short_recordings(args.expanded, args.eligible), key=lambda row: row[-1]["duration"])
    stats = Counter()
    start = monotonic()
    samples = 0
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out/"confirmed.jsonl.gz"
    with torch.inference_mode(), ThreadPoolExecutor(args.workers) as workers, gzip.open(target, "wt") as f:
        for j in range(0, len(rows), args.batch):
            part = rows[j:j+args.batch]
            waves = list(workers.map(lambda p: read_record(args.expanded, p[-1]), part))
            heard = model.transcribe_ctc(waves, None)
            for (i, key, kind, r), wave, hyp in zip(part, waves, heard, strict=True):
                ref = tokenize_for_mer(r["text"])
                out = tokenize_for_mer(hyp)
                if ref != out:
                    _, added, _ = align(ref, out)
                    edge = any(at in (0, len(ref)) for at, _ in added)
                    stats["extra_edge" if edge else "other_disagreement"] += 1
                    continue
                stats["confirmed"] += 1
                stats["spoken"] += kind
                samples += len(wave)
                print(json.dumps([i, key, kind], separators=(",", ":")), file=f)
            if j % (args.batch * 80) == 0:
                print("Checked", j+len(part), len(rows), stats, "seconds", round(monotonic()-start, 1),
                      "GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    print("Confirmed", stats, "hours", round(samples/57600000, 3), "bytes", target.stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("expanded", "eligible", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--teacher", type=Path, help="Check intact recordings with the independent FireRed CTC readout")
    p.add_argument("--batch", type=int, default=48)
    args = p.parse_args()
    if args.teacher:
        transcribed(args)
    else:
        run(args)
