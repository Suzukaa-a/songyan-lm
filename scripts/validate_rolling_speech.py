#!/usr/bin/env python3
"""Compare overlap against disjoint windows of the same original meeting audio.

Usage: python scripts/validate_rolling_speech.py --data meetingOnly --native nativeRolling \
    --model styleRouteM --workers 5
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from time import monotonic

import numpy as np
import soundfile as sf

from analyze_unified_csw import align
from eval_mobile_runtime import Session
from songyan_omni.data_utils import tokenize_for_mer
from validate_fleurs import summarize
from validate_meeting_duration import turns, windows


def boundaries(samples):
    # The control cuts at the centres of the same frame overlaps without
    # inspecting the audio, labels or output of either comparison.
    frames = 1+(samples-400)//960
    span = frames-80
    count = (span+499)//500
    return [960*(i*span//count+40) for i in range(1, count)]


def passages(root):
    for group, path in enumerate(sorted(root.glob("*.textgrid"))):
        intervals = turns(path)
        with sf.SoundFile(path.with_suffix(".wav")) as f:
            for a, b, _, text, _ in windows(intervals, len(f), low=47, high=90):
                f.seek(a)
                wave = f.read(b-a, dtype="float32")
                cuts = boundaries(b-a)
                # Annotations cover utterances, not words. Count the entire
                # annotated turns touching the overlapping region, without
                # guessing when a particular character occurred.
                relevant = set()
                ref = tokenize_for_mer(text, lang="cmn")
                pieces = []
                for left, right, _, phrase in intervals:
                    if a <= left and right <= b:
                        start = len(pieces)
                        pieces.extend(tokenize_for_mer(phrase, lang="cmn"))
                        if any(left < a+c+38400 and right > a+c-38400 for c in cuts):
                            relevant.update(range(start, len(pieces)))
                yield group, wave, cuts, ref, relevant if pieces == ref else None


def score(ref, hyp, region):
    tokens = tokenize_for_mer(hyp, lang="cmn")
    pos, extra, edits = align(ref, tokens)
    stats = Counter(units=len(ref), errors=edits, inserted=len(extra), deleted=pos.count(None))
    # Measure disfluencies and runs separately. The aligner's tie break may
    # attribute a deletion to either side of a repeated word.
    fillers = set("啊嗯呃哦噢欸诶") | {"um", "uh", "hmm"}
    repeated = set()
    for n in (1, 2, 3):
        for i in range(n, len(ref)-n+1):
            if ref[i-n:i] == ref[i:i+n]:
                repeated.update(range(i-n, i+n))
    run = 0
    for i, at in enumerate(pos):
        kind = "filler" if ref[i] in fillers else "repeat" if i in repeated else "other"
        stats[kind+"_count"] += 1
        if at is None:
            stats[kind+"_del"] += 1
            run += 1
        elif run:
            stats["run3_del" if run >= 3 else "short_del"] += run
            run = 0
    if run:
        stats["run3_del" if run >= 3 else "short_del"] += run
    if region:
        stats["seams"] = len(region)
        stats["seam_deleted"] = sum(pos[i] is None for i in region)
        for i, j in extra:
            if i in region or i-1 in region:
                stats["seam_inserted"] += 1
                if (j and tokens[j] == tokens[j-1]) or (j+1 < len(tokens) and tokens[j] == tokens[j+1]):
                    stats["adjacent_repeat"] += 1
    return stats


def retain_scores(args, cases, rows, key):
    scores = [dict(uid=uid, samples=len(wave), units=len(ref), mer=row[key])
              for (uid, wave, _, ref, _), row in zip(cases, rows, strict=True)]
    if args.scores:
        args.scores.write_text(json.dumps(scores))
    if args.paired_with:
        other = json.loads(args.paired_with.read_text())
        delta = []
        for a, b in zip(scores, other, strict=True):
            if any(a[k] != b[k] for k in ("uid", "samples", "units")):
                raise ValueError("Paired scores must cover identical meeting windows")
            delta.append(dict(uid=a["uid"], mer=a["mer"]-b["mer"]))
        print("Rolling paired", args.paired_with.name, summarize(delta, "mer"), flush=True)


def validate(args):
    cases = list(passages(args.data))
    print("Rolling cases", len(cases), len(set(v[0] for v in cases)), "hours",
          round(sum(len(v[1]) for v in cases)/57_600_000, 3), "seams", sum(len(v[2]) for v in cases),
          "with turn attribution", sum(bool(v[4]) for v in cases), flush=True)
    if args.inspect:
        return
    if args.reference:
        import torch
        from validate_spontaneous_switches import reference
        torch.cuda.set_per_process_memory_fraction(.17)
        results = reference(args.reference, [(v[1],) for v in cases], args.batch, official=True)
        totals = Counter()
        rows = []
        for (uid, _, _, ref, region), text in zip(cases, results, strict=True):
            counts = score(ref, text, region)
            totals.update(counts)
            rows.append(dict(uid=uid, mer=100*counts["errors"]/len(ref)))
        retain_scores(args, cases, rows, "mer")
        print("Rolling quality", args.reference.name, summarize(rows, "mer"), flush=True)
        print("Rolling boundaries", args.reference.name, dict(totals), flush=True)
        return
    tls = threading.local()
    sessions = []

    def prepare():
        m = Session(args.native/"libsongyan_mobile.so", args.model/"keyboard.sym", 1024)
        sessions.append(m)
        m.attach(args.model/"audio.syma")
        tls.session = m

    def measure(item):
        uid, wave, cuts, ref, nearby = item
        t = monotonic()
        control = []
        for part in np.split(wave, cuts) if not args.whole_only else []:
            tls.session.prepare_audio(part)
            text, stop = tls.session.transcribe_ranked(12, .1, 8., max_gap=2.)
            if stop:
                raise ValueError("Early stop in control window")
            control.append(text)
        s = monotonic()
        whole, stop = tls.session.transcribe_recording(wave)
        done = monotonic()
        if stop:
            raise ValueError("Early stop in continuous recording")
        right = score(ref, whole, nearby)
        left = score(ref, " ".join(control), nearby) if not args.whole_only else right
        row = dict(uid=uid, control=100*left["errors"]/len(ref), rolling=100*right["errors"]/len(ref),
                   incremental_seconds=done-s-(s-t))
        row["delta"] = row["rolling"]-row["control"]
        return row, left, right

    stats = [Counter(), Counter()]
    rows = []
    try:
        with ThreadPoolExecutor(args.workers, initializer=prepare) as pool:
            for row, before, after in pool.map(measure, cases):
                rows.append(row)
                stats[0].update(before)
                stats[1].update(after)
                if len(rows) % 20 == 0:
                    print("Rolling measured", len(rows), "of", len(cases), flush=True)
    finally:
        for session in sessions:
            session.close()
    retain_scores(args, cases, rows, "rolling")
    if args.whole_only:
        print("Rolling quality rolling", summarize(rows, "rolling"), flush=True)
        print("Rolling boundaries rolling", dict(stats[1]), flush=True)
        return
    for key in ("control", "rolling", "delta"):
        print("Rolling quality", key, summarize(rows, key), flush=True)
    for key, result in zip(("control", "rolling"), stats):
        print("Rolling boundaries", key, dict(result), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    for name in ("native", "model", "reference"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--paired-with", type=Path)
    parser.add_argument("--whole-only", action="store_true")
    args = parser.parse_args()
    if not (args.reference or args.inspect or (args.native and args.model)):
        parser.error("Specify a native model pair or an official reference")
    validate(args)

