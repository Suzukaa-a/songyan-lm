#!/usr/bin/env python3
"""Audit complete mixed training recordings for untranscribed sounds with free FireRed2 decoding.

Usage: python scripts/audit_verbatim_training.py --speech readSpeech --teacher experts/FireRed2 \
    --out speechReview --batch 16 --limit 1024
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch

from analyze_unified_csw import align, profile
from audit_ctc_omissions import PARTICLES
from mine_spoken_switches import records
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.unified_batches import read_record


def match(ref, hyp):
    pos, insertions, edits = align(ref, hyp)
    # An inserted token at a gap between two correctly decoded words is less
    # likely to be part of a substitution, abbreviation or translated phrase.
    exact = [j is not None and ref[i] == hyp[j] for i, j in enumerate(pos)]
    added = defaultdict(list)
    # The traceback runs from the end, so multi-word insertions otherwise read backwards.
    for i, j in sorted(insertions):
        if (i == 0 or exact[i-1]) and (i == len(ref) or exact[i]):
            added[i].append(hyp[j])
    removed = {i for i, j in enumerate(pos) if j is None}
    return added, removed, edits, len(insertions)


def inspect(text, attention, ctc):
    ref = tokenize_for_mer(text)
    a, missing, errors, extra = match(ref, tokenize_for_mer(attention))
    b, missing_b, _, _ = match(ref, tokenize_for_mer(ctc))
    switches = set(profile(ref)[1])
    counts = Counter(n=1, units=len(ref), edits=errors, insertions=extra,
                     deletions=len(missing), both_deleted=len(missing & missing_b),
                     exact=int(errors == 0), noisy=int(errors > .25*len(ref)))
    places = []
    for i, tokens in a.items():
        if b.get(i) != tokens:
            continue
        n = len(tokens)
        repeat = (ref[max(0, i-n):i] == tokens or ref[i:i+n] == tokens)
        filler = all(w in PARTICLES for w in tokens)
        counts["both_added"] += n
        counts["at_switch"] += n * (i in switches)
        counts["at_edge"] += n * (i == 0 or i == len(ref))
        counts["particles"] += n * filler
        counts["repeats"] += n * repeat
        counts["internal"] += n * (0 < i < len(ref))
        if n <= 3:
            places.append([i, tokens])
    counts["proposed"] += bool(places)
    return counts, places


@torch.inference_mode()
def run(args):
    items = list(records(args.speech))
    if args.limit:
        items = random.Random(3614).sample(items, min(len(items), args.limit))
    items.sort(key=lambda x: x[1]["duration"])
    print("Original utterances", len(items), "hours", round(sum(r["duration"] for _, r in items)/3600, 2), flush=True)
    model = AedGuide(args.teacher, torch.device("cuda"))
    model.engine.config.beam_size = 2
    totals = defaultdict(Counter)
    start = monotonic()
    args.out.mkdir(parents=True)
    with gzip.open(args.out/"review.jsonl.gz", "wt") as out, ThreadPoolExecutor(5) as workers:
        for j in range(0, len(items), args.batch):
            part = items[j:j+args.batch]
            waves = list(workers.map(lambda x: read_record(args.speech, x[1]), part))
            ids = [str(i) for i, _ in part]
            data = [(16000, np.clip(w*32768, -32768, 32767).astype(np.int16)) for w in waves]
            predictions = {r["uttid"]: r["text"] for r in model.engine.transcribe(ids, data)}
            spikes = model.transcribe_ctc(waves, None)
            for (line, rec), raw in zip(part, spikes, strict=True):
                counts, choices = inspect(rec["text"], predictions[str(line)], raw)
                for key in ("all", rec["source"]):
                    totals[key].update(counts)
                output = dict(line=line, member=rec["member"], edits=counts["edits"], units=counts["units"],
                              added=choices, dropped=counts["both_deleted"])
                print(json.dumps(output, separators=(",", ":"), ensure_ascii=False), file=out)
            if j % (args.batch*20) == 0:
                print("Audited", totals["all"]["n"], "added", totals["all"]["both_added"],
                      "missing", totals["all"]["both_deleted"], "seconds", round(monotonic()-start, 1),
                      "GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    for name, stats in totals.items():
        print("Results", name, dict(stats), flush=True)
    print("Completed", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("speech", "teacher", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    run(p.parse_args())
