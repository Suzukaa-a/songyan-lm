#!/usr/bin/env python3
"""Find speech pairs where a natural pause isolates a word or phrase at a language switch.

Usage: python scripts/mine_switch_pairs.py --speech readSpeech --teacher experts/FireRed2 \
    --out switchPairs --batch 40
Each transcript is an unmodified substring of the public training transcript after
normalization. Both crops require a separate overlap check before use in training.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
import re
from time import monotonic

import torch

from mine_spoken_switches import aligned_recordings, quiet_cuts, records, render, quality
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.unified_batches import read_record

PARTICLES = frozenset("啊呃哦欸诶唉哎嗯哼额哇哈啦吧嘛呀唔咯喔呢噢") | {
    "uh", "um", "ah", "oh", "er", "mmm", "hmm", "eh"}


def matches(tokens, cuts, rng, maximum=4):
    # Keep real waveforms on both sides. In particular no splice identifies the short example.
    classes = ["en" if re.fullmatch("[a-z']+", s) else "zh" if re.fullmatch("[一-鿿]", s)
               else "other" for s in tokens]
    boundaries = sorted(cuts)
    candidates = {}
    for start in boundaries:
        if start >= len(tokens):
            continue
        for end in range(start+1, min(start+3, len(tokens))+1):
            if end not in cuts or len(set(classes[start:end])) != 1 or classes[start] == "other":
                continue
            left, right = cuts[start], cuts[end]
            if max(left[1], right[1]) > .16 or not 1920 <= right[0]-left[0] <= 30000:
                continue
            particle = any(w in PARTICLES for w in tokens[start:end])
            for side in ("start", "end"):
                other = end if side == "start" else start-1
                if not 0 <= other < len(tokens):
                    continue
                switch = classes[other] != classes[start]
                if not switch and not particle:
                    continue
                spans = []
                for fixed in boundaries:
                    if side == "start":
                        a, b, c, d = start, fixed, end, fixed
                    else:
                        a, b, c, d = fixed, end, fixed, start
                    if d-c < 3 or b-a > 18 or cuts[fixed][1] > .2:
                        continue
                    if cuts[d][0]-cuts[c][0] < 12800 or cuts[b][0]-cuts[a][0] > 112000:
                        continue
                    if set(classes[a:b]) != {"en", "zh"}:
                        continue
                    spans.append((a, b, c, d))
                if not spans:
                    continue
                rng.shuffle(spans)
                # Vary the amount of context, including complete short instructions.
                aim = rng.choice((5, 6, 8, 10, 14))
                select = min(spans, key=lambda p: abs(p[1]-p[0]-aim))
                kind = "particle" if particle else classes[start]
                priority = (int(particle), int(end-start == 1), -left[1]-right[1], rng.random())
                candidates[start, end, side] = priority, kind, select
    taken = set()
    for (start, end, side), (_, kind, span) in sorted(candidates.items(), key=lambda x: x[1][0], reverse=True):
        if any(i in taken for i in range(start, end)):
            continue
        taken.update(range(start, end))
        yield side, kind, span
        maximum -= 1
        if not maximum:
            return


def proposals(model, batch, waves, counts):
    for line, rec, samples, tokens, offsets, peaks in aligned_recordings(model, batch, waves, counts):
        cuts = quiet_cuts(samples, tokens, offsets, peaks)
        for side, kind, (a, b, c, d) in matches(tokens, cuts, random.Random(line + 3081)):
            pair = []
            for lo, hi in ((a, b), (c, d)):
                start, end = cuts[lo][0], cuts[hi][0]
                row = dict(start=start, end=end, text=render(tokens[lo:hi]), units=hi-lo)
                pair.append((samples[start:end], row))
            yield dict(line=line, member=rec["member"], side=side, kind=kind), pair


def accepted(row):
    return row["nll"] <= .95 and row["accuracy"] >= .68 and row["edge"] <= 6.5 and row["eos"] <= 3.


def run(args):
    model = AedGuide(args.teacher, torch.device("cuda"))
    source = sorted(records(args.speech), key=lambda item: item[1]["duration"])
    if args.limit and args.limit < len(source):
        source = [source[i*len(source)//args.limit] for i in range(args.limit)]
    args.out.mkdir(parents=True)
    counts, queue = Counter(), []
    start = monotonic()
    per_batch = args.batch//2
    with gzip.open(args.out/"pairs.jsonl.gz", "wt", compresslevel=4) as f, ThreadPoolExecutor(5) as workers:
        for pos in range(0, len(source), args.batch):
            batch = source[pos:pos+args.batch]
            waves = list(workers.map(lambda r: read_record(args.speech, r[1]), batch))
            queue.extend(proposals(model, batch, waves, counts))
            final = pos+len(batch) == len(source)
            while len(queue) >= per_batch or final and queue:
                block, queue = queue[:per_batch], queue[per_batch:]
                metrics = list(quality(model, [v for _, pair in block for v in pair]))
                for (row, _), full, cut in zip(block, metrics[::2], metrics[1::2], strict=True):
                    counts["proposed"] += 1
                    if not (accepted(full) and accepted(cut)):
                        continue
                    counts["accepted"] += 1
                    counts[row["kind"]] += 1
                    counts[row["side"]] += 1
                    counts["one"] += int(full["units"]-cut["units"] == 1)
                    print(json.dumps(dict(row, full=full, cut=cut), ensure_ascii=False), file=f)
            if final or not pos % (args.batch*20):
                print("Paired", pos+len(batch), len(source), dict(counts),
                      round(monotonic()-start, 1), flush=True)
    print("Pair bytes", (args.out/"pairs.jsonl.gz").stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("speech", "teacher", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if args.batch < 2:
        p.error("Select a batch size large enough for one pair")
    run(args)
