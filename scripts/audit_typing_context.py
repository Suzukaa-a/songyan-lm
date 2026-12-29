#!/usr/bin/env python3
"""Measure which acoustic substitutions are recoverable from keyboard text.

Usage: python scripts/audit_typing_context.py --typing typing_fixed \
    --source artifacts/v10/tokenizer_v10.json --cache devOptions.jsonl
Fit on text completions only. Pick one acoustic mixing weight on the calibration split.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from time import monotonic

import numpy as np
from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer

UNIT = re.compile(r"[\u3400-\u9fff]|[a-z]+(?:'[a-z]+)*")
WEIGHTS = (0., .05, .1, .2, .35, .6, 1.)


def units(text):
    return UNIT.findall(text.lower().replace("’", "'"))


def learn(rows):
    counts = Counter()
    for s in rows:
        z = units(s)
        counts.update(z)
        counts.update(a+" "+b for a, b in zip(z, z[1:]))
        counts.update(a+" "+b+" "+c for a, b, c in zip(z, z[1:], z[2:]))
    return counts


def training(root, tokenizer, limit):
    idx = np.memmap(root/"index.u32", dtype="<u4", mode="r").reshape(-1, 4)
    data = np.memmap(root/"ids.u16", dtype="<u2", mode="r")
    groups = json.loads((root/"typing.json").read_text())["groups"]
    allowed = {groups[key] for key in ("cmn", "csw", "en", "yue")}
    totals = Counter()
    start = monotonic()
    for i in range(0, len(idx), 100000):
        for offset, length, begin, group in idx[i:i+100000].tolist():
            if group not in allowed:
                continue
            totals[group] += 1
            yield tokenizer.decode(data[offset+begin:offset+length].tolist())
        if i % 2000000 == 0:
            print("Seen", i, totals, round(monotonic()-start, 2), flush=True)
        if limit and i+100000 >= limit:
            break
    print("Training rows", totals, flush=True)


def chain(z, counts, size, reverse=False):
    score = 0.
    if reverse:
        z = z[::-1]
    for j, w in enumerate(z):
        p = (counts[w]+.05)/size
        if j:
            prev = z[j-1]
            pair = w+" "+prev if reverse else prev+" "+w
            p = (counts[pair]+8*p)/(counts[prev]+8)
            if j >= 2:
                prev2 = z[j-2]
                history = prev+" "+prev2 if reverse else prev2+" "+prev
                triple = w+" "+history if reverse else history+" "+w
                p = (counts[triple]+6*p)/(counts[history]+6)
        score += math.log(p)
    return score


def context_options(blocks, counts, size):
    # A block can start or end in the middle of a word. Include complete neighbors,
    # lock the original script and unit count, and never use the reference here.
    base = [row[0][0] for row in blocks]
    for j, row in enumerate(blocks):
        yield_row = [(base[j], 0., 0.)]
        if len(row) > 1:
            left = "".join(base[:j])
            right = "".join(base[j+1:])
            start = max(0, len(units(left))-4)
            end = max(0, len(units(right))-4)
            for i, (text, acoustic, _) in enumerate(row):
                z = units(left+text+right)
                z = z[start:len(z)-end]
                signature = tuple(w.isascii() for w in z)
                if not i:
                    anchor = signature
                elif anchor != signature or not z:
                    continue
                value = .5*(chain(z, counts, size)+chain(z, counts, size, True))
                if not i:
                    original = value
                else:
                    yield_row.append((text, acoustic, value-original))
        yield yield_row


def assess(rows, counts):
    size = sum(v for k, v in counts.items() if " " not in k)+100000
    results = defaultdict(list)
    for group, lang, ref, blocks in rows:
        options = list(context_options(blocks, counts, size))
        target = tokenize_for_mer(ref, lang=lang)
        if not target:
            continue
        cache = {}
        def error(s):
            if s not in cache:
                cache[s] = 100*distance(target, tokenize_for_mer(s, lang=lang))/len(target)
            return cache[s]
        losses = []
        for weight in WEIGHTS:
            utterance = "".join(max(row, key=lambda e: e[1]+weight*e[2])[0] for row in options)
            losses.append(error(utterance))
        # The reference is used only for this diagnostic coordinate search. It is
        # an attainable combination of paths, not a bound on the entire lattice.
        chosen = [r[0][0] for r in options]
        reachable = []
        for table in (options, blocks):
            for j, row in enumerate(table):
                if len(row) < 2:
                    continue
                left, right = "".join(chosen[:j]), "".join(chosen[j+1:])
                chosen[j] = min((entry[0] for entry in row), key=lambda w: error(left+w+right))
            reachable.append(error("".join(chosen)))
        results[group].append(losses+reachable)
    means = {k: np.mean(v, axis=0) for k, v in results.items()}
    cal = [v[:len(WEIGHTS)] for k, v in means.items() if k.startswith("cal_")]
    best = int(np.argmin(np.mean(cal, axis=0)))
    print("Calibration", WEIGHTS[best], "group count baseline selected same-script oracle unrestricted oracle")
    for k, v in sorted(means.items()):
        print("Spelling", k, len(results[k]), *(round(float(v[j]), 3) for j in [0, best, -2, -1]), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for flag in ("typing", "source", "cache"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    vocab = SongyanUnifiedTokenizer.load(a.source)
    stats = learn(training(a.typing, vocab, a.limit))
    print("Types", len(stats), flush=True)
    with a.cache.open() as f:
        assess(map(json.loads, f), stats)
