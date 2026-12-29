#!/usr/bin/env python3
"""Compare complete English spellings across neighboring acoustic search blocks.

Usage: python scripts/audit_word_search.py --speech readSpeech --cache devOptions.jsonl
Use speech training labels for word counts. Tune only on the separate calibration split.
"""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import json
import re
from math import log1p
from pathlib import Path
from time import monotonic

import numpy as np

from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.word_inventory import WORD, dictionary


def spellings(words, minimum):
    @lru_cache(maxsize=200000)
    def advance(pending, text):
        s = pending + text.lower()
        parts = WORD.findall(s)
        # The following block may complete a name, including the final letter.
        suffix = parts.pop() if s and WORD.fullmatch(s[-1]) else ""
        confidence, unknown = 0., 0
        for raw in parts:
            key = raw.strip("'")
            if not key:
                continue
            count = words[key]
            if count >= minimum:
                confidence += min(1., log1p(count)/6.)
            else:
                unknown += 1
        return suffix, confidence, unknown

    return advance


def sentence(blocks, advance, reward, penalty, *, width=48):
    # A boundary closes the pending English word. Histories with the same unfinished
    # spelling have identical possible future scores and can be recombined exactly.
    active = {"": (0., "")}
    for row in blocks:
        extended = {}
        for partial, (score, prefix) in active.items():
            for part, gap, _ in row:
                if gap < -8.:
                    continue
                key, recognized, unknown = advance(partial, part)
                value = score + gap + reward*recognized - penalty*unknown
                if key not in extended or extended[key][0] < value:
                    extended[key] = (value, prefix+part)
        if len(extended) > width:
            active = dict(sorted(extended.items(), key=lambda p: -p[1][0])[:width])
        else:
            active = extended
    result, best = "", -float("inf")
    for pending, (score, text) in active.items():
        _, recognized, unknown = advance(pending, " ")
        score += reward*recognized - penalty*unknown
        if score > best:
            result, best = text, score
    return result


def with_keyboard(cases, args):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from eval_mobile_runtime import Session

    sessions = []
    data = threading.local()

    def prepare():
        model = Session(args.native, args.keyboard, 256)
        model.forward([1])
        data.model = model
        sessions.append(model)

    def update(record):
        group, lang, ref, blocks = record
        tok = data.model
        merged = []
        for row in blocks:
            choices = [entry for entry in row if entry[1] >= -args.gap]
            if len(choices) == 1:
                merged.append(choices)
                continue
            spans = [o[2] for o in choices]
            lengths = [len(tok.encode(t)) for t in spans]
            prior = tok.rank(1, spans, normalize=True) if sum(lengths) else [0.]*len(spans)
            values = [(p, s+.1*(q+8.*n), t)
                      for (p, s, t), q, n in zip(choices, prior, lengths, strict=True)]
            values.sort(key=lambda item: -item[1])
            merged.append([(p, s-values[0][1], t) for p, s, t in values])
        return group, lang, ref, merged

    try:
        with ThreadPoolExecutor(args.workers, initializer=prepare) as workers:
            return list(workers.map(update, cases))
    finally:
        for model in sessions:
            model.close()


def keep_script(blocks):
    def structure(text):
        # Word spacing and spelling may change. Retain the non-English text
        # and do not introduce a switch into an otherwise monolingual block.
        return re.sub(r"[a-zA-Z']+", "\0", text.replace(" ", ""))
    rows = []
    for row in blocks:
        head = structure(row[0][0])
        rows.append([p for p in row if structure(p[0]) == head])
    return rows


def evaluate(cases, fn, trials):
    scores = [defaultdict(list) for _ in trials]
    for name, lang, ref, blocks in cases:
        target = tokenize_for_mer(ref, lang=lang)
        cache = {}
        for trial, stats in zip(trials, scores, strict=True):
            if trial == (0., 0.):
                text = "".join(row[0][0] for row in blocks)
            else:
                text = sentence(blocks, fn, *trial)
            if text not in cache:
                units = tokenize_for_mer(text, lang=lang)
                cache[text] = 100*distance(target, units)/max(1, len(target))
            stats[name].append(cache[text])
    return [{k:round(float(np.mean(v)), 3) for k, v in row.items()} for row in scores]


def run(args):
    start = monotonic()
    with args.cache.open() as f:
        rows = list(map(json.loads, f))
    train = dictionary(args.speech)
    print("Vocabulary", len(train), "entries", sum(train.values()), "words", flush=True)
    if args.native:
        rows = with_keyboard(rows, args)
        print("Scored with keyboard", len(rows), "seconds", round(monotonic()-start, 1), flush=True)
    trials = [(r, p) for r in (0., .5, 1., 2.) for p in (0., .5, 1.5, 3.)]
    fn = spellings(train, args.minimum)
    for preserve in (False, True):
        data = [(g, l, ref, keep_script(b) if preserve else b) for g, l, ref, b in rows]
        cal = [r for r in data if r[0].startswith("cal_")]
        test = [r for r in data if not r[0].startswith("cal_")]
        measured = evaluate(cal, fn, trials)
        best = min(range(len(trials)), key=lambda k: sum(measured[k].values()))
        print("Calibration", preserve, trials[0], measured[0], trials[best], measured[best], flush=True)
        selected = list(dict.fromkeys([trials[0], trials[best], (.5, 1.5)]))
        for trial, metrics in zip(selected, evaluate(test, fn, selected), strict=True):
            print("Spelling", preserve, trial, metrics, flush=True)
    print("Seconds", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--minimum", type=int, default=2)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--keyboard", type=Path)
    parser.add_argument("--gap", type=float, default=2.)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if bool(args.native) != bool(args.keyboard):
        parser.error("Supply both --native and --keyboard to score the local candidates")
    run(args)
