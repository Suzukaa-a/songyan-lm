#!/usr/bin/env python3
"""Measure the effect of public phonetic matches without entity hints.

Usage: python scripts/eval_name_inventory.py --names DIR --dev devOptions.jsonl
       python scripts/eval_name_inventory.py --names DIR --golden public_eval --model DIR --policy 5 2 2
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re

import numpy as np

from songyan_omni.data_utils import compute_normalized_mer, to_simplified
from songyan_omni.golden import load_clips


def whole_names(text, table):
    for run in re.finditer(r"[\u4e00-\u9fff]{3,}", text):
        sounds = run.group().translate(table)
        for i in range(len(sounds)-2):
            for size in range(3, min(10, len(sounds)-i)+1):
                yield run.start()+i, sounds[i:i+size]


def project(folder, texts):
    # Project the independent dictionary onto strings heard in the predictions.
    # This is equivalent to looking each key up in the full sorted table.
    table = str.maketrans(json.loads((folder/"phones.json").read_text()))
    wanted = {key for text in texts for _, key in whole_names(text, table)}
    entries = defaultdict(dict)
    with gzip.open(folder/"index.tsv.gz", "rt", encoding="utf-8") as source:
        for row in source:
            key, item = row.split("\t", 1)
            if key in wanted:
                name, votes = item.split("\t")
                entries[key][name] = int(votes)
    print("Name keys", len(wanted), len(entries), sum(map(len, entries.values())), flush=True)
    return table, entries


@dataclass(frozen=True)
class Candidate:
    start: int
    name: str
    votes: int
    differences: int
    tied: bool


def search(text, table, entries):
    known, candidates = set(), []
    for i, key in whole_names(text, table):
        choices = entries.get(key)
        if not choices:
            continue
        original = text[i:i+len(key)]
        if original in choices:
            known.update(range(i, i+len(key)))
            continue
        ranked = []
        for name, votes in choices.items():
            difference = sum(a != b for a, b in zip(original, name, strict=True))
            if difference <= min(2, len(name)-2):
                ranked.append((difference, -votes, name))
        if ranked:
            ranked.sort()
            d, v, name = ranked[0]
            candidates.append(Candidate(i, name, -v, d, len(ranked)>1 and ranked[1][:2] == (d,v)))
    return known, sorted(candidates, key=lambda c: (-len(c.name), c.differences, -c.votes, c.start))


def choose(text, result, minimum, votes, changes):
    known, options = result
    protected = known.copy()
    new = list(text)
    for opt in options:
        name, i = opt.name, opt.start
        if len(name) < minimum or opt.votes < votes or opt.differences > changes or opt.tied:
            continue
        if any(i+j in protected and new[i+j] != c for j, c in enumerate(name)):
            continue
        new[i:i+len(name)] = name
        protected.update(range(i, i+len(name)))
    return "".join(new)


def examples(args):
    if args.dev:
        with args.dev.open() as f:
            for group, lang, ref, blocks in map(json.loads, f):
                yield group, lang, ref, "".join(row[0][0] for row in blocks)
    else:
        with (args.model/"predictions.jsonl").open() as f:
            rows = {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, f)}
        for clip in load_clips(args.golden, context=False):
            yield clip.split, clip.lang, clip.text, rows[clip.split, clip.uid]


def evaluate(args):
    rows = [(g,l,r,to_simplified(h)) for g,l,r,h in examples(args)]
    table, names = project(args.names, (h for _,_,_,h in rows))
    def mer(ref, text, lang):
        return compute_normalized_mer(ref, text, lang=lang, yue_semantic_parity=False)*100.
    # Ground truth is consulted only to measure frozen decisions.
    choices = [search(h,table,names) for _,_,_,h in rows]
    base = np.array([mer(r,h,l) for _,l,r,h in rows])
    groups = defaultdict(list)
    for i,(g,_,_,_) in enumerate(rows):
        groups[g].append(i)
    for group, ids in groups.items():
        possible, changes = 0., Counter()
        for i in ids:
            _,lang,ref,h = rows[i]
            best = base[i]
            for c in choices[i][1]:
                old = h[c.start:c.start+len(c.name)]
                value = mer(ref,h[:c.start]+c.name+h[c.start+len(old):],lang)
                best = min(best, value)
                changes["better" if value < base[i] else "worse" if value > base[i] else "same"] += 1
            possible += base[i]-best
        if changes:
            print("Name opportunities", group, len(ids), dict(changes),
                  "one_best_pp", round(possible/len(ids), 4), flush=True)
    grid = [(n,v,d) for n in (3,4,5,6) for v in (1,2,4) for d in (1,2)]
    for policy in ([args.policy] if args.policy else grid):
        new = base.copy()
        for i, ((_,lang,ref,h), options) in enumerate(zip(rows, choices, strict=True)):
            value = choose(h, options, *policy)
            if value != h:
                new[i] = mer(ref,value,lang)
        delta = new-base
        print("Name effect", *policy, int((delta<0).sum()), int((delta>0).sum()),
              round(float(delta.mean()),4),
              {k:round(float(delta[ids].mean()),4) for k,ids in groups.items() if np.any(delta[ids])},
              flush=True)
        if args.golden:
            for group, ids in groups.items():
                print("Name result", group, len(ids), round(float(base[ids].mean()),4),
                      round(float(new[ids].mean()),4), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--names", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dev", type=Path)
    source.add_argument("--golden", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--policy", type=int, nargs=3)
    args = parser.parse_args()
    if args.golden and (not args.model or not args.policy):
        parser.error("Specify a saved blind decode and one fixed policy for evaluation")
    evaluate(args)

