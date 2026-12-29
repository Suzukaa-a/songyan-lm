#!/usr/bin/env python3
"""Measure whether a single alternative from mobile search restores a deleted unit.

Usage: python scripts/audit_ctc_omissions.py --cache devOptions.jsonl
Only the diagnostics consult references. The cache comes from validate_shared_ranking.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

from analyze_unified_csw import align, profile
from songyan_omni.data_utils import tokenize_for_mer

PARTICLES = frozenset("啊呃哦欸诶唉哎嗯哼额哇哈啦吧嘛呀唔咯喔呢噢") | {
    "uh", "um", "ah", "oh", "er", "mmm", "hmm", "eh"}


def analyze(reference, blocks, lang):
    target = tokenize_for_mer(reference, lang=lang)
    lead = [row[0][0] for row in blocks]
    primary = tokenize_for_mer("".join(lead), lang=lang)
    positions, _, cost = align(target, primary)
    deleted = {i for i, pos in enumerate(positions) if pos is None}
    kinds, switches, _ = profile(target)
    boundary = {i for j in switches for i in (j-1, j)}
    counts = Counter(clips=1)
    if not deleted:
        return counts
    near, wide = set(), set()
    for j, row in enumerate(blocks):
        left, right = "".join(lead[:j]), "".join(lead[j+1:])
        for alternative, gap, _ in row[1:]:
            if gap < -8.:
                continue
            words = tokenize_for_mer(left+alternative+right, lang=lang)
            new, _, edits = align(target, words)
            if edits >= cost:
                continue
            for i in deleted:
                if new[i] is not None and target[i] == words[new[i]]:
                    wide.add(i)
                    if gap >= -2.:
                        near.add(i)
    for i in deleted:
        weight = 100 / len(target)
        for group in ("all", "boundary" if i in boundary else "inside",
                      "filler" if target[i] in PARTICLES else kinds[i]):
            counts[group] += weight
            if i in near:
                counts[group+"_near"] += weight
            if i in wide:
                counts[group+"_wide"] += weight
    counts["deletions"] = len(deleted)
    return counts


def run(path):
    totals = defaultdict(Counter)
    with path.open() as f:
        for group, lang, reference, blocks in map(json.loads, f):
            totals[group].update(analyze(reference, blocks, lang))
    for group, row in sorted(totals.items()):
        n = row["clips"]
        result = {key: [round(row[key+suffix]/n, 3) for suffix in ("", "_near", "_wide")]
                  for key in ("all", "boundary", "filler", "zh", "en") if row[key]}
        print("Missing", group, n, row["deletions"], result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    run(parser.parse_args().cache)
