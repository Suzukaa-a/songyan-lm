#!/usr/bin/env python3
"""Compare flagged public training subtitles to matched controls using audio, without relabeling.

Usage: PYTHONPATH=src python scripts/check_unified_review.py --speech DIR --out DIR
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import random
import re
from pathlib import Path

from clean_and_distill_phase1 import _build_firered_transcribe_fn
from songyan_omni.data_utils import _levenshtein, tokenize_for_mer
from songyan_omni.unified_batches import read_record


def english(units):
    return [s for s in units if re.search("[a-z]", s)]


def sample(root, pairs, seed):
    rng = random.Random(seed)
    strata = defaultdict(lambda: ([], []))
    for line in (root/"train.jsonl").open():
        r = json.loads(line)
        action = r.get("text_review")
        if action not in {"format", "keep", "review"}:
            continue
        ref = tokenize_for_mer(r["text"])
        k = (r["source"], int(r["duration"] // 3), min(len(english(ref)), 5), len(ref) // 12)
        strata[k][action == "review"].append(r)
    eligible = []
    for negative, positive in strata.values():
        rng.shuffle(negative)
        rng.shuffle(positive)
        eligible.extend(zip(negative, positive))
    selected = rng.sample(eligible, min(len(eligible), pairs))
    rows = [dict(r, pair=i) for i, pair in enumerate(selected) for r in pair]
    rows.sort(key=lambda r: r["duration"])
    print("Matched", len(selected), "from", len(eligible), "pairs", flush=True)
    return rows


def summarize(results):
    groups = defaultdict(list)
    for row in results:
        groups[row["group"]].append(row)
    out = {}
    for group, items in groups.items():
        n = len(items)
        out[group] = {
            "n": n, "same": sum(r["edits"] == 0 for r in items),
            "same_english": sum(r["same_english"] for r in items),
            "micro_mer_pct": 100*sum(r["edits"] for r in items)/sum(r["units"] for r in items),
            "mean_mer_pct": 100*sum(r["edits"]/r["units"] for r in items)/n,
            "mer_over_25pct": sum(r["edits"] > .25*r["units"] for r in items),
            "sources": Counter(r["source"] for r in items),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speech", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--pairs", type=int, default=1024)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    rows = sample(args.speech, args.pairs, 174)
    if not rows:
        raise ValueError("No matched review pairs")
    args.out.mkdir(exist_ok=False, parents=True)
    run = _build_firered_transcribe_fn("FireRedTeam/FireRedASR2-AED", args.batch, beam_size=3)
    results = []
    with (args.out/"audit.jsonl").open("w") as audit:
        for i in range(0, len(rows), args.batch):
            block = rows[i:i+args.batch]
            hyps = run([read_record(args.speech, r) for r in block])
            for row, hyp in zip(block, hyps, strict=True):
                ref, pred = tokenize_for_mer(row["text"]), tokenize_for_mer(hyp)
                result = dict(pair=row["pair"], tar=row["tar"], member=row["member"],
                              group="flagged" if row["text_review"] == "review" else "control",
                              source=row["source"], units=len(ref), edits=_levenshtein(ref, pred),
                              same_english=english(ref) == english(pred), reference=row["text"], hyp=hyp)
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), file=audit)
            if i % 256 == 0:
                print(len(results), "/", len(rows), flush=True)
    out = summarize(results)
    (args.out/"metrics.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
