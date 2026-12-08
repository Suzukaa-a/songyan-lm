#!/usr/bin/env python3
"""Print accuracy and latency tables for harness result files (jsonl).

Usage:
  python3 scripts/e2e_summarize.py RUN.jsonl [RUN2.jsonl ...]

With two or more files the first is the baseline: columns are shown side by side and the number
of top-1 changes between the first two runs is reported. Latency is per key (process_key plus
context read), in milliseconds.
"""
import json
import statistics
import sys
from collections import defaultdict


def load(path):
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, f)}


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0.0


def main(paths):
    runs = [load(p) for p in paths]
    groups = defaultdict(list)
    for case_id, row in runs[0].items():
        groups[(row["schema"], row["cat"])].append(case_id)

    header = f"{'schema':15s} {'category':17s} {'n':>4s} "
    header += " ".join(f"{'top1/top5 #' + str(i):>16s}" for i in range(len(runs)))
    print(header)
    for (schema, cat), ids in sorted(groups.items()):
        row = f"{schema:15s} {cat:17s} {len(ids):4d} "
        for run in runs:
            top1 = sum(1 for i in ids if run[i]["cands"][:1] == [run[i]["target"]])
            top5 = sum(1 for i in ids if run[i]["target"] in run[i]["cands"][:5])
            row += f"{100 * top1 / len(ids):7.1f}/{100 * top5 / len(ids):5.1f}   "
        print(row)

    for schema in sorted({r["schema"] for r in runs[0].values()}):
        for k, run in enumerate(runs):
            lat = [x for r in run.values() if r["schema"] == schema for x in r["lat"]]
            if not lat:
                continue
            print(
                f"{schema} [#{k}] per-key ms: mean {statistics.mean(lat):.3f} "
                f"p50 {percentile(lat, .5):.3f} p95 {percentile(lat, .95):.3f} "
                f"p99 {percentile(lat, .99):.3f} max {max(lat):.1f} | keys {len(lat)}"
            )

    if len(runs) >= 2:
        a, b = runs[0], runs[1]
        changed = [i for i in a if i in b and a[i]["cands"][:1] != b[i]["cands"][:1]]
        gained = sum(1 for i in changed if b[i]["cands"][:1] == [b[i]["target"]])
        lost = sum(1 for i in changed if a[i]["cands"][:1] == [a[i]["target"]])
        print(f"top1 changed on {len(changed)} items: gained {gained}, lost {lost}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
