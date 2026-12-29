#!/usr/bin/env python3
"""Replay every key and a deletion on held-out input without a dictionary server or audio.

Usage: PYTHONPATH=src python scripts/eval_compose_latency.py --lib LIB --keyboard FILE \
    --spelling FILE --held calibration.json --out DIR [--compare PREVIOUS_DIR]
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

from eval_mobile_runtime import Session, Spelling, ms


def run(args):
    records = json.loads(args.held.read_text())
    rows = [r for r in records if r["split"] == "validation"]
    session = Session(args.lib, args.keyboard)
    spelling = Spelling(args.lib, args.spelling)
    timers = defaultdict(list)
    results = []
    try:
        for row in rows[::args.stride]:
            session.forward([1])
            keys = row["keys"]
            edits = list(range(1, len(keys)+1)) + [len(keys)-1, len(keys)]
            for size in edits:
                if size == 0:
                    continue
                start = perf_counter_ns()
                candidates = spelling.compose(session, row["layout"], keys[:size])
                elapsed = perf_counter_ns()-start
                timers["all"].append(elapsed)
                timers[row["layout"]].append(elapsed)
                timers["long" if size>=20 else "short"].append(elapsed)
                results.append([row["id"],size,candidates])
    finally:
        spelling.close()
        session.close()
    stats = {k:ms(v) for k,v in timers.items()}
    if args.compare:
        baseline = json.loads((args.compare/"paths.json").read_text())
        if baseline != json.loads(json.dumps(results)):
            raise ValueError("Candidate text, order or edit cost changed during key replay")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"paths.json").write_text(json.dumps(results, ensure_ascii=False))
    (args.out/"latency.json").write_text(json.dumps(stats, indent=2))
    print(args.out, stats, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("lib","keyboard","spelling","held","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--compare", type=Path)
    run(p.parse_args())
