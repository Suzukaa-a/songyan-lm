#!/usr/bin/env python3
"""Replay typo_benchmark_v1 through librime, keeping cases with no candidate.

Usage: python scripts/build_ime_candidates.py --workspace DIR --out candidates.jsonl [--scheme-zip ZIP]
"""

import argparse
import json
from pathlib import Path

from eval_typo_benchmark import (
    BENCH_PATH, DEFAULT_SCHEME_ZIP, RimeSession, full_span_candidates, stage_unified_rime_workspace,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--keys", type=Path, help="Alternate held-out raw keys without references")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scheme-zip", type=Path, default=DEFAULT_SCHEME_ZIP)
    parser.add_argument("--correction", choices=["reference", "always", "never"], default="reference",
                        help="Use one setting for all keys, or replay the historical evaluation")
    args = parser.parse_args()
    stage_unified_rime_workspace(args.scheme_zip, args.workspace)
    rime = RimeSession(args.workspace.resolve())
    try:
        with args.out.open("w") as f:
            if args.keys:
                if args.correction == "reference":
                    parser.error("Select one correction policy for unlabeled keys")
                with args.keys.open() as keys:
                    cases = [json.loads(line) for line in keys]
                for layout, schema in (("full_pinyin", "songyan_pinyin"), ("flypy", "songyan_flypy")):
                    rime.select_schema(schema + ("_corr" if args.correction == "always" else ""))
                    for item in cases:
                        if item["layout"] == layout:
                            raw, _ = rime.decode(item["keys"], max_cands=16)
                            item["candidates"] = full_span_candidates(raw)
                for item in cases:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                print("Replayed", len(cases), "held-out keystrokes", flush=True)
                return
            bench = json.loads(BENCH_PATH.read_text())
            for layout, schema in (("full_pinyin", "songyan_pinyin"), ("flypy", "songyan_flypy")):
                for noisy in (False, True):
                    use_correction = noisy if args.correction == "reference" else args.correction == "always"
                    rime.select_schema(schema + ("_corr" if use_correction else ""))
                    total = top = reachable = 0
                    for category, rows in bench["splits"][layout].items():
                        if (category != "clean_guard") != noisy:
                            continue
                        for row in rows:
                            keys = row["noisy_keys"] if noisy else row["clean_keys"]
                            raw, _ = rime.decode(keys, max_cands=16)
                            cands = full_span_candidates(raw)
                            obj = dict(id=row["id"], layout=layout, category=category, keys=keys,
                                       ref=row["text"], candidates=cands)
                            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                            total += 1
                            top += row["text"] in cands[:1]
                            reachable += row["text"] in cands
                    print(layout, "noisy" if noisy else "clean", total, top, reachable, flush=True)
    finally:
        rime.close()


if __name__ == "__main__":
    main()
