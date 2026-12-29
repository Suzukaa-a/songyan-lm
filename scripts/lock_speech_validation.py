#!/usr/bin/env python3
"""Keep the original speech validation split when adding new sources.

Usage: PYTHONPATH=src python scripts/lock_speech_validation.py --base corpus_clean \
       --speech corpus_full_hy4 --out corpus_fixed
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from songyan_omni.eval_isolator import EvalIsolator, normalize_for_isolation
from songyan_omni.unified_batches import bucket


def ngrams(text):
    s = normalize_for_isolation(text)
    return {s[i:i+12] for i in range(len(s)-11)}


def lock(base, speech, out):
    out.mkdir(exist_ok=False, parents=True)
    iso = EvalIsolator()
    original = list(map(json.loads, (base/"val.jsonl").open()))
    grams = defaultdict(set)
    for row in original:
        iso.add_sample(row["text"], row["member"])
        for part in ngrams(row["text"]):
            grams[part].add(row["member"])
    # Flag overlaps already seen by the parent checkpoint, without changing the paired panel.
    prior = set()
    with (base/"train.jsonl").open() as f:
        for r in map(json.loads, f):
            if iso.is_leaked(r["text"], audio_id=r["member"])[0]:
                for part in ngrams(r["text"]):
                    prior.update(grams.get(part, ()))
    for row in map(json.loads, (speech/"val.jsonl").open()):
        iso.add_sample(row["text"], row["member"])
    rep = json.loads((speech/"speech.json").read_text())
    hours, counts, excluded = Counter(), Counter(), Counter()
    with (speech/"train.jsonl").open() as f, (out/"train.jsonl").open("w") as dest:
        for line in f:
            row = json.loads(line)
            blocked, reason = iso.is_leaked(row["text"], audio_id=row["member"])
            if blocked:
                excluded[reason.split(":")[0]] += 1
                continue
            counts[row["source"]] += 1
            hours[row["source"]] += row["duration"] / 3600
            dest.write(line)
    (out/"real_shards").symlink_to((speech/"real_shards").resolve(strict=True))
    (out/"val.jsonl").symlink_to((base/"val.jsonl").resolve(strict=True))
    with (out/"independent.jsonl").open("w") as f:
        for row in original:
            if row["member"] not in prior:
                print(json.dumps(row, ensure_ascii=False), file=f)
    rep.update(hours=hours, counts=counts, total_hours=sum(hours.values()), held_out_overlap=excluded,
               original_panel=len(original), prior_phrase_overlap=len(prior))
    rep["stats"]["total_indexed"] = sum(counts.values()) + len(original)
    (out/"speech.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print("Original panel", len(original), "clean subset", dict(Counter(
        bucket(r) for r in original if r["member"] not in prior)), "removed", dict(excluded))
    print("Kept", sum(counts.values()), rep["total_hours"], "hours", len(counts), "sources")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("base", "speech", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    args = ap.parse_args()
    lock(args.base, args.speech, args.out)
