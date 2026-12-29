#!/usr/bin/env python3
"""Extend a mixed long-form training index with complete, approved English articles.

Usage: python scripts/index_connected_english.py --approved connectedTraining/en.jsonl.gz \
    --audio connectedAudio --base articleSeries/combined.jsonl.gz --out connectedSeries
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import tarfile

from read_encyclopedia import TRAIN


def passages(approved, audio):
    with gzip.open(approved, "rt") as f:
        eligible = {r["id"]: r for r in map(json.loads, f)}
    seen = set()
    for archive in sorted(audio.glob("train_en_*.tar")):
        with tarfile.open(archive) as pack:
            for row in map(json.loads, pack.extractfile("rows.jsonl")):
                key = row["id"]
                source = eligible.get(key)
                if (not source or key in seen or row["edition"] != "en" or row["tar"] != archive.name
                        or row["voice"] not in TRAIN["en"] or not row["is_synth"]
                        or row["source"] != "wikimedia/wikipedia:en:kokoro"
                        or any(row[k] != source[k] for k in ("text", "edition", "title"))):
                    raise ValueError(f"Unexpected training narration in {archive.name} at article {key}")
                seen.add(key)
                if 22 <= row["duration"] <= 33:
                    yield row


def extend(args):
    rows = list(passages(args.approved, args.audio))
    if not rows:
        raise ValueError("No approved long English recordings")
    dest = args.out/"combined.jsonl.gz"
    args.out.mkdir(parents=True, exist_ok=True)
    groups = Counter()
    with gzip.open(args.base, "rt") as src, gzip.open(dest, "xt") as out:
        for line in src:
            groups[json.loads(line)[0]] += 1
            out.write(line)
        for row in rows:
            out.write(json.dumps(["narrated_en", [[row["tar"], row["member"]]]])+"\n")
            groups["narrated_en"] += 1
    print("Connected English", len(rows), "hours", round(sum(r["duration"] for r in rows)/3600, 3),
          "voices", dict(Counter(r["voice"] for r in rows)))
    print("Long groups", dict(groups))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("base", "audio", "approved", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    extend(p.parse_args())
