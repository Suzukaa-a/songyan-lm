#!/usr/bin/env python3
"""Build a five-way training stream from the restored speech archives.

Usage: python scripts/index_recovered_speech.py --pool pool --common-voice common_voice \
       --metadata recovered_cv --out speech
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random

from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.unified_batches import bucket, read_record


def records(args):
    paths = ([args.pool / (name + ".jsonl") for name in args.archives]
             if args.archives else sorted(args.pool.glob("*.jsonl")))
    for f in paths:
        with f.open() as data:
            for r in map(json.loads, data):
                yield args.pool / r["tar"], r
    if not args.metadata:
        return
    for lang, split in [("en", "train"), ("yue", "validated")]:
        with gzip.open(args.metadata / f"{lang}.jsonl.gz", "rt") as data:
            for r in map(json.loads, data):
                yield args.common_voice / "audio" / lang / split / r["tar"], r


def prepare(args):
    store = args.out / "real_shards"
    store.mkdir(parents=True)
    rng = random.Random(25)
    development, train, groups, sources, hours = Counter(), Counter(), Counter(), Counter(), Counter()
    with (args.out / "train.jsonl").open("w") as f, (args.out / "dev.jsonl").open("w") as val:
        for path, row in records(args):
            link = store / row["tar"]
            if not link.exists():
                link.symlink_to(path.resolve(strict=True))
                read_record(args.out, row)
            row["is_regional"] = row["group"] == "regional_cmn"
            row["group"] = bucket(row)
            name = row["group"]
            key = normalize_for_isolation(row["text"])
            # All readings of a held-out sentence must stay on the same side.
            split = int.from_bytes(hashlib.blake2s(key.encode(), digest_size=4).digest(), "little")
            cutoff = {"en": 4, "regional_cmn": 75, "yue": 30, "csw": 30, "cmn": 12}[name]
            if split % 1000 < cutoff:
                development[name] += 1
                print(json.dumps(row, ensure_ascii=False), file=val)
                continue
            if rng.random() < .0005:
                read_record(args.out, row)
            train[name] += 1
            groups[row["tar"]] += 1
            sources[row["source"]] += 1
            hours[name] += row["duration"] / 3600
            print(json.dumps(row, ensure_ascii=False), file=f)
    weights = {k: v/sum(train.values()) for k, v in train.items()}
    summary = dict(counts=sources, groups=train, shards=groups, hours=hours, dev=development, weights=weights)
    (args.out / "speech.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pool", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--common-voice", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--archives", nargs="+", help="Only these recovered archive stems, in order")
    opts = parser.parse_args()
    if bool(opts.common_voice) != bool(opts.metadata):
        parser.error("Specify --metadata and --common-voice together for extra Common Voice recordings")
    prepare(opts)

