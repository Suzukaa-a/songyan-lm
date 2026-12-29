#!/usr/bin/env python3
"""Reuse real bilingual recordings missing from a narrower training manifest.

Usage: python scripts/prepare_supplemental_turns.py --speech readSpeech \
    --expanded pairedAll --out turnRealPlus
"""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import re


def prepare(speech, expanded, out):
    with (speech / "train.jsonl").open() as base:
        seen = {r["member"] for r in map(json.loads, base) if r["group"] == "csw"}
    out.mkdir(exist_ok=True, parents=True)
    shards = expanded / "real_shards"
    # Keep paths portable when restoring the corpus and the supplement together.
    relative = Path(os.path.relpath(shards, out))
    counts = Counter()
    with (expanded / "train.jsonl").open() as stream, (out / "train.jsonl").open("w") as dest:
        for record in map(json.loads, stream):
            if record["group"] != "csw" or record["member"] in seen:
                continue
            text = record["text"]
            if not re.search(r"[A-Za-z]", text) or not re.search(r"[\u4e00-\u9fff]", text):
                continue
            if record.get("is_synth") or record["source"] != "yodas2_zh000_exp_csw":
                raise ValueError("Unexpected source in the real speech supplement")
            name = record["tar"]
            if name != Path(name).name or not (shards / name).is_file():
                raise FileNotFoundError(name)
            record.update(is_synth=False, tar=str(relative / name))
            seen.add(record["member"])
            print(json.dumps(record, ensure_ascii=False), file=dest)
            counts[name] += 1
    print("Additional", sum(counts.values()), "from", len(counts), "shards")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for opt in ("speech", "expanded", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
