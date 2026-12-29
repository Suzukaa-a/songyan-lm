#!/usr/bin/env python3
"""Add verified spoken English to short and sustained batches without copying audio.

Usage: python scripts/index_spoken_windows.py --dialogue realDialogue --spoken variedTraining \
    --archives 6 --out everyday
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import tarfile

from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import bucket


def recordings(source, archives):
    # Freeze a numerical prefix so later arrivals never change an existing sampler.
    for i in range(archives):
        path = source/"real_shards"/f"varied_{i:03d}.tar"
        with tarfile.open(path) as pack:
            for row in map(json.loads, pack.extractfile("rows.jsonl")):
                if (row["tar"] != path.name or bucket(row) != "en" or row["group"] != "en"
                        or row["is_synth"] or row.get("val_bucket") or "span" in row or "turn" in row
                        or row["label_source"] != "published transcript" or is_blacklisted_source(row["source"])
                        or uses_qwen_asr_transcript(row)):
                    raise ValueError(f"Expected an intact English training window from {path.name}")
                yield row


def build(dialogue, spoken, archives, out):
    groups = {"short": [], "long": []}
    with (dialogue/"train.jsonl").open() as f:
        groups["short"].extend((dialogue, r) for r in map(json.loads, f))
    seen = {(r["source"], r["id"]) for _, r in groups["short"]}
    counts, seconds = Counter(), Counter()
    for row in recordings(spoken, archives):
        key = row["source"], row["id"]
        if key in seen:
            continue
        seen.add(key)
        duration = row["duration"]
        if 7 <= duration <= 16.1:
            length = "short"
        elif 22 <= duration <= 35:
            length = "long"
        else:
            raise ValueError(f"Unexpected English duration {duration}")
        groups[length].append((spoken, row))
        counts[length] += 1
        seconds[length] += duration
    if not counts["long"] or not counts["short"]:
        raise ValueError("Need both short and long recordings")
    for length, items in groups.items():
        store = out/length/"real_shards"
        store.mkdir(parents=True)
        paths = {}
        with (store.parent/"train.jsonl").open("w") as manifest:
            for root, row in items:
                name = row["tar"]
                if name not in paths:
                    paths[name] = root
                    (store/name).symlink_to((root/"real_shards"/name).resolve(strict=True))
                elif paths[name] != root:
                    raise ValueError("Duplicate archive name " + name)
                print(json.dumps(row, ensure_ascii=False), file=manifest)
        print("Additional English", length, counts[length], round(seconds[length]/3600, 3), "hours", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("spoken", "dialogue", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--archives", type=int, required=True)
    build(**vars(p.parse_args()))

