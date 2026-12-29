#!/usr/bin/env python3
"""Select training IDs across speech tasks, with one set of held-out recordings.

Usage: python scripts/select_training_speech.py --experiment lectureTransfer --reader bilingualReader \
    --data sourceDev --dev zhValidation --fleurs fleurs --golden public_eval --singapore holdoutSG \
    --meeting meetingOnly --reserved-evaluations reserved --out eligible.jsonl.gz
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path


def selected_ids(path):
    with gzip.open(path, "rt") as f:
        return {tuple(row) for row in map(json.loads, f)}


def held_out(args, cfg):
    from pack_mandarin_readings import blocked_samples
    from songyan_omni.data_utils import to_simplified

    for attr in ("speech","passages","wild"):
        setattr(args, attr, getattr(cfg, attr))
    held = blocked_samples(args)
    for directory in (cfg.speech, cfg.passages, cfg.wild):
        with (directory/"dev.jsonl").open() as dev:
            for row in map(json.loads, dev):
                held.add_sample(to_simplified(row["text"]), row["id"])

    return held


def select(args):
    from calibrate_mandarin_reader import permitted
    from songyan_omni.data_utils import to_simplified
    from train_bilingual_transfer import AudioBatches
    from train_mandarin_reader import dataset
    from train_switch_density import setup

    cfg = setup(args.experiment)
    held = held_out(args, cfg)
    shared = AudioBatches(cfg)
    reader = dataset(args.reader, args.experiment, True, extended=True)
    included, rejected = set(), {}
    def examine(r):
        key = (r["source"], r["id"])
        if not permitted(r):
            rejected[key] = "source"
            return
        for text in {r["text"], to_simplified(r["text"])}:
            overlap, reason = held.is_leaked(text, r["source"], r["id"])
            if overlap or r["member"] in held.audio_ids:
                rejected[key] = reason.partition(":")[0] or "member"
                return
        included.add(key)

    for samples in shared.samples.values():
        for _, row in samples:
            examine(row)
    for _, clips in reader:
        for _, row in clips:
            examine(row)
        # Long-form supervision joins recordings at speaker turns. Exclude
        # matches spanning such boundaries from the reader too.
        if len(clips) > 1 and held.is_leaked("".join(r["text"] for _,r in clips))[0]:
            for _, row in clips:
                rejected.setdefault((row["source"],row["id"]), "joined")

    included.difference_update(rejected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out.with_suffix(".pending"), "wt", compresslevel=5) as out:
        for key in sorted(included):
            print(json.dumps(key, separators=(",",":")), file=out)
    args.out.with_suffix(".pending").replace(args.out)
    print("Training IDs", len(included), "excluded", dict(Counter(rejected.values())),
          "bytes", args.out.stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("reader", "experiment", "data", "dev", "fleurs", "golden", "singapore", "meeting",
                "reserved-evaluations", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    select(p.parse_args())
