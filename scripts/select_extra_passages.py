#!/usr/bin/env python3
"""Filter recovered public training passages against reserved speech and the current training mix.

Usage: python scripts/select_extra_passages.py --input supplementalPassage --out checkedPassages \
    --experiment lectureTransfer --speech variedRouteSpeech --passages spokenPassage --wild wildPassage \
    --data sourceDev --dev /dev/shm/songyan/zhValidation --fleurs /dev/shm/songyan/fleurs \
    --singapore holdoutSG --golden public_eval --meeting /dev/shm/songyan/meetingOnly \
    --reserved-evaluations /dev/shm/songyan
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

from pack_mandarin_readings import blocked_samples
from score_training_speech import from_experiment
from songyan_omni.data_utils import to_simplified
from songyan_omni.eval_isolator import normalize_for_isolation, uses_qwen_asr_transcript
from songyan_omni.unified_batches import read_record

SOURCES = ("TTS-AGI/emilia-yodas:CMN", "TTS-AGI/emilia-yodas:EN", "espnet/yodas-granary:en")


def run(args):
    hold = blocked_samples(args)
    with (args.input/"dev.jsonl").open() as dev:
        for r in map(json.loads, dev):
            hold.add_sample(to_simplified(r["text"]), r["member"])
    records = from_experiment(args.experiment)
    seen = set()
    prompts = set()
    for group in records.values():
        for _, row in group:
            seen.add((row["source"], row["id"]))
            prompts.add(normalize_for_isolation(row["text"]))
    store = args.out/"real_shards"
    store.mkdir(parents=True, exist_ok=True)
    counts, kept, hours = Counter(), Counter(), Counter()
    with (args.input/"train.jsonl").open() as src, (args.out/"train.jsonl").open("w") as dest, \
            gzip.open(args.out/"train.jsonl.gz", "wt") as backup:
        for row in map(json.loads, src):
            source = row["source"]
            if source not in SOURCES or row.get("is_synth") or row.get("val_bucket") or uses_qwen_asr_transcript(row):
                raise ValueError("Unexpected supplementary speech source")
            key = (source, row["id"])
            text = to_simplified(row["text"]) if row["lang"] == "cmn" else row["text"]
            prompt = normalize_for_isolation(text)
            if key in seen or prompt in prompts:
                counts["duplicate"] += 1
                continue
            if not 1. <= row["duration"] <= 35. or len(prompt) < 4:
                counts["length"] += 1
                continue
            leaked, reason = hold.is_leaked(text, source, row["member"])
            if leaked:
                counts[reason.split(":")[0]] += 1
                continue
            link = store/row["tar"]
            if not link.exists():
                link.symlink_to((args.input/"real_shards"/row["tar"]).resolve(strict=True))
                read_record(args.out, row)
            seen.add(key)
            prompts.add(prompt)
            row["text"] = text
            kept[row["group"]] += 1
            hours[row["group"]] += row["duration"]/3600
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            print(line, file=backup)
            print(line, file=dest)
    print("Passages", dict(kept), "hours", {k:round(h,3) for k,h in hours.items()},
          "excluded", dict(counts), "total", sum(kept.values()),
          "index", (args.out/"train.jsonl.gz").stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for field in ("input","out","experiment","speech","passages","wild","data","dev","fleurs",
                  "singapore","golden","meeting","reserved-evaluations"):
        p.add_argument("--"+field, type=Path, required=True)
    run(p.parse_args())
