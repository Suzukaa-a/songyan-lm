#!/usr/bin/env python3
"""Add distinct narration voices and article IDs to a stratified speech corpus.

Usage: python scripts/index_narration.py --base pairedR4 --audio narration --out spokenR4
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import tarfile

from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.unified_batches import read_record


def index(args):
    report = json.loads((args.base / "speech.json").read_text())
    shards = args.out / "real_shards"
    shards.mkdir(parents=True)
    for f in (args.base / "real_shards").glob("*.tar"):
        (shards / f.name).symlink_to(f.resolve(strict=True))
    seen = {"held": set(), "train": set()}
    voices = {"held": set(), "train": set()}
    totals = Counter()
    for split, name in [("held", "dev.jsonl"), ("train", "train.jsonl")]:
        shutil.copyfile(args.base / name, args.out / name)
        if split == "held" and args.train_only:
            continue
        with (args.out / name).open("a") as out:
            for f in sorted(args.audio.glob(split+"_*.tar")):
                (shards / f.name).symlink_to(f.resolve(strict=True))
                with tarfile.open(f) as pack:
                    rows = list(map(json.loads, pack.extractfile("rows.jsonl")))
                for i, row in enumerate(rows):
                    sample = row["edition"], row["id"]
                    if sample in seen[split] or row["tar"] != f.name:
                        raise ValueError("Duplicate article or incorrect audio index in "+f.name)
                    seen[split].add(sample)
                    voices[split].add(row["voice"])
                    group = "narrated_"+row["lang"]
                    row["group"] = group
                    totals[split, group] += 1
                    if i in (0, len(rows)-1) or not i % 53:
                        read_record(args.out, row)
                    if split == "train":
                        for prefix, field, inc in [("counts", row["source"], 1), ("hours", group, row["duration"]/3600),
                                                   ("groups", group, 1), ("shards", row["tar"], 1)]:
                            report[prefix][field] = report[prefix].get(field, 0)+inc
                    else:
                        report["dev"][group] = report["dev"].get(group, 0)+1
                    print(json.dumps(row, ensure_ascii=False), file=out)
    if seen["held"] & seen["train"] or voices["held"] & voices["train"]:
        raise ValueError("Validation must use different articles and voices.")
    for lang in ("en", "cmn"):
        required = ("train",) if args.train_only else seen
        if not all(totals[k, "narrated_"+lang] for k in required):
            raise ValueError(f"Missing narration for {lang} in {', '.join(required)}")
        orig = report["weights"][lang]
        report["weights"]["narrated_"+lang] = orig*args.fraction
        report["weights"][lang] = orig*(1.-args.fraction)
    held = {normalize_for_isolation(r["text"]) for r in map(json.loads, (args.out / "dev.jsonl").open())}
    overlap = sum(normalize_for_isolation(r["text"]) in held
                  for r in map(json.loads, (args.out / "train.jsonl").open()))
    if overlap:
        raise ValueError(f"{overlap} training sentences overlap validation")
    (args.out / "speech.json").write_text(json.dumps(report, indent=2))
    print("Independent articles and voices", totals, {k: len(v) for k,v in voices.items()})
    print("Hours", report["hours"], "weights",report["weights"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "audio", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--fraction", type=float, default=.5)
    p.add_argument("--train-only", action="store_true", help="Preserve base validation without adding held-out narration")
    index(p.parse_args())

