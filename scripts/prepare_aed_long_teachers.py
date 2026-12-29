#!/usr/bin/env python3
"""Convert independent ASR transcriptions to aligned, masked FireRed training targets.

Example: python scripts/prepare_aed_long_teachers.py --source FireRedASR2-AED --data features \
    --long long/*_train.jsonl --english cohere/*_train.jsonl --out teacher.json

Each UTF-8 JSON line has an id matching a training feature row and a text field.
A missing transcription is an error. An empty or unreliable one contributes no loss.
"""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path

import numpy as np

from songyan_omni.aed_transfer import aed_labels, END
from songyan_omni.ctc_choices import distance


def match(reference, proposed, *, limit=.25):
    """Use the teacher's history without promoting its substitutions or insertions."""
    if len(proposed) <= 1 or len(reference) <= 1 or proposed[-1] != END or reference[-1] != END:
        return None
    original, candidate = reference[:-1], proposed[:-1]
    if abs(len(original) - len(candidate)) > limit * len(original):
        return None
    rate = distance(original, candidate) / len(original)
    if rate > limit:
        return None
    mask = [False] * len(proposed)
    for a, b, count in SequenceMatcher(None, original, candidate, autojunk=False).get_matching_blocks():
        if count == 0:
            continue
        for j in range(b, b + count):
            mask[j] = candidate[j] > END
        if a + count == len(original) and b + count == len(candidate):
            mask[-1] = mask[-2]
    if not any(mask):
        return None
    return {"ids": proposed, "keep": mask, "quality": round((1 - rate)**3, 5)}


def read_transcripts(paths):
    result = {}
    for file in paths:
        with file.open(encoding="utf-8") as src:
            for row in map(json.loads, src):
                key, text = row["id"], row["text"]
                if not isinstance(text, str) or not isinstance(key, str) or key in result:
                    raise ValueError(f"Missing or duplicate transcription in {file.name}")
                accepted = row.get("stop", 0) == 0 and row.get("lang") != 0
                result[key] = text.strip() if accepted else ""
    return result


def prepare(args):
    from fireredasr2s.fireredasr2.tokenizer.aed_tokenizer import ChineseCharEnglishSpmTokenizer

    tokenizer = ChineseCharEnglishSpmTokenizer(str(args.source / "dict.txt"),
                                              str(args.source / "train_bpe1000.model"))
    teachers = {"long": read_transcripts(args.long), "english": read_transcripts(args.english)}
    accepted, total = Counter(), Counter()
    targets = {}
    for p in sorted(args.data.glob("*.npz")):
        with np.load(p) as z:
            for key, y, lang in zip(z["ids"].tolist(), z["tokens"], z["group"], strict=True):
                if key in targets:
                    raise ValueError("A recording occurs in two training shards")
                reference = y[y != -100].tolist()
                targets[key] = {}
                for model, rows in teachers.items():
                    if model == "english" and lang != 2:
                        continue
                    if key not in rows:
                        raise ValueError(f"Missing {model} training transcript in {p.name}")
                    text = rows[key]
                    candidate = None
                    if text:
                        _, labels = aed_labels(tokenizer, [text], "cpu")
                        candidate = match(reference, labels[0].tolist(), limit=args.max_edit_rate)
                    targets[key][model] = candidate
                    tag = (p.name.split("_")[0], model)
                    total[tag] += 1
                    accepted[tag] += int(candidate is not None)
    if not targets:
        raise ValueError("No labelled training shards")
    for tag, count in total.items():
        print(*tag, accepted[tag], "used of", count)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(targets, out, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("long", "english"):
        parser.add_argument("--" + name, required=True, type=Path, nargs="+")
    parser.add_argument("--max-edit-rate", type=float, default=.25)
    prepare(parser.parse_args())
