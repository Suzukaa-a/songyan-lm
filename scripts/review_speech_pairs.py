#!/usr/bin/env python3
"""Check independent agreement on unusual speech pairs and similar controls.

Usage: PYTHONPATH=src python scripts/review_speech_pairs.py --speech DIR --audit FILE.tsv \
  --acoustic DIR --tokenizer FILE --out FILE.tsv
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random

import torch

from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import read_record


def flagged(row):
    return float(row["nll"]) > 1.7 and int(row["edits"]) > .55 * max(1, int(row["ref"]))


def matched(path, seed):
    rng = random.Random(seed)
    primary, controls = {}, defaultdict(list)
    with path.open() as f:
        for entry in csv.DictReader(f, delimiter="\t"):
            if entry["shuffled"] != "0":
                continue
            i, source = int(entry["row"]), entry["source"]
            duration = round(float(entry["seconds"])*2)
            if flagged(entry):
                primary[i] = source, duration
            else:
                controls[source, duration].append(i)
    for pool in controls.values():
        rng.shuffle(pool)
    selected = {}
    for i, (source, duration) in primary.items():
        key = (source, duration)
        if not controls[key]:
            key = min((k for k, v in controls.items() if k[0] == source and v),
                      key=lambda k: abs(k[1]-duration))
        selected[i] = (i, source)
        selected[controls[key].pop()] = (i, source)
    return selected


@torch.no_grad()
def run(args):
    pairs = matched(args.audit, 8302)
    rows = []
    with (args.speech/"train.jsonl").open() as f:
        for i, line in enumerate(f):
            if i in pairs:
                pair, source = pairs[i]
                r = json.loads(line)
                if r["source"] != source:
                    raise ValueError("The audit and training manifest are in different orders")
                rows.append((i, pair, r))
    if len(rows) != len(pairs):
        raise ValueError("Missing examples in the training manifest")
    rows.sort(key=lambda row: row[2]["duration"])
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    summary = defaultdict(Counter)
    with args.out.open("x") as f:
        print("row\tpair\tsource\tseconds\tflagged\tmer", file=f)
        for i in range(0,len(rows), args.batch):
            batch = rows[i:i+args.batch]
            hidden, _, sizes, _ = speech.encode([read_record(args.speech, r) for _,_,r in batch])
            texts = speech.decode(speech.logits(hidden), sizes)
            for (idx, pair, r), text in zip(batch, texts, strict=True):
                mer = compute_normalized_mer(r["text"], text, lang=r["lang"], yue_semantic_parity=False)
                flag = int(idx == pair)
                print(idx, pair, r["source"], r["duration"], flag, round(mer, 5), sep="\t", file=f)
                stats = summary[flag]
                stats["n"] += 1
                stats["high"] += int(mer > .55)
                stats["low"] += int(mer <= .2)
                stats["exact"] += int(not mer)
            if not i % (args.batch*24):
                print(i,dict(summary))
    print("Complete",dict(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("speech", "audit", "acoustic", "tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    run(p.parse_args())
