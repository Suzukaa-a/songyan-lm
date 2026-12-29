#!/usr/bin/env python3
"""Select original Mandarin spans for training-only acoustic substitutions.

Usage: python scripts/prepare_unit_text.py --cache /dev/shm/songyan/unitTraining \
    --pool pool --typing typing_fixed --source-tokenizer artifacts/v10/tokenizer_v10.json --articles articleTraining
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np
import torch

from probe_acoustic_units import typing_text
from songyan_omni.acoustic_vocabulary import readout_rows, source_pieces
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def training_runs(text, labels, same_tone, *, minimum, limit):
    # Keep the original order. Never join fragments separated by a missing character.
    run = []
    for c in text+" ":
        if c in labels:
            run.append(labels[c])
            if len(run)<limit:
                continue
        if len(run)>=minimum and sum(t in same_tone for t in run)>=2:
            yield run
        run = []


def collect(path, name, examples, labels, alternates, minimum, limit):
    seen = set()
    counts = Counter()
    with (path/(name+".u16")).open("wb") as f:
        for text in examples:
            counts["sources"] += 1
            for run in training_runs(text,labels,alternates,minimum=minimum,limit=limit):
                row = np.zeros(1+limit,dtype="<u2")
                row[0] = len(run)
                row[1:len(run)+1] = run
                key = row.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                f.write(key)
                counts["runs"] += 1
                counts["units"] += len(run)
    print("Unit text",name,dict(counts),flush=True)
    if not counts["runs"]:
        raise ValueError("No eligible training text for "+name)
    return limit+1


def prepare(args):
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    raw = source_pieces(json.loads((args.pool/"sense_tokens.json").read_text()))
    pieces = [raw[k].decode() for k,_ in readout_rows(tok,raw)]
    bank = torch.load(args.cache/"units.pt",map_location="cpu",weights_only=True,mmap=True)
    counts = Counter(bank["labels"])
    labels = {}
    for k,_ in counts.most_common():
        if re.fullmatch(r"[\u3400-\u9fff]",pieces[k]):
            labels.setdefault(pieces[k],k)
    print("Distinct recorded characters",len(labels),"same tone",len(bank["same_tone"]),flush=True)
    specs = {}
    with gzip.open(args.articles/"zh.jsonl.gz") as f:
        texts = (re.sub(r"[，、：“”《》；‘’]","",r["text"]) for r in map(json.loads,f))
        specs["articles"] = collect(args.cache,"articles",texts,labels,bank["same_tone"],14,76)
    texts = (s for _,s in typing_text(args.typing, args.source_tokenizer, args.seed, args.count, languages=("cmn",)))
    specs["keyboard"] = collect(args.cache,"keyboard",texts,labels,bank["same_tone"],7,56)
    (args.cache/"layout.json").write_text(json.dumps(specs))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for arg in ("cache","pool","typing","articles","source-tokenizer"):
        p.add_argument("--"+arg, required=True,type=Path)
    p.add_argument("--count",type=int,default=360000)
    p.add_argument("--seed",type=int,default=9813)
    prepare(p.parse_args())
