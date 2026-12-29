#!/usr/bin/env python3
"""Pack complete independent pronunciation and phrase counts for mapped mobile review.

Usage: python scripts/export_phrase_index.py --names names --articles wideTraining \
 --rules phraseRules.json --min-count 12 --out phrases.sypi
A zero minimum keeps public names only. No input transcripts or candidate lists are needed.
"""
import argparse
import gzip
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def emit(output, args):
    rules = json.loads(args.rules.read_text())
    for key, dimension in (("text", 29), ("peaks", 33)):
        values = rules[key]["weights"] + [rules[key]["bias"]]
        if len(values) != dimension+1 or not np.isfinite(values).all():
            raise ValueError("Invalid phrase weights")
        output.write(struct.pack(f"<{dimension+1}d", *values))
    phones = np.arange(65536,dtype="<u2")
    for char,phone in json.loads((args.names/"phones.json").read_text()).items():
        phones[ord(char)] = ord(phone)
    output.write(phones.tobytes())
    with gzip.open(args.names/"index.tsv.gz","rt",encoding="utf-8") as rows:
        for row in rows:
            key,word,votes = row.split("\t")
            if 3 <= len(word) <= 8:
                output.write(bytes((len(word),int(votes)))+word.encode("utf-16le"))
    output.write(b"\0\0")
    if not args.min_count:
        return
    # The reserve is only a capacity hint, not a limit on the number of suffixes.
    files = sorted(args.articles.glob("train-*.jsonl.gz"))
    if not files:
        raise ValueError("Missing isolated text shards")
    hint = min(210_000_000, sum(p.stat().st_size for p in files)*3//4)
    output.write(struct.pack("<I",hint))
    for path in files:
        with gzip.open(path,"rt",encoding="utf-8") as f:
            for _,text in map(json.loads,f):
                data = text.encode("utf-16le")
                if data:
                    output.write(struct.pack("<H",len(data)//2)+data)
    output.write(b"\0\0")


def build(args):
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        helper = Path(folder)/"pack_phrases"
        target = Path(folder)/args.out.name
        subprocess.run(["c++","-O3","-std=c++20",str(Path(__file__).with_name("pack_phrase_index.cc")),
                        "-o",helper],check=True)
        with subprocess.Popen([helper,str(args.min_count),target],stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                emit(proc.stdin,args)
            if proc.wait():
                raise RuntimeError("Could not pack phrase counts")
        target.replace(args.out)
    print("Phrase bytes",args.out.name,args.out.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("names","rules","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--articles",type=Path)
    p.add_argument("--min-count",type=int,required=True)
    args=p.parse_args()
    if args.min_count < 0 or (args.min_count and not args.articles):
        p.error("Choose a positive frequency with --articles or zero for public names only")
    build(args)

