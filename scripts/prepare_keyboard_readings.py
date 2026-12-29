#!/usr/bin/env python3
"""Pack already approved training text as single-glyph Songyan tokens for pronunciation training.

Usage: python scripts/prepare_keyboard_readings.py --tokenizer pool/tokenizer.json --out reviewText \
    --articles readingTraining --speech variedRouteSpeech --passages spokenPassage --wild wildPassage \
    --data sourceDev --golden public_eval --dev /dev/shm/songyan/zhValidation \
    --fleurs /dev/shm/songyan/fleurs --singapore holdoutSG --meeting /dev/shm/songyan/meetingOnly \
    --reserved-evaluations /dev/shm/songyan
Run again with --typing typing_fixed --original artifacts/v10/tokenizer_v10.json instead of --articles.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing
from pathlib import Path
import re
from time import monotonic

import numpy as np

from pack_mandarin_readings import blocked_samples
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, UNK_ID


GLYPHS = re.compile("[一-鿿]{6,}")


def segments(text,width):
    for span in GLYPHS.finditer(text):
        value = span[0]
        for start in range(0,len(value),width):
            segment = value[start:start+width]
            if len(segment)>=6:
                yield segment


def articles(path):
    with gzip.open(path,"rt") as f:
        for article,text in map(json.loads,f):
            yield int(article), text


def keyboard_text(root,tokenizer,shard,parts):
    info = json.loads((root/"typing.json").read_text())
    groups = {info["groups"][k] for k in ("cmn","csw","slang")}
    original = SongyanUnifiedTokenizer.load(tokenizer)
    table = original.id_to_bytes
    ids = np.memmap(root/"ids.u16",dtype="<u2",mode="r")
    rows = np.memmap(root/"index.u32",dtype="<u4",mode="r").reshape(-1,4)
    start = len(rows)*shard//parts
    stop = len(rows)*(shard+1)//parts
    subset = rows[start:stop]
    for i in np.flatnonzero(np.isin(subset[:,3],list(groups))):
        offset,n,first,_ = map(int,subset[i])
        # Reconstruct the surface with the original text tokenizer. Word pieces
        # are not interchangeable with the keyboard after acoustic initialization.
        text = b"".join(table[t] for t in ids[offset+first:offset+n-1]).decode()
        yield start+int(i), text


def write_part(job):
    source,shard,parts,filename = job
    ident = f"{source}_{shard:02d}"
    out = args.out/ident
    tmp = out.with_suffix(".tmp")
    stream = articles(filename) if source=="article" else keyboard_text(args.typing,args.original,shard,parts)
    stats = Counter()
    block = np.zeros((4096,args.width),dtype="<u2")
    count = 0
    with tmp.open("wb") as data:
        for _,text in stream:
            if protected.is_leaked(text)[0]:
                stats["reserved"] += 1
                continue
            for run in segments(text,args.width):
                key = np.frombuffer(run.encode("utf-16le"),dtype="<u2")
                tok = glyphs[key]
                if (tok==UNK_ID).sum()*4>len(tok):
                    stats["rare"] += 1
                    continue
                block[count,:len(tok)] = tok
                count += 1
                stats["segments"] += 1
                stats["characters"] += len(tok)
                if count==len(block):
                    data.write(block.tobytes())
                    count = 0
                    block.fill(0)
        data.write(block[:count].tobytes())
    if not stats["segments"]:
        raise ValueError("The selected corpus has no eligible text")
    tmp.replace(out.with_suffix(".u16"))
    print("Packed",ident,dict(stats),flush=True)
    return ident,stats


def run(options):
    global args,protected,glyphs
    args = options
    args.out.mkdir(parents=True,exist_ok=True)
    start = monotonic()
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    glyphs = np.full(65536,UNK_ID,dtype="<u2")
    for c,id_ in tok.unicode_char_to_id.items():
        if ord(c)<len(glyphs):
            glyphs[ord(c)] = id_
    protected = blocked_samples(args)
    if args.articles:
        source = "article"
        files = sorted(args.articles.glob("train-*.jsonl.gz"))
        if len(files)!=6:
            raise ValueError("Use all six reviewed training shards")
        tasks = [(source,i,len(files),f) for i,f in enumerate(files)]
    else:
        source = "keyboard"
        tasks = [(source,i,args.workers,None) for i in range(args.workers)]
    # The GPU training host runs Linux. Workers share the immutable exclusion
    # cache via copy-on-write and each writes one independent tensor file.
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        parts = dict(pool.map(write_part,tasks))
    info = dict(width=args.width,parts=parts)
    file = args.out/(source+".json")
    file.write_text(json.dumps(info,sort_keys=True,indent=2))
    print("Text corpus",source,dict(sum(parts.values(),Counter())),file.stat().st_size,
          "seconds",round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("tokenizer","out","speech","passages","wild","data","golden","dev","fleurs",
                "singapore","meeting","reserved-evaluations"):
        p.add_argument("--"+key,type=Path,required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--articles",type=Path)
    mode.add_argument("--typing",type=Path)
    p.add_argument("--original",type=Path)
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--workers",type=int,default=6)
    opt = p.parse_args()
    if opt.typing and not opt.original:
        p.error("Select the original tokenizer for the packed typing corpus")
    run(opt)
