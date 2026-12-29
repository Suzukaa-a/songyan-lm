#!/usr/bin/env python3
"""Expand acoustic wordpieces without changing any keyboard id or quantized backbone weight.

Usage: python scripts/extend_mandarin_reader.py --reader bilingualReader --speech-size 32768 \
    --english approvedBooks --out expandedReader
    For Mandarin names and code-switching, replace --english with --packed selection.json --eligible ids.jsonl.gz.
"""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path

import torch

from calibrate_mandarin_reader import permitted
from songyan_omni.aligned import NativeTranscriptControl
from songyan_omni.mandarin import source_bytes,MAX_EMISSIONS
from songyan_omni.tokenizer import BYTE_OFFSET
from songyan_omni.unified_batches import bucket


def extend(rows,counts,size):
    keep = set(rows)
    if not len(keep)==len(rows) or not len(rows)<size<=MAX_EMISSIONS-BYTE_OFFSET:
        raise ValueError(f"Choose a larger acoustic inventory with at most {MAX_EMISSIONS:,} rows including controls")
    order = sorted((k for k in counts if k not in keep and counts[k]>0),key=lambda k:(-counts[k],k))
    if len(order)<size-len(rows):
        raise ValueError("Insufficient labelled vocabulary to fill the additional rows")
    return list(rows)+order[:size-len(rows)]


def published_rows(args, cfg):
    roots = [Path(cfg[k]) for k in ("aishell","thchs","articles","speech")]
    roots += list(map(Path,cfg["switches"]))+[args.english]
    for path in roots:
        with (path/"train.jsonl").open() as f:
            yield from (r for r in map(json.loads,f) if permitted(r) and bucket(r)!="yue")


def training_rows(selection, eligible):
    from select_training_speech import selected_ids
    from train_mandarin_reader import packed_recordings

    groups = packed_recordings(selection.parent,json.loads(selection.read_text()),selected_ids(eligible))
    for _,clips in groups:
        for _,r in clips:
            yield r


def han_priority(raw):
    # Reserve the tail for names absent from the speech transcripts. Source merge
    # order breaks ties between equally frequent words.
    try:
        text = raw.decode()
    except UnicodeDecodeError:
        return .001
    han = sum("\u3400" <= c <= "\u9fff" for c in text)
    if han and han == len(text):
        return .15 if han == 1 else .1
    return .05 if han else .001


def run(args):
    torch.set_num_threads(2)
    cfg = json.loads((args.reader/"recipe.json").read_text())
    tok = NativeTranscriptControl(Path(cfg["source"])).source
    pieces = source_bytes(Path(cfg["source"]))
    rows = training_rows(args.packed,args.eligible) if args.packed else published_rows(args,cfg)
    by_type = {key:Counter() for key in ("cmn","csw","en")}
    while chunk := list(islice(rows,1024)):
        texts = [r["text"].replace(" ","") if bucket(r) in ("cmn","regional_cmn") else r["text"] for r in chunk]
        for r,ids in zip(chunk,tok(texts,add_special_tokens=False).input_ids,strict=True):
            key = bucket(r)
            by_type["cmn" if key=="regional_cmn" else key].update(ids)
    counts = Counter()
    if args.packed:
        counts.update({i:han_priority(raw) for i,raw in pieces.items() if len(raw)<=32})
    for key,weight in (("cmn",1.),("csw",cfg["switch_weight"]),("en",args.english_weight)):
        for i,n in by_type[key].items():
            if i in pieces and len(pieces[i])<=32:
                counts[i] += weight*n
    old = cfg["units"]
    new = extend(old,counts,args.speech_size-BYTE_OFFSET)
    for k,cnt in by_type.items():
        if not cnt:
            continue
        print("Acoustic coverage",k,cnt.total(),*[round(sum(cnt[i] for i in ids)/cnt.total(),7)
              for ids in (old,new)],flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    matrices = args.out/"matrices"
    if not matrices.exists():
        import os
        matrices.symlink_to(os.path.relpath(args.reader/"matrices",args.out),target_is_directory=True)
    if not matrices.samefile(args.reader/"matrices"):
        raise ValueError("Use the quantized encoder and decoder from the original reader")
    cfg.update(units=new,classes=len(new),out=str(args.out),parent=str(args.reader))
    if args.packed:
        cfg.update(packed=str(args.packed),eligible=str(args.eligible),shared=0)
    else:
        cfg.update(english=str(args.english),english_weight=args.english_weight)
    (args.out/"recipe.json").write_text(json.dumps(cfg))
    print("Expanded",len(old)+BYTE_OFFSET,len(new)+BYTE_OFFSET,"unchanged prefix",len(old),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reader","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--english",type=Path)
    source.add_argument("--packed",type=Path)
    parser.add_argument("--eligible",type=Path)
    parser.add_argument("--speech-size",type=int,required=True)
    parser.add_argument("--english-weight",type=float,default=.02)
    args = parser.parse_args()
    if bool(args.packed) != bool(args.eligible):
        parser.error("Use --packed and --eligible together")
    run(args)
