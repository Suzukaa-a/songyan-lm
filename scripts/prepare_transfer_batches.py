#!/usr/bin/env python3
"""Prepare final candidate lists for speech transfer, retaining whole recordings.

Usage: python scripts/prepare_transfer_batches.py --speech variedRouteSpeech --passages spokenPassage \
    --wild wildPassage --articles articleSpeech --fleurs /dev/shm/songyan/fleurs --data sourceDev \
    --dev /dev/shm/songyan/zhValidation --golden public_eval --singapore holdoutSG --out jointReadings
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from pack_reading_audio import reservation
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import bucket, read_record


def pool_name(source,row):
    review = row.get("review", row.get("text_review", "keep"))
    verified_passage = source == "passages" and review == "FireRedASR2-AED-CTC"
    if review not in ("format", "keep") and not verified_passage:
        return "review"
    if (row.get("is_synth") or row.get("val_bucket") or not .5<=row["duration"]<=35 or
            is_blacklisted_source(row["source"]) or uses_qwen_asr_transcript(row)):
        return "source"
    if re.search("[0-9０-９]",row["text"]):
        return "display"
    tag = bucket(row)
    if tag in ("en","yue","regional_cmn"):
        return tag
    if source=="articles":
        return "read"
    if source=="passages":
        return "continuous"
    if tag=="csw":
        return "switch"
    if source=="wild" and row["duration"]>=14:
        return "wild"
    if source=="speech":
        return "cmn"
    return "unused"


def build(args):
    hold,_ = reservation(args)
    for row in map(json.loads,(args.wild/"dev.jsonl").open()):
        hold.add_sample(row["text"],row["member"])
    hours = Counter()
    counts = Counter()
    origins = Counter()
    dropped = Counter()
    first = {}
    args.out.mkdir(parents=True,exist_ok=True)
    dest = args.out/"selected.jsonl.gz"
    seen = set()
    with gzip.open(dest.with_suffix(".pending"),"wt",compresslevel=3) as out:
        for key in ("speech","wild","passages","articles"):
            root = getattr(args,key)
            for i,row in enumerate(map(json.loads,(root/"train.jsonl").open())):
                name = pool_name(key,row)
                if name in ("source","review","display","unused"):
                    dropped[name] += 1
                    continue
                if hold.is_leaked(row["text"],row["source"],row["member"])[0]:
                    dropped["reserved"] += 1
                    continue
                uid = (row["source"],row["id"])
                if uid in seen:
                    dropped["repeated"] += 1
                    continue
                seen.add(uid)
                first.setdefault(name,(root,row))
                counts[name] += 1
                hours[name] += row["duration"]/3600
                origins[bucket(row)] += 1
                print(json.dumps([key,i,name],separators=(",",":")),file=out)
            print("Selected",key,dict(counts),dict(dropped),flush=True)
    for root,row in first.values():
        read_record(root,row)
    if set(origins)!={"cmn","csw","en","yue","regional_cmn"}:
        raise ValueError("Missing training language")
    dest.with_suffix(".pending").replace(dest)
    print("Inventory",dict(counts),{k:round(v,3)for k,v in hours.items()},"groups",dict(origins),
          "total",round(sum(hours.values()),3),"bytes",dest.stat().st_size,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for arg in ("speech","wild","articles","passages","data","fleurs","dev","singapore","golden","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    build(parser.parse_args())
