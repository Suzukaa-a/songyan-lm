#!/usr/bin/env python3
"""Attribute fixed English speech errors to coverage, spelling and temporal position.

Usage: python scripts/audit_speech_vocabulary.py --golden DIR --cmu cmudict.dict \
 --primary verdict/release --compare other1 other2
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import numpy as np

from analyze_unified_csw import align
from diagnose_sound_errors import english
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips


def inspect(ref, hyp, phones):
    pos, extra, dist = align(ref, hyp)
    errors = np.zeros(len(ref))
    classes = Counter(extra=len(extra))
    vowels = {"a","e","i","o","u","y"}
    for i,j in enumerate(pos):
        a = ref[i]
        b = hyp[j] if j is not None else ""
        if a == b:
            continue
        errors[i] += 1.
        if not b:
            classes["drop"] += 1
        elif any(c.isdigit() for c in (a+b)):
            classes["digits"] += 1
        elif a.rstrip("s") == b.rstrip("s"):
            classes["plural"] += 1
        elif phones.get(a,set()) & phones.get(b,set()):
            classes["homophone"] += 1
        elif a not in phones:
            classes["unlisted"] += 1
        elif b not in phones:
            classes["new_output"] += 1
        else:
            classes["ordinary"] += 1
        if a not in phones:
            classes["unlisted_all"] += 1
        if a in hyp:
            classes["also_heard"] += 1
        if j is not None and a in hyp[:j]:
            classes["heard_before"] += 1
        if j is not None and (a.startswith(b) or b.startswith(a)):
            classes["shared_start"] += 1
        if b and [x for x in a if x not in vowels] == [x for x in b if x not in vowels]:
            classes["same_consonants"] += 1
    for i,_ in extra:
        errors[min(i,len(ref)-1)] += 1.
    thirds=np.array([sum(x) for x in np.array_split(errors,3)])*100./len(ref)
    return classes,errors,dist*100./len(ref),thirds


def audit(args):
    bank = english(args.cmu)
    clips = [c for c in load_clips(args.golden) if c.split=="contextasr_en"]
    orig = []
    for folder in (args.primary,*args.compare):
        rows = {r["id"]:r["hyp"] for r in map(json.loads,(folder/"predictions.jsonl").open())
                if r["split"]=="contextasr_en"}
        if any(c.uid not in rows for c in clips):
            print("Speech vocabulary incomplete",folder.name,len(rows),flush=True)
            continue
        items, by_clip, errors, weighted = [], [], [], Counter()
        for t,c in enumerate(clips):
            ref,hyp = [tokenize_for_mer(x,lang=c.lang) for x in (c.text,rows[c.uid])]
            counts,diff,rate,thirds = inspect(ref,hyp,bank)
            weighted.update({k:v*100./len(ref) for k,v in counts.items()})
            errors.append(diff)
            items.append([rate,*thirds])
            if folder != args.primary:
                by_clip.append([100.*np.minimum(orig[t],diff).mean(),
                                100.*np.maximum(orig[t]-diff,0.).mean(),
                                100.*np.maximum(diff-orig[t],0.).mean()])
        if folder==args.primary:
            orig=errors
        print("Speech vocabulary",folder.name,len(items),"mer thirds",np.mean(items,0).round(4).tolist(),
              "edit units",int(sum(map(sum,errors))),flush=True)
        print("Speech vocabulary components",folder.name,{k:round(v/len(items),4) for k,v in weighted.items()},
              flush=True)
        if by_clip:
            print("Speech vocabulary aligned errors common primary_only other_only",folder.name,
                  np.mean(by_clip,0).round(4).tolist(),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("golden","cmu","primary"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--compare",type=Path,nargs="*",default=[])
    audit(p.parse_args())

