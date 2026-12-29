#!/usr/bin/env python3
"""Measure the best independent substitutions supported by frozen acoustic choices.

Usage: python scripts/audit_review_capacity.py --pool pool --golden public_eval \
    --cache /dev/shm/songyan/frozennativeAttentionM.jsonl
The input is the reference-free cache produced by eval_keyboard_review. Only aggregate
counts leave this analysis. No oracle transcript is constructed or used for training.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from evaluate_spoken_spellings import canonical
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips, CLEAN_SPLITS
from songyan_omni.keyboard_review import Pronunciations
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from train_keyboard_review import windows


def minimum_edits(reference,options):
    row = list(range(len(reference)+1))
    for j,candidates in enumerate(options,1):
        before,row = row,[j]
        for i,token in enumerate(reference):
            row.append(min(before[i]+(token not in candidates),before[i+1]+1,row[-1]+1))
    return row[-1]


def alternatives(raw,text,acoustic,lang,ids,table):
    hypothesis = tokenize_for_mer(raw,lang=lang)
    base = [{c} for c in hypothesis]
    narrow = [c.copy() for c in base]
    broad = [c.copy() for c in base]
    all_phones = [c.copy() for c in base]
    if not acoustic:
        return base,narrow,broad,all_phones
    positions = [i for i,c in enumerate(hypothesis) if len(c)==1 and "一"<=c<="鿿"]
    offsets = [i for i,c in enumerate(text) if "一"<=c<="鿿"]
    if len(positions)!=len(offsets):
        raise ValueError("Normalization changed the number of Chinese characters")
    lookup = dict(zip(offsets,positions,strict=True))
    for _,options in windows(text,acoustic,ids,table,cutoff=7.):
        for _,p,_,proposed in options:
            narrow[lookup[p]].update(c for c,_,_ in proposed)
    for p,i in lookup.items():
        group = int(table.classes[ids[text[p]]]) if text[p] in ids else 0
        for token in acoustic[p]:
            c = canonical(token)
            broad[i].add(c)
            if group and c in ids and int(table.classes[ids[c]])==group:
                all_phones[i].add(c)
    return base,narrow,all_phones,broad


def run(args):
    with args.cache.open() as f:
        print("Frozen route",json.loads(next(f)))
        entries = {(split,k):data for split,k,*data in map(json.loads,f)}
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    table = Pronunciations.from_tokenizer(tok)
    results = defaultdict(list)
    for clip in load_clips(args.golden):
        if clip.split not in CLEAN_SPLITS:
            continue
        variants = alternatives(*entries[clip.split,clip.uid],clip.lang,tok.unicode_char_to_id,table)
        ref = tokenize_for_mer(clip.text,lang=clip.lang)
        counts = [minimum_edits(ref,v) for v in variants]
        results[clip.split].append([len(ref),*counts])
    print("Policy: original, keyboard, all homophones, all Han alternatives")
    for group,metrics in results.items():
        a = np.asarray(metrics)
        print("Minimum errors",group,len(a),a[:,1:].sum(0).tolist(),
              "MER",np.round((a[:,1:]*100/a[:,:1].clip(min=1)).mean(0),4).tolist())


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool","golden","cache"):
        p.add_argument("--"+key,type=Path,required=True)
    run(p.parse_args())
