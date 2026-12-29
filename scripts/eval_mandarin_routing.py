#!/usr/bin/env python3
"""Compare speech inventories and routing decisions on one frozen development panel.

Usage: python scripts/eval_mandarin_routing.py --experiment lectureTransfer --data sourceDev --dev zhValidation \
    --fleurs fleurs --golden public_eval --panel devNativeM.json --scores styleDev.npy --readers bilingualDev.json
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch

from audit_expert_value import corpus
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.mandarin import keep_words,may_read,usable


def options(draft,reader):
    letters = len(re.findall("[a-zA-Z]",draft))
    han = sum("\u3400"<=c<="\u9fff" for c in draft)
    dialect = bool(re.search("[佢喺嘅咗冇啲係唔嗰嘢咩嚟咁]",draft))
    updated = keep_words(draft,reader) if letters and han>=12 and not dialect else reader
    if not usable(draft,updated):
        updated = draft
    return letters,han,dialect,updated


def collect(cases,initial,predictions):
    rows = []
    for (n,k,draft),(wave,ref,lang,key),reader in zip(initial,cases,predictions,strict=True):
        if (n,k)!=(len(wave),key):
            raise ValueError("The development recordings changed order")
        def error(h):
            return 100*compute_normalized_mer(ref,h,lang=lang,yue_semantic_parity=False)
        letters,han,dialect,update = options(draft,reader)
        a = error(draft)
        b = error(reader) if usable(draft,reader) else a
        c = error(update) if letters else b
        rows.append([n/16000,letters,han,dialect,may_read(draft),a,b,c])
    return np.array(rows)


def report(keys,name,rows,style):
    duration,letters,han,dialect,old,a,b,c = rows.T
    read,speech,accent,foreign = style.T
    clear = (dialect==0)&(han>=12)
    long = clear&(duration>=15)
    standard = clear&(accent<.25)&(foreign<.5)
    ordinary = clear&(letters==0)
    light = clear&(letters<=.4*han)
    trusted = (read>.5)&(accent<.15)
    trial = ((trusted&light)|(ordinary&(accent<.1)&(duration>=15)))
    policies = [a,np.where(old,b,a),np.where(standard&(letters==0),b,a),
                np.where(trusted&light,c,a),np.where(trial,c,a),
                np.where(ordinary|(long&light),c,a),
                np.where((han>=5)&(dialect==0)&(read>.7)&(letters==0),b,a)]
    for key in dict.fromkeys(keys):
        mask = keys==key
        if not clear[mask].any():
            continue
        print("Route",name,key,int(mask.sum()),np.round(np.mean(style[mask],0),2).tolist(),
              np.round([v[mask].mean() for v in policies],3).tolist(),
              int((mask&trial).sum()),flush=True)


def run(args):
    torch.set_num_threads(2)
    _,cases = corpus(args)
    initial = json.loads(args.panel.read_text())
    keys = np.asarray([k for _,k,_ in initial])
    if args.scores:
        style = np.load(args.scores)
    else:
        style = np.zeros((len(keys),4))
    for path in args.readers:
        rows = collect(cases,initial,json.loads(path.read_text()))
        if args.cache:
            np.savez(args.cache/(path.stem+"_scores.npz"),keys=keys,values=rows)
        report(keys,path.stem,rows,style)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("experiment","data","dev","fleurs","golden","panel"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--readers",nargs="+",type=Path,required=True)
    parser.add_argument("--scores",type=Path)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--limit",type=int,default=320)
    run(parser.parse_args())
