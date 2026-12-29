#!/usr/bin/env python3
"""Paired resampling of speech errors with and without the keyboard experts.

Usage: python scripts/compare_shared_experts.py --golden public_eval --with-experts verdict/active --without-experts verdict/bypassed
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips,CLEAN_SPLITS


def analyze(golden,with_experts,without_experts):
    def read(root):
        return {(a["split"],a["id"]):a["hyp"] for a in map(json.loads,(root/"predictions.jsonl").open())}
    a,b=read(with_experts),read(without_experts)
    groups=defaultdict(list)
    for c in load_clips(golden):
        if c.split in CLEAN_SPLITS:
            pair=[compute_normalized_mer(c.text,x[c.split,c.uid],lang=c.lang,yue_semantic_parity=False)for x in (a,b)]
            groups[c.split].append(100*(pair[0]-pair[1]))
    rng=np.random.default_rng(2203819)
    draws={}
    means={}
    for group in CLEAN_SPLITS:
        e=np.array(groups[group])
        means[group]=e.mean()
        draws[group]=rng.choice(e,size=(6000,len(e)),replace=True).mean(1)
        print(group,"better",sum(e<0),"worse",sum(e>0),"delta",round(float(e.mean()),3))
    for kind,subset in (("clean",CLEAN_SPLITS),("mixed",CLEAN_SPLITS[1:3])):
        mid=float(np.mean([means[n]for n in subset]))
        distribution=np.stack([draws[n]for n in subset]).mean(0)
        print(kind,"pp",round(mid,3),"CI",np.round(np.quantile(distribution,[.025,.975]),3).tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("golden","with-experts","without-experts"):
        p.add_argument("--"+arg,type=Path,required=True)
    analyze(**vars(p.parse_args()))
