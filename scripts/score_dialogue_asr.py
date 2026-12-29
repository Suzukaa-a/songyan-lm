#!/usr/bin/env python3
"""Pair CS-Dialogue hypotheses by source ID and PCM length, then bootstrap by session.

Usage: python scripts/score_dialogue_asr.py --references dialogue.json.gz --included held.npy \
    --system A a.json.gz --system B b.json.gz
Predictions are JSON arrays of [id, sample_count, text] or maps from ID to
[sample_count, text, ...]. The first system is the baseline for paired intervals.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np

from analyze_unified_csw import align
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_dialogue_references


def load_hypotheses(source, panel):
    with (gzip.open if source.suffix==".gz" else open)(source,"rt",encoding="utf-8") as stream:
        data=json.load(stream)
    rows=([int(i),*row] for i,row in data.items()) if isinstance(data,dict) else data
    texts={}
    lengths={idx:n for idx,n,*_ in panel}
    for i,n,text,*_ in rows:
        if i in texts or lengths.get(i)!=n or not isinstance(text,str):
            raise ValueError(f"Unmatched or duplicate hypothesis in {source} at {i}")
        texts[i]=text
    if texts.keys()!=lengths.keys():
        raise ValueError(f"Missing {len(lengths)-len(texts)} recordings in {source}")
    return [texts[i] for i, *_ in panel]


def dictation_tokens(words):
    # Diagnostic only, for conversational Mandarin. Keep brief standalone
    # answers, acknowledgements, the term 呃逆 and the verb phrase 打呃.
    if len(words)<3:
        return words
    out=[]
    for j,w in enumerate(words):
        if w=="呃" and ((j and words[j-1]=="打") or words[j+1:j+2]==["逆"]):
            out.append(w)
        elif w not in {"呃","uh","um"}:
            out.append(w)
    return out or words


def error_rates(targets, words):
    # Keep every original reference intact after removing corpus event tags.
    # The second score measures the *same* output transformation on every system.
    values=[]
    extra=Counter()
    for ref,text in zip(targets,words,strict=True):
        hyp=tokenize_for_mer(text,lang="cmn")
        _,ins,edits=align(ref,hyp)
        extra.update(hyp[j] for _,j in ins)
        filtered=dictation_tokens(hyp)
        clean=align(ref,filtered)[2] if filtered!=hyp else edits
        values.append([edits,clean])
    return np.array(values,dtype=np.float64),extra


def paired_intervals(rates,groups,*,weights=None):
    """Resample whole conversations and recompute the weighted difference on each draw."""
    _,idx=np.unique(groups,return_inverse=True)
    counts=np.bincount(idx,weights=weights)
    draws=np.random.default_rng(1067).integers(len(counts),size=(5000,len(counts)))
    denom=counts[draws].sum(1)
    diffs=rates[:1]-rates[1:]
    if weights is not None:
        diffs=diffs*weights
    return [np.quantile(np.bincount(idx,weights=row)[draws].sum(1)/denom,[.025,.975]).round(3).tolist()
            for row in diffs]


def reference_group(words):
    han = any(re.search("[㐀-鿿]",w) for w in words)
    latin = any(re.search("[a-zA-Z]",w) for w in words)
    if han and latin:
        return "mixed"
    if latin:
        return "English"
    return "Mandarin" if han else "other"


def report(panel,included,systems):
    if included.shape!=(len(panel),) or included.dtype!=np.bool_:
        raise ValueError("Expected one boolean inclusion flag per recording")
    keys=np.flatnonzero(included)
    targets=[tokenize_for_mer(panel[i][2],lang="cmn") for i in keys]
    units=np.array(list(map(len,targets)))
    if not units.size or not units.all():
        raise ValueError("Expected nonempty speech references")
    languages=np.array([reference_group(row) for row in targets])
    groups=np.array([re.search(r"_U(\d+)_",panel[i][-1]).group(1)for i in keys])
    total=[]
    for name,path in systems:
        words=load_hypotheses(Path(path),panel)
        errors,extra=error_rates(targets,[words[i]for i in keys])
        print(name,"raw edits",int(errors[:,0].sum()),"insertions",sum(extra.values()),
              "hesitations",{w:extra[w]for w in ["呃","嗯","啊","uh","um"]},flush=True)
        total.append(errors)
    raw=np.stack(total)
    print("Systems",*[name for name,_ in systems])
    for group in ("all","Mandarin","mixed","English","other"):
        mask = units>0 if group=="all" else languages==group
        if not mask.any():
            continue
        print(group,int(mask.sum()),"sessions",len(set(groups[mask])),"units",int(units[mask].sum()))
        for col,kind in enumerate(("verbatim","dictation")):
            errors=raw[:,mask,col]
            rates=100*errors/units[mask]
            pooled=100*errors.sum(1)/units[mask].sum()
            print(kind,"MER",rates.mean(1).round(3),"by unit",pooled.round(3),
                  "first minus others, 95% CI",paired_intervals(rates,groups[mask]),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--references",type=Path,required=True)
    p.add_argument("--included",type=Path,required=True)
    p.add_argument("--system",nargs=2,action="append",required=True,metavar=("NAME","FILE"))
    args=p.parse_args()
    report(load_dialogue_references(args.references),np.load(args.included,allow_pickle=False),args.system)
