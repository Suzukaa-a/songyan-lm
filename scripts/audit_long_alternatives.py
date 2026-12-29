#!/usr/bin/env python3
"""Count Mandarin errors that were present in the acoustic alternatives, without rescoring on references.

Usage: python scripts/audit_long_alternatives.py --experiment lectureTransfer --golden public_eval \
    --dev /dev/shm/songyan/zhValidation --fleurs /dev/shm/songyan/fleurs --native verdict/nativeAttentionM
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch
from pypinyin import Style, lazy_pinyin

from analyze_unified_csw import align
from audit_reading_fusion import spellings
from collect_phonetic_evidence import development
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips
from songyan_omni.routed_acoustic import acoustic_forward
from train_shared_readout import fixed_speech
from train_switch_density import setup
from validate_fleurs import entries, comparison_text


def character_units(text, options):
    labels,proposals = [],[]
    for c, candidates in zip(text,options,strict=True):
        if "\u4e00"<=c<="\u9fff":
            labels.append(c)
            proposals.append(candidates)
    return labels,proposals


def analyze(reference,final,greedy,choices,phones):
    def han(text):
        return [u for u in tokenize_for_mer(text) if len(u)==1 and "\u4e00"<=u<="\u9fff"]

    ref = han(reference)
    raw,available = character_units(greedy,choices)
    out = han(final)
    pos,extra,distance = align(ref,out)
    first,_,start = align(ref,raw)
    totals = Counter(units=len(ref),errors=distance,initial=start,insert=len(extra))
    for i,j in enumerate(pos):
        if j is None:
            totals["delete"] += 1
            continue
        gold,v = ref[i],out[j]
        if gold==v:
            continue
        totals["sub"] += 1
        same = phones.get(gold) and phones.get(gold)==phones.get(v)
        if same:
            totals["homophone"] += 1
        k = first[i]
        if k is None:
            continue
        if raw[k]==gold:
            totals["already"] += 1
            continue
        if raw[k]!=v:
            totals["other"] += 1
        options = available[k]
        if gold in options:
            totals["available"] += 1
            if same:
                totals["same_available"] += 1
            for limit in (1,2,4,8):
                if options[gold]<=limit:
                    totals[f"within_{limit}"] += 1
            rank = 1+list(options).index(gold)
            if rank==1:
                totals["runner_up"] += 1
            if rank<=4:
                totals["top_five"] += 1
    return totals


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.13)
    cfg = setup(args.experiment)
    phones = {chr(n):lazy_pinyin(chr(n),style=Style.NORMAL)[0] for n in range(0x4e00,0xa000)}
    results = defaultdict(Counter)
    target = ("contextasr_cmn","wsc_chuan_mandarin","ascend_zh","ascend_csw","cs_dialogue_test")
    outputs = {(r["split"],r["id"]):r["hyp"] for r in map(json.loads,(args.native/"predictions.jsonl").open())}
    rows = [(c.load(),c.text,outputs[c.split,c.uid],c.split) for c in load_clips(args.golden) if c.split in target]
    denied = {comparison_text(t) for _,t,_ in entries(args.fleurs/"cmn_hans_cn").values()}
    rows += [(w,t,None,"fleurs_dev") for w,t,_,_ in development(args.dev,denied)]
    rows.sort(key=lambda x:len(x[0]))
    with fixed_speech(cfg) as draft:
        for i in range(0,len(rows),12):
            batch = rows[i:i+12]
            z,sizes,_,_ = acoustic_forward(draft,[r[0] for r in batch])
            p,ids = z.float().log_softmax(-1).topk(17,dim=-1)
            ids[...,0] = z.argmax(-1)
            for (_,text,final,key),n,ranked,scores in zip(batch,sizes,ids.tolist(),p.tolist(),strict=True):
                raw,choices = spellings(draft.speech.pieces,ranked[:n],scores[:n])
                counts = analyze(text,final if final is not None else raw,raw,choices,phones)
                results[key].update(counts)
            if i%300==0:
                print("Processed",i+len(batch),len(rows),flush=True)
    for key,values in results.items():
        print("Character evidence",key,dict(values),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("experiment","golden","dev","fleurs","native"):
        p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
