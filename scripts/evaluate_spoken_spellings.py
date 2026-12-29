#!/usr/bin/env python3
"""Evaluate how well a character model can choose between real acoustic alternatives.

Usage: python scripts/evaluate_spoken_spellings.py --model experts/csc --data spellings \
    --validation fleurs_dev held
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import torch

from analyze_unified_csw import align
from audit_spelling_context import wordpieces
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer, to_simplified


@lru_cache(None)
def readings(c, tone):
    from pypinyin import Style, pinyin
    if not re.fullmatch("[一-鿿]", c):
        return set()
    return set(pinyin(c, style=Style.TONE3 if tone else Style.NORMAL,
                      heteronym=True, neutral_tone_with_five=True)[0])


def matching(x, y):
    if readings(x, True) & readings(y, True):
        return 2
    return int(bool(readings(x, False) & readings(y, False)))


@lru_cache(None)
def canonical(c):
    return to_simplified(c)


def rows(path):
    with path.open() as f:
        for group, text, ref, seconds, source, acoustic in map(json.loads, f):
            yield group, text, ref, seconds, source, acoustic


@torch.inference_mode()
def corrections(net, tokens, data, batch=96, method="direct"):
    vocab = {c: i for i,c in enumerate(tokens)}
    todo = []
    picks = [[] for _ in data]
    for row, (_,text,_,_,_,_) in enumerate(data):
        ids = [vocab["[CLS]"], *[vocab.get(c, vocab["[UNK]"]) for c in text], vocab["[SEP]"]]
        positions = [i+1 for i,c in enumerate(text) if ids[i+1]!=vocab["[UNK]"] and readings(c, False)]
        if positions:
            if method=="direct":
                todo.append((row, ids, positions))
            elif method=="masked":
                todo.extend((row, ids, [p]) for p in positions)
    todo.sort(key=lambda t: len(t[1]))
    for start in range(0, len(todo), batch):
        chunk = todo[start:start+batch]
        inputs = np.full((len(chunk),len(chunk[-1][1])), vocab["[PAD]"], dtype=np.int64)
        coords, proposals = [], []
        for r, (row,seq,pos) in enumerate(chunk):
            inputs[r,:len(seq)] = seq
            if method=="masked":
                inputs[r,pos] = vocab["[MASK]"]
            for j in pos:
                coords.append((r, j, seq[j]))
                proposals.append((row, j-1))
        x = torch.from_numpy(inputs).cuda()
        index = torch.as_tensor(coords, device=x.device)
        hidden = net.bert(x,attention_mask=x.ne(vocab["[PAD]"])).last_hidden_state
        logits = net.cls(hidden[index[:,0],index[:,1]]).float()
        relative = logits - logits.gather(1,index[:,2,None])
        top = relative.topk(10).indices.tolist()
        # Pull the acoustic alternatives as well. The most plausible pronunciation
        # need not be among the most frequent words in a text-only model.
        queries = []
        for (row,pos), likely in zip(proposals,top,strict=True):
            alts = data[row][-1][pos]
            forced = [vocab[canonical(c)] for c in alts if canonical(c) in vocab]
            queries.append(list(dict.fromkeys([*forced,*likely])))
        ids = [a + [0]*(18-len(a)) for a in queries]
        costs = relative.gather(1,torch.as_tensor(ids,device=x.device)).tolist()
        for (row,pos), keys, values in zip(proposals,queries,costs,strict=True):
            old = data[row][1][pos]
            ac = data[row][-1][pos]
            peaks = {}
            for char, cost in ac.items():
                choice = canonical(char)
                peaks[choice] = min(cost, peaks.get(choice, 20.))
            alternatives = []
            for idx, value in zip(keys,values):
                c = tokens[idx]
                if c==old or not readings(c,False):
                    continue
                same = matching(old,c)
                if same or c in peaks:
                    alternatives.append((c, value, peaks.get(c, 18.), same))
            if alternatives:
                picks[row].append((pos,alternatives))
    return picks


def apply(text, changes, weight, threshold, same):
    s = list(text)
    for pos, options in changes:
        candidates = [(lm-weight*min(ac,12), other) for other,lm,ac,m in options if m>=same]
        if candidates:
            gain,c = max(candidates)
            if gain>threshold:
                s[pos] = c
    return "".join(s)


def summarize(group, pairs, proposals):
    def error(text, ref):
        lang = "yue" if group=="yue" else "cmn"
        return 100*compute_normalized_mer(ref,text,lang=lang,yue_semantic_parity=False)

    base = np.asarray([error(t,r) for _,t,r,*_ in pairs])
    results = []
    for same in (0,1,2):
        for weight in (0.,.25,.75,1.5):
            for threshold in (0.,1.,2.,4.,6.):
                d = []
                for (_,t,r,*_), options in zip(pairs,proposals,strict=True):
                    new = apply(t,options,weight,threshold,same)
                    d.append(error(new,r)-base[len(d)] if t!=new else 0.)
                diff = np.asarray(d)
                results.append((round((diff+base).mean().item(),4), same, weight, threshold,
                                int((diff<0).sum()),int((diff>0).sum())))
    print("Correction",group,len(base),round(base.mean().item(),4),"direct",results[0],
          "phonetic",results[20],"fusion",results[26],"dev best",min(results),flush=True)


def oracle(pairs, proposals):
    counts = Counter()
    for (_, t, r, _, _, alts), options in zip(pairs,proposals,strict=True):
        # Restrict this diagnostic to unambiguous character offsets.
        if re.fullmatch("[一-鿿]+",t) is None:
            continue
        ref = tokenize_for_mer(r)
        loc, ins, d = align(ref,list(t))
        counts.update(characters=len(ref), errors=d, utterances=1)
        selected = dict(options)
        for j, pos in enumerate(loc):
            if pos is None or t[pos]==ref[j]:
                continue
            counts["sub"] += 1
            choices = selected.get(pos,[])
            counts["proposed"] += int(any(c==ref[j] for c,*_ in choices))
            counts["acoustic"] += int(any(canonical(c)==ref[j] for c in alts[pos]))
            counts["same"] += int(matching(t[pos],ref[j])>0)
            counts["prefers"] += int(any(c==ref[j] and v>0 for c,v,*_ in choices))
    return dict(counts)


def run(args):
    from transformers import BertForMaskedLM

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.2)
    tokens = wordpieces(args.model/"vocab.txt")
    net = BertForMaskedLM.from_pretrained(args.model, local_files_only=True, weights_only=True,
                                          dtype=torch.bfloat16).eval().cuda()
    print("Character model",args.model,len(tokens),sum(p.numel() for p in net.parameters()),flush=True)
    for file in args.validation:
        data = list(rows(args.data/(file+".jsonl")))
        groups = defaultdict(list)
        for row in data:
            groups[row[0]].append(row)
        for group, pairs in groups.items():
            if args.groups and group not in args.groups:
                continue
            proposals = corrections(net,tokens,pairs,method=args.method)
            print("Oracle availability",group,oracle(pairs,proposals),flush=True)
            summarize(group,pairs,proposals)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--validation",nargs="+",choices=["fleurs_dev","held"],default=["fleurs_dev","held"])
    ap.add_argument("--groups",nargs="+")
    ap.add_argument("--method",choices=("direct","masked"),default="direct")
    run(ap.parse_args())
