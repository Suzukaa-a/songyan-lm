#!/usr/bin/env python3
"""Assess independent homophone correction on blind ASR hypotheses on a GPU.

Usage: python scripts/audit_spelling_context.py --dev devOptions.jsonl --names DIR \
    --checkpoint DIR --method csc
       python scripts/audit_spelling_context.py --golden public_eval --model verdict/temporalM \
    --names DIR --checkpoint DIR --method masked --margin 7
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from eval_name_inventory import examples
from songyan_omni.data_utils import compute_normalized_mer, to_simplified


def wordpieces(path):
    # The published vocabulary includes Unicode line separators as token values.
    with path.open(encoding="utf-8") as source:
        return [line.rstrip("\n") for line in source]


def encode(text, vocabulary, reading):
    # Retain positions in the original transcript across punctuation and word pieces.
    pattern = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z]+|[0-9]+|[^\s]")
    for token in pattern.finditer(text):
        word = token.group()
        yield token.start(), vocabulary.get(word.lower(), vocabulary["[UNK]"]), reading.get(word)


@torch.inference_mode()
def alternatives(args, texts):
    from transformers import BertForMaskedLM

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.2)
    tokens = wordpieces(args.checkpoint/"vocab.txt")
    vocabulary = {w:i for i,w in enumerate(tokens)}
    net = BertForMaskedLM.from_pretrained(args.checkpoint, local_files_only=True, weights_only=True)
    net = net.eval().cuda().bfloat16()
    reading = json.loads((args.names/"phones.json").read_text())
    if len(tokens) != net.config.vocab_size:
        raise ValueError("The tokenizer and model disagree on vocabulary size")
    mask = vocabulary["[MASK]"]
    print("Cloze model", args.checkpoint.name, args.method, sum(p.numel() for p in net.parameters()), flush=True)
    requests = []
    for n, text in enumerate(texts):
        units = list(encode(text, vocabulary, reading))
        for i in range(0,len(units),192):
            start = max(i-56,0)
            window = units[start:i+248]
            ids = [vocabulary["[CLS]"], *[v for _,v,_ in window], vocabulary["[SEP]"]]
            selected = [(j,p) for j,(p,w,sound) in enumerate(window,1) if sound is not None
                        and w!=vocabulary["[UNK]"] and i-start < j <= i-start+192]
            if args.method == "masked":
                requests.extend((n, ids, [(j,p)]) for j,p in selected)
            elif selected:
                requests.append((n,ids,selected))
    requests.sort(key=lambda a:len(a[1]))
    corrections = [[] for _ in texts]
    begin = monotonic()
    i = 0
    while i<len(requests):
        size = min(args.batch, max(8,12000//len(requests[i][1])))
        group = requests[i:i+size]
        ids = np.full((len(group),len(group[-1][1])),vocabulary["[PAD]"],dtype=np.int64)
        indices = []
        for r,(_,seq,keep) in enumerate(group):
            ids[r,:len(seq)] = seq
            for j,p in keep:
                indices.append((r,j,p,seq[j]))
                if args.method=="masked":
                    ids[r,j]=mask
        index = torch.as_tensor(indices,device="cuda")
        x = torch.from_numpy(ids).cuda()
        states = net.bert(x,attention_mask=x.ne(vocabulary["[PAD]"])).last_hidden_state
        logits = net.cls(states[index[:,0],index[:,1]]).float()
        top,choices = logits.max(-1)
        win = top-logits.gather(1,index[:,3,None]).squeeze(1)
        for (r,j,pos,old),best,gap in zip(indices,choices.tolist(),win.tolist(),strict=True):
            if old==best:
                continue
            replacement = tokens[best]
            if reading.get(replacement) != reading[tokens[old]]:
                continue
            corrections[group[r][0]].append((pos,replacement,gap))
        i += len(group)
    print("Cloze proposals", len(requests), sum(map(len,corrections)), "seconds", round(monotonic()-begin,2),
          "GiB",round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
    return corrections


def restore(text, changes, threshold):
    result = list(text)
    for i,c,gap in changes:
        if gap>=threshold:
            result[i] = c
    return "".join(result)


def run(args):
    entries = [(g,l,r,to_simplified(t)) for g,l,r,t in examples(args)]
    changes = alternatives(args,[row[3] for row in entries])
    def error(label,hyp,lang):
        return 100*compute_normalized_mer(label,hyp,lang=lang,yue_semantic_parity=False)
    base = np.array([error(label,text,lang) for _,lang,label,text in entries])
    groups = defaultdict(list)
    for i,(group,_,_,_) in enumerate(entries):
        groups[group].append(i)
    for margin in ([args.margin] if args.margin is not None else (0.,1.,2.,3.,4.,5.,6.,7.,8.,10.,12.)):
        new = base.copy()
        for i, ((_,lang,label,text),edits) in enumerate(zip(entries,changes,strict=True)):
            output = restore(text,edits,margin)
            if text!=output:
                new[i] = error(label,output,lang)
        delta = new-base
        print("Cloze effect", margin, int((delta<0).sum()), int((delta>0).sum()),round(delta.mean().item(),4),
              {g:round(delta[idx].mean().item(),4) for g,idx in groups.items() if np.any(delta[idx])},flush=True)
        if args.golden:
            for g, idx in groups.items():
                print("Cloze result",g,len(idx),round(float(base[idx].mean()),4),round(float(new[idx].mean()),4),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev",type=Path)
    mode.add_argument("--golden",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--names",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--method",choices=("masked","csc"),required=True)
    p.add_argument("--margin",type=float)
    p.add_argument("--batch",type=int,default=160)
    args=p.parse_args()
    if args.golden and (not args.model or args.margin is None):
        p.error("Hold the selection criterion fixed for blind evaluation")
    run(args)

