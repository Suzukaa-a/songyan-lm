#!/usr/bin/env python3
"""Test how much a second acoustic readout can add to long English recognition.

Usage: python scripts/audit_hybrid_words.py --parakeet DIR --fastconformer FILE \
 --data sourceDev --narration spokenR4 --golden public_eval --fleurs DIR
"""
from argparse import ArgumentParser
from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from audit_duration_search import search
from compare_english_acoustics import load
from train_english_expert import development
from songyan_omni.data_utils import tokenize_for_mer


def word_options(first, second):
    """Keep complete disagreement runs and never split a word."""
    align = SequenceMatcher(None,first,second,autojunk=False)
    for mark,i,j,k,l in align.get_opcodes():
        yield (first[i:j],) if mark=="equal" else (first[i:j],second[k:l])


def lower_bound(reference, segments):
    """Exact best edit distance through the two-output word lattice. For diagnosis only."""
    prev = list(range(len(reference)+1))
    for alternatives in segments:
        ends=[]
        for words in alternatives:
            row=prev
            for w in words:
                curr=[row[0]+1]
                for i,r in enumerate(reference,1):
                    curr.append(min(curr[-1]+1,row[i]+1,row[i-1]+(r!=w)))
                row=curr
            ends.append(row)
        prev=list(map(min,zip(*ends)))
    return prev[-1]


def results(text,first,second):
    from rapidfuzz.distance import Levenshtein
    ref,a,b=[tokenize_for_mer(x,lang="en") for x in (text,first,second)]
    x=Levenshtein.distance(a,ref)
    y=Levenshtein.distance(b,ref)
    z=lower_bound(ref,word_options(a,b))
    return np.array([x,y,min(x,y),z])*100./max(len(ref),1)


def hybrid(args):
    main,prep,words=load(args.parakeet,args.fastconformer,durations=True)
    aux,_,vocab=load(args.parakeet,args.fastconformer)
    if vocab!=words or aux.config.pad_token_id!=main.config.blank_token_id:
        raise ValueError("Unmatched lexical units")
    if any(not torch.equal(x,y) for x,y in zip(main.encoder.parameters(),aux.encoder.parameters(),strict=True)):
        raise ValueError("This comparison requires one shared encoder")
    return main,prep,words,aux.ctc_head


def validation(args):
    cases=development(args)
    if args.fleurs:
        from validate_fleurs import recordings
        excluded=set(map(tuple,json.loads((args.fleurs/"excluded.json").read_text())))
        for (wave,text,language,key),_,_ in recordings(args.fleurs,excluded):
            if language=="en":
                cases.append((wave,text,language,key+("_long" if len(wave)>=15*16000 else "_short")))
    return sorted(cases,key=lambda c:len(c[0]),reverse=True)


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12)
    main,prep,words,ctc=hybrid(args)
    cases=validation(args)
    stats=defaultdict(list)
    start=monotonic()
    for i in range(0,len(cases),args.batch):
        batch=cases[i:i+args.batch]
        x=prep([r[0] for r in batch],sampling_rate=16000,padding=True,return_attention_mask=True,
               return_tensors="pt").to("cuda")
        z=main.encoder(**x,output_attention_mask=True)
        lengths=z.attention_mask.sum(-1)
        draft,_=search(main,z.last_hidden_state,lengths,1)
        frame=ctc(z.last_hidden_state).argmax(-1).cpu()
        def render(ids):
            return "".join(words[idx] for idx in ids if idx<len(words)).replace("▁"," ").strip()
        for j,(_,ref,_,key) in enumerate(batch):
            a=render(draft[j,0].tolist())
            b=render(frame[j,:int(lengths[j])].unique_consecutive().tolist())
            stats[key].append(results(ref,a,b))
        if i%(8*args.batch)==0:
            print("Hybrid progress",i+len(batch),len(cases),"GiB",round(torch.cuda.max_memory_allocated()/2**30,3),
                  "seconds",round(monotonic()-start,1),flush=True)
    print("Hybrid columns duration ctc best_utterance best_blocks",flush=True)
    for key,rows in stats.items():
        print("Hybrid ceiling",key,len(rows),np.mean(rows,axis=0).round(4).tolist(),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("parakeet","fastconformer","narration","data","golden"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--fleurs",type=Path)
    p.add_argument("--batch",type=int,default=24)
    evaluate(p.parse_args())

