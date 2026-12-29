#!/usr/bin/env python3
"""Compare the frozen keyboard's typing and text scores on spoken homophones.

Usage: python scripts/probe_typed_speech.py --pool pool --validation spellings passageSpelling
"""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import itertools
from pathlib import Path
import re

import numpy as np
from pypinyin import Style, lazy_pinyin
import torch

from evaluate_spoken_spellings import canonical, matching, rows
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, BOS_ID, EOS_ID


@lru_cache(None)
def syllable(c):
    return lazy_pinyin(c,style=Style.NORMAL)[0]


def options(text,acoustic,max_cost):
    for span in re.finditer("[一-鿿]{4,}",text):
        for p in range(span.start(),span.end()):
            original = text[p]
            alts = {}
            for char,cost in acoustic[p].items():
                if cost>max_cost:
                    continue
                c = canonical(char)
                if c==original or not matching(original,c):
                    continue
                alts[c] = min(cost,alts.get(c,np.inf))
            if alts:
                a = max(span.start(),p-3)
                b = min(span.end(),p+5)
                yield p,a,b,sorted(alts.items(),key=lambda x:x[1])[:3]


def prompts(tok,text,p,a,b,candidate):
    context = text[max(0,a-18):a]
    target = text[a:p]+candidate+text[p+1:b]
    sounds = [syllable(x) for x in text[a:b]]
    # Alternatives at a position use exactly the same sounds and the same prefix.
    prefix = tok.encode_ime_pinyin(context,sounds,"",add_eos=False)
    yield prefix, tok.encode(target)+[EOS_ID]
    yield [BOS_ID]+tok.encode(context), tok.encode(target)


@torch.no_grad()
def score(net,requests,batch_size,device):
    order = sorted(range(len(requests)),key=lambda i:sum(map(len,requests[i])))
    out = np.zeros(len(order),np.float32)
    for start in range(0,len(order),batch_size):
        pack = order[start:start+batch_size]
        width = sum(map(len,requests[pack[-1]]))-1
        inputs = np.zeros((len(pack),width),np.int64)
        labels = np.zeros_like(inputs)
        take = np.zeros_like(inputs,bool)
        for i,index in enumerate(pack):
            prefix,target = requests[index]
            sequence = prefix+target
            inputs[i,:len(sequence)-1] = sequence[:-1]
            labels[i,len(prefix)-1:len(sequence)-1] = target
            take[i,len(prefix)-1:len(sequence)-1] = True
        ix = torch.as_tensor(np.flatnonzero(take),device=device)
        x = torch.as_tensor(inputs,device=device)
        hidden = net.net(x,return_logits=False)["hidden"].flatten(0,1)[ix]
        logp = net.logits(hidden).log_softmax(-1)
        y = torch.as_tensor(labels[take],device=device)
        chosen = logp.gather(1,y[:,None]).flatten()
        sums = chosen.new_zeros(len(pack)).scatter_add_(0,ix//width,chosen)
        out[pack] = sums.cpu().numpy()
    return out


def evidence(net,tok,examples,batch_size,device):
    requests,locations = [],[]
    for i,(text,acoustic) in enumerate(examples):
        for p,a,b,alts in options(text,acoustic,7.):
            start = len(requests)
            for c,_ in [(text[p],0.),*alts]:
                requests.extend(prompts(tok,text,p,a,b,c))
            locations.append((i,p,start,alts))
    print("Keyboard alternatives",len(locations),"scored sequences",len(requests),flush=True)
    scores = score(net,requests,batch_size,device)
    results = [[] for _ in examples]
    for i,p,start,alts in locations:
        values = scores[start:start+2*(len(alts)+1)].reshape(-1,2)
        differences = values[1:]-values[0]
        results[i].append((p,[(c,float(d[0]),float(d[1]),cost,matching(examples[i][0][p],c))
                             for (c,cost),d in zip(alts,differences,strict=True)]))
    return results


def rerank(text,positions,typed,weight,margin,tone):
    updated = list(text)
    for p,alts in positions:
        choices = ((typed*py+(1-typed)*lm-weight*cost,other) for other,py,lm,cost,match in alts if match>=tone)
        best,c = max(choices,default=(-np.inf,None))
        if best>margin:
            updated[p] = c
    return "".join(updated)


def report(examples,predicted):
    groups = defaultdict(list)
    for (group,hyp,ref,_,_,_),alternatives in zip(examples,predicted,strict=True):
        cache = {}
        def cost(s):
            if s not in cache:
                cache[s] = 100*compute_normalized_mer(ref,s,yue_semantic_parity=False)
            return cache[s]
        src = cost(hyp)
        result = [src]
        for args in TRIALS:
            result.append(cost(rerank(hyp,alternatives,*args)))
        groups[group].append(result)
    for key,values in groups.items():
        x = np.array(values)
        y = x.mean(0)
        def effect(i):
            delta = x[:,i]-x[:,0]
            return (round(float(y[i]),4),int((delta<0).sum()),int((delta>0).sum()),TRIALS[i-1])
        print("Keyboard",key,len(values),round(y[0],4),"fixed",effect(1),"dev minima",
              [effect(min((i+1 for i,t in enumerate(TRIALS) if t[0]==a),key=lambda i:y[i])) for a in (0.,.5,1.)],flush=True)


TRIALS = [(.5,1.,2.,1),*itertools.product((0.,.5,1.),(.35,.7,1.,1.5),(0.,1.,2.,3.,5.),(1,2))]


def run(args):
    device = torch.device("cuda")
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.13)
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    net = MobileModel.from_checkpoint(args.pool/"keyboard.pt",tok).eval().to(device,dtype=torch.bfloat16)
    examples = []
    for path in args.validation:
        for file in (["fleurs_dev","held"] if path==args.validation[0] else ["held"]):
            for key,hyp,ref,t,src,acoustic in rows(path/(file+".jsonl")):
                if key in ("cmn","fleurs_dev","csw","regional_cmn"):
                    examples.append((path.name+"_"+key,hyp,ref,t,src,acoustic))
    result = evidence(net,tok,[(r[1],r[5]) for r in examples],args.batch,device)
    report(examples,result)
    print("Peak GiB",round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pool",type=Path,required=True)
    p.add_argument("--validation",type=Path,nargs="+",required=True)
    p.add_argument("--batch",type=int,default=64)
    run(p.parse_args())
