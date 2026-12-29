#!/usr/bin/env python3
"""Train an independent keyboard score on complete competing dictionary paths.

Usage: python scripts/train_phrase_ranking.py --groups contrasts/groups.jsonl \
    --base fluency/step_032000.pt --limit 160000 --out ranking --preflight
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
from itertools import islice
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.keystrokes import PhraseScorer
from songyan_omni.train_utils import cosine_warmup_lr_scale


def partition(gold):
    # Match the pretraining split by written phrase, including alternate
    # readings and duplicate key corruptions. Training phrases have <=19 glyphs.
    code = len(gold)
    for j in range(19):
        code = (code*131+gold[min(j,len(gold)-1)])%1000000007
    return code%503==0


def encode_options(paths, inventory, width, length):
    # KeyChoices puts the labelled path first. When enumeration needed an
    # extra slot, it was forced in from outside the normal list. Discard it
    # instead of teaching the ranker to prefer the least likely path.
    if not 2<=len(paths)<=width:
        return
    choices=[]
    for text,prior,cost in paths:
        seq=[inventory.get(c,0) for c in text]
        if not seq or len(seq)>length or not all(seq):
            return
        choices.append((seq,prior,cost))
    return choices


class Lists:
    def __init__(self,opts,chars,device):
        start=monotonic()
        n=opts.limit
        width, length = 12, 20
        tables=np.zeros((n,width,length),np.int16)
        bias=np.full((n,width),-np.inf,np.float32)
        edits=np.zeros((n,width),np.int16)
        held=np.zeros(n,bool)
        layout=np.zeros(n,int)
        sizes=np.zeros(n,int)
        counts=Counter()
        kept=0
        inv={c:i for i,c in enumerate(chars,1)}
        opener=gzip.open if opts.groups.suffix==".gz" else open
        with opener(opts.groups,"rt") as stream:
            for row in islice(stream,n):
                kind,gold_cost,_,paths=json.loads(row)
                choices=encode_options(paths,inv,width,length)
                if choices is None:
                    counts["outside"]+=1
                    continue
                for j,(seq,prior,cost) in enumerate(choices):
                    tables[kept,j,:len(seq)]=seq
                    bias[kept,j]=prior
                    edits[kept,j]=cost
                sizes[kept]=max(len(seq) for seq,_,_ in choices)
                layout[kept]=kind
                held[kept]=partition(choices[0][0])
                counts[(kind,int(gold_cost>0))]+=1
                kept+=1
        if sum(counts.values())!=n:
            raise ValueError("The requested prefix of the candidate corpus is incomplete")
        self.dev=np.flatnonzero(held[:kept])
        self.train=np.flatnonzero(~held[:kept])
        self.sizes=sizes[:kept]
        self.words=torch.as_tensor(tables[:kept],device=device)
        self.priors=torch.as_tensor(bias[:kept],device=device)
        self.edits=edits[:kept,0]
        self.layout=layout[:kept]
        print("Lists",dict(counts),"train",len(self.train),"dev",len(self.dev),
              "read",round(monotonic()-start,2),flush=True)

    def batches(self,seed,batch):
        rng=np.random.default_rng(seed)
        while True:
            order=rng.permutation(self.train)
            blocks=[]
            for start in range(0,len(order),batch*40):
                ids=order[start:start+batch*40]
                ids=ids[np.argsort(self.sizes[ids],kind="stable")]
                blocks.extend(ids[k:k+batch] for k in range(0,len(ids),batch))
            rng.shuffle(blocks)
            yield from blocks

    def select(self,ids):
        width=int(max(self.sizes[ids]))
        idx=torch.as_tensor(ids,device=self.words.device)
        return self.words[idx,:,:width].long(),self.priors[idx]


def scoring(net,words,prior,weight):
    value=net(words)
    # Each option is scored without its index, answer flag or competitors.
    return value+weight*prior,value


@torch.no_grad()
def report(net,data,batch,step,weight):
    net.eval()
    wins=[]
    for ids in np.array_split(data.dev,(len(data.dev)+batch-1)//batch):
        x,b=data.select(ids)
        score,model=scoring(net,x,b,weight)
        result=torch.stack([b,score,model.masked_fill(~torch.isfinite(b),-torch.inf)],dim=1)
        wins.append((result[:,:,0]>result[:,:,1:].amax(2)).cpu().numpy())
    wins=np.vstack(wins)
    for name,take in (("correct",data.edits[data.dev]==0),("typo",data.edits[data.dev]!=0)):
        print("Reserved",step,name,int(take.sum()),"prior combined text",
              wins[take].sum(0).tolist(),flush=True)
    net.train()


def train(opts):
    torch.manual_seed(opts.seed)
    torch.set_num_threads(1)
    old=torch.load(opts.base,map_location="cpu",weights_only=True)
    spec=old["spec"]
    if spec["task"]!="keyboard_contrast" or old["step"]!=spec["steps"]:
        raise ValueError("Start with the completed keyboard phrase model")
    net=PhraseScorer(len(spec["chars"]),spec["width"],spec["distances"]).cuda()
    net.load_state_dict(old["model"])
    print("Keyboard seed",old["step"],spec["width"],spec["distances"],flush=True)
    data=Lists(opts,spec["chars"],"cuda")
    if not len(data.dev):
        raise ValueError("Select more candidate groups to include reserved phrases")
    spec=dict(spec,task="keyboard_lists",initial_step=old["step"],limit=opts.limit,
              steps=opts.steps,seed=opts.seed,lr=opts.lr,batch=opts.batch,prior=opts.prior)
    opt=torch.optim.AdamW(net.parameters(),lr=opts.lr,weight_decay=.03,betas=(.9,.98),fused=True)
    if not opts.preflight:
        opts.out.mkdir(parents=True,exist_ok=True)
    report(net,data,opts.batch,0,opts.prior)
    stream=data.batches(opts.seed,opts.batch)
    start=monotonic()
    last=10 if opts.preflight else opts.steps
    monitor=torch.zeros(3,device="cuda")
    for step in range(1,last+1):
        ids=next(stream)
        x,b=data.select(ids)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=opts.lr*cosine_warmup_lr_scale(step,opts.steps,120,.12)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            score,model=scoring(net,x,b,opts.prior)
            loss=-score.log_softmax(1)[:,0].mean()+.0002*model[:,0].square().mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        monitor[0]+=len(ids)
        monitor[1]+=(score[:,0]>score[:,1:].amax(1)).sum()
        monitor[2]+=loss.detach()*len(ids)
        if step in (1,last) or step%100==0:
            n,hits,value=monitor.tolist()
            print("Rank",step,"loss",round(value/n,4),"correct",round(hits/n,4),
                  "norm",round(float(norm),4),"peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),
                  "time",round(monotonic()-start,2),flush=True)
            monitor.zero_()
        if step%opts.save_every==0 or step==last:
            report(net,data,opts.batch,step,opts.prior)
            if not opts.preflight:
                path=opts.out/f"step_{step:06d}.pt"
                tmp=path.with_suffix(".partial")
                torch.save(dict(spec=spec,step=step,model=net.state_dict(),optimizer=opt.state_dict()),tmp)
                tmp.replace(path)
                print("Saved",path,path.stat().st_size,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--groups",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--limit",type=int,required=True)
    p.add_argument("--batch",type=int,default=160)
    p.add_argument("--save-every",type=int,default=800)
    p.add_argument("--seed",type=int,default=8125)
    p.add_argument("--prior",type=float,default=.75)
    p.add_argument("--lr",type=float,default=.00015)
    p.add_argument("--preflight",action="store_true")
    train(p.parse_args())
