#!/usr/bin/env python3
"""Fit speech-only keyboard parameters to the actual alternatives of the ASR model.

Usage: python scripts/train_review_choices.py --pool pool --init acousticReading/step_006000.pt \
    --examples alignedReview --validation spellings passageSpelling --out pairedReading --until 20
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from prepare_review_choices import CUTOFF, DISTANCE
from songyan_omni.keyboard_review import KeyboardReview
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot
from train_keyboard_review import Cases, keyboard, validation


def assemble(rows,device):
    n = sum(len(opts) for _,opts in rows)
    width = max(len(x) for x,_ in rows)
    words = np.zeros((len(rows),width),dtype=np.int64)
    positions = np.empty(n,dtype=np.int64)
    ids = np.zeros((n,8),dtype=np.int64)
    costs = np.full((n,8),10000.,dtype=np.float32)
    labels = np.empty(n,dtype=np.int64)
    j = 0
    for r,(x,options) in enumerate(rows):
        words[r,:len(x)] = x
        for offset,proposed,evidence,label in options:
            positions[j] = r*width+offset
            ids[j,:len(proposed)] = proposed
            costs[j,:len(evidence)] = evidence
            labels[j] = label
            j+=1
    return [torch.as_tensor(x,device=device) for x in (words,positions,ids,costs,labels)]


class SpeechWindows:
    def __init__(self,args):
        self.batch,self.seed = args.batch,args.seed
        self.data = []
        totals = Counter()
        for source in args.sources:
            with gzip.open(args.examples/(source+".jsonl.gz"),"rt") as f:
                for x,options in map(json.loads,f):
                    self.data.append((x,options,source))
                    totals[source]+=1
        self.data.sort(key=lambda r:len(r[0]))
        self.seen = Counter()
        print("Paired training",len(self.data),dict(totals),"inputs",args.examples,flush=True)

    def draw(self,step):
        rng = random.Random(self.seed+step)
        b = rng.randrange(12)
        part = range(b*len(self.data)//12,(b+1)*len(self.data)//12)
        indices = rng.sample(part,self.batch)
        self.seen.update(self.data[i][2] for i in indices)
        return assemble([self.data[i][:2] for i in indices],"cuda")


def choice_loss(logits,ids,costs,labels,temperature):
    # The reference only selects a word in the supplied list. Acoustic gaps
    # and the weight of the observed form are identical at training and test.
    scores = logits.gather(1,ids)/temperature-costs
    loss = F.cross_entropy(scores,labels)
    with torch.no_grad():
        pred = scores.argmax(1)
        valid = labels.ne(-100)
        improved = (pred.eq(labels) & labels.gt(0)).sum()
        worse = (pred.ne(0) & labels.eq(0)).sum()
        stats = torch.stack([loss.detach(),valid.sum(),labels.gt(0).sum(),improved,worse])
    return loss,stats


def run(args):
    clock = monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.11)
    net,tok,table = keyboard(args.pool)
    examples = SpeechWindows(args)
    initial = torch.load(args.init,weights_only=True,map_location="cpu")
    spec = initial["spec"]
    model = KeyboardReview(net,spec["rank"]).cuda()
    if spec != dict(model.spec,language_layers=net.cfg.language_layers,base=str(args.pool/"keyboard.pt")):
        raise ValueError("Use the same keyboard as in pronunciation pretraining")
    if initial["schedule"].get("mask_basis")!="eligible_per_sequence":
        raise ValueError("Initialize from the character-based pretraining run")
    model.load_state_dict(initial["model"])
    print("Initialized",args.init,initial["step"],sum(t.numel() for t in model.parameters()),flush=True)
    plan = dict(steps=args.steps,lr=args.lr,warmup=args.warmup,sources=args.sources,
                temperature=args.temperature,distance=DISTANCE,cutoff=CUTOFF,init=str(args.init))
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.97),weight_decay=.02,fused=True)
    args.out.mkdir(parents=True,exist_ok=True)
    config = json.dumps({k:v for k,v in vars(args).items() if k not in ("until","resume","validation")},
                        default=str,indent=2)
    restored = 0
    if args.resume:
        if json.loads((args.out/"config.json").read_text())!=json.loads(config):
            raise ValueError("Resume with the original speech data")
        s = torch.load(args.resume,map_location="cpu",weights_only=True)
        if (s["spec"],s["schedule"],s["seed"],s["batch"])!=(spec,plan,args.seed,args.batch):
            raise ValueError("Resume with the same speech model and schedule")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"])
        torch.cuda.set_rng_state(s["gpu_rng"])
        restored = s["step"]
        print("Restored",restored,len(opt.state),"Adam states",flush=True)
    else:
        with (args.out/"config.json").open("x") as f:
            f.write(config)
    last = args.until or args.steps
    if not restored<last<=args.steps:
        raise ValueError("Choose a later step of the existing schedule")
    dev = None
    if last>=args.validate_every:
        dev = Cases(list(validation(args.validation)),tok,table,distance=DISTANCE,cutoff=CUTOFF)
    table = table.to("cuda")
    settings = [(args.temperature,0.),(args.temperature,1.5)]
    if dev and restored<args.validate_every:
        dev.assess(model,net,table,0,settings=settings)
    metrics = []
    for step in range(restored+1,last+1):
        words,locations,ids,costs,labels = examples.draw(step)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup,.1)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits = model(net,table,words,locations)
            loss,stats = choice_loss(logits,ids,costs,labels,args.temperature)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        metrics.append(torch.cat((stats,norm[None])))
        if step%100==0 or step<=restored+3 or step==last:
            values = torch.stack(metrics).mean(0).cpu().numpy().astype(float).round(4).tolist()
            print("Choice",step,values,"sources",dict(examples.seen),
                  "peak",round(torch.cuda.max_memory_allocated()/2**30,3),"time",round(monotonic()-clock,1),flush=True)
            metrics.clear()
        if step%args.save_every==0 or step==last:
            snapshot(args,step,model,opt,spec,plan)
        if dev and (step%args.validate_every==0 or step==args.steps):
            dev.assess(model,net,table,step,settings=settings)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool","init","examples","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--sources",nargs="+",default=["spellings","reviewRead","reviewSchool","reviewNews"])
    p.add_argument("--validation",nargs="+",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    for k,v in (("seed",40980),("steps",6000),("batch",96),("save-every",1000),
                ("validate-every",1000),("warmup",240)):
        p.add_argument("--"+k,type=int,default=v)
    p.add_argument("--lr",type=float,default=.00012)
    p.add_argument("--temperature",type=float,default=1.6)
    run(p.parse_args())

