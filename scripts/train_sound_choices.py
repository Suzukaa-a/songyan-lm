#!/usr/bin/env python3
"""Train the shared keyboard to compare CTC options against both sides of a spoken phrase.

Usage: python scripts/train_sound_choices.py --pool pool --examples heardOptions --data reviewText \
    --validation spellings passageSpelling --init acousticReading/step_012000.pt --out heardReview --until 24
Build --examples with prepare_review_choices.py --all-alternatives.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from prepare_review_choices import acoustic_windows
from songyan_omni.keyboard_review import AcousticReview
from songyan_omni.tokenizer import VOCAB_SIZE
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot
from train_keyboard_review import Cases, TextBank, keyboard, validation
from train_review_choices import assemble


def pack(batch):
    n = sum(len(items) for _,items,_ in batch)
    ids = np.zeros((n,8),dtype=np.int16)
    costs = np.zeros((n,8),dtype=np.float32)
    labels = np.zeros(n,dtype=np.int16)
    seq = np.zeros((len(batch),64),dtype=np.int16)
    keys = np.full((len(batch),64),-1,dtype=np.int32)
    j = 0
    for i,(words,items,_) in enumerate(batch):
        seq[i,:len(words)] = words
        for pos,choices,gaps,label in items:
            ids[j,:len(choices)] = choices
            costs[j,:len(gaps)] = gaps
            labels[j] = label
            keys[i,pos] = j
            j+=1
    return [torch.from_numpy(x) for x in (seq,keys,ids,costs,labels)]


class Observations:
    def __init__(self,rows,device):
        chunks = []
        idx = 0
        batch = []
        lens,source = [],[]
        def append():
            nonlocal idx
            result = pack(batch)
            mask = result[1].ge(0)
            result[1][mask]+=idx
            idx+=len(result[2])
            chunks.append(result)
            batch.clear()
        for r in rows:
            lens.append(len(r[0]))
            source.append(r[2])
            batch.append(r)
            if len(batch)==4096:
                append()
        if batch:
            append()
        self.seq,self.keys,self.ids,self.costs,self.labels = (
            torch.cat(t).to(device) for t in zip(*chunks,strict=True))
        self.source = np.asarray(source)
        order = np.argsort(lens)
        self.parts = [(x,int(lens[x[-1]])) for x in np.array_split(order,12) if len(x)]
        live = self.labels.ge(0)
        used = torch.arange(idx,device=device)[live]
        gold = self.ids[used,self.labels[live].long()].long()
        self.by_word = used[gold.argsort(stable=True)]
        self.count = torch.bincount(gold,minlength=VOCAB_SIZE)
        self.start = self.count.cumsum(0)-self.count
        self.hist = Counter()
        print("Real windows",tuple(self.seq.shape),idx,"represented",int((self.count>0).sum()),
              "valid",int(live.sum()),"changed",int((self.labels>0).sum()),flush=True)

    def proposals(self,words,keys,stride):
        device = words.device
        cols = torch.arange(words.size(1),device=device)
        shift = torch.randint(stride,(words.size(0),1),device=device)
        slots = (keys.ge(0) & ((cols+shift)%stride==0)).flatten().nonzero().flatten()
        rows = keys.flatten()[slots].long()
        return words,slots,self.ids[rows].long(),self.costs[rows],self.labels[rows].long()

    def actual(self,seed,batch,stride):
        rng = np.random.default_rng(seed)
        bucket,width = self.parts[rng.integers(len(self.parts))]
        take = rng.choice(bucket,size=batch,replace=True)
        self.hist.update(self.source[take].tolist())
        indices = torch.as_tensor(take,device=self.seq.device)
        words = self.seq.index_select(0,indices)[:,:width].long()
        return self.proposals(words,self.keys.index_select(0,indices)[:,:width],stride)

    def replay(self,words,stride):
        # Only replay naturally observed confusion sets. Identity, rank and gap
        # all come from one training recording of the chosen character.
        count = self.count[words]
        offsets = (torch.rand(words.shape,device=words.device)*count).long()
        selected = (self.start[words]+offsets).masked_fill(count==0,0)
        keys = self.by_word[selected].masked_fill(count==0,-1)
        words,slots,ids,gaps,labels = self.proposals(words,keys,stride)
        x = words.flatten().scatter(0,slots,ids[:,0]).view_as(words)
        noise = torch.empty_like(gaps[:,:1]).uniform_(.8,1.2)
        return x,slots,ids,gaps*noise,labels


def read_examples(args):
    for name in args.sources:
        with gzip.open(args.examples/(name+".jsonl.gz"),"rt") as f:
            for words,items in map(json.loads,f):
                yield words,items,name


class SoundCases(Cases):
    def __init__(self,examples,tok,stride):
        self.examples = examples
        self.data = []
        for idx,(_,text,_,acoustic) in enumerate(examples):
            for seq,options in acoustic_windows(text,acoustic,tok.unicode_char_to_id):
                for phase in range(stride):
                    group = [t for t in options if t[0]%stride==phase]
                    if group:
                        self.data.append((seq,idx,group))
        self.data.sort(key=lambda r:len(r[0]))

    @torch.inference_mode()
    def predict(self,model,net,table,*,batch=96,settings=((1.,1.),)):
        variants = [[list(e[1]) for e in self.examples] for _ in settings]
        for start in range(0,len(self.data),batch):
            region = self.data[start:start+batch]
            tasks,rows = [],[]
            for seq,k,group in region:
                tasks.extend((k,pos,chars) for _,pos,chars,_,_ in group)
                rows.append((seq,[(j,ids,costs,-100) for j,_,_,ids,costs in group]))
            words,slots,ids,costs,_ = assemble(rows,"cuda")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z = model(net,table,words,slots,ids,costs)
            for (k,pos,chars),row in zip(tasks,z.tolist(),strict=True):
                best = max(range(1,len(chars)),key=row.__getitem__)
                for (weight,threshold),out in zip(settings,variants,strict=True):
                    if weight*(row[best]-row[0])>threshold:
                        out[k][pos] = chars[best]
        return variants


def make_model(net,initial):
    spec = initial["spec"]
    model = AcousticReview(net,rank=spec["rank"])
    if (spec["mode"],spec["layers"],spec["dim"],spec["vocab"])!=(
            "pronunciation",len(net.layers),net.cfg.d_model,VOCAB_SIZE):
        raise ValueError("Expected the same keyboard and its pronunciation model")
    if initial["schedule"].get("mask_basis")!="eligible_per_sequence":
        raise ValueError("Use a pronunciation checkpoint trained with the correct masking rate")
    updates = dict(model.state_dict())
    updates.update(initial["model"])
    model.load_state_dict(updates)
    return model.cuda()


def objective(scores,labels):
    loss = F.cross_entropy(scores,labels)
    with torch.no_grad():
        pick = scores.argmax(1)
        stats = torch.stack((loss.detach(),labels.ge(0).sum(),labels.gt(0).sum(),
                             (labels.gt(0)&pick.eq(labels)).sum(),(labels.eq(0)&pick.ne(0)).sum()))
    return loss,stats


def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision("high")
    net,tok,table = keyboard(args.pool)
    initial = torch.load(args.init,map_location="cpu",weights_only=True)
    model = make_model(net,initial)
    print("Starting point",args.init,initial["step"],"params",sum(v.numel() for v in model.parameters()),flush=True)
    observed = Observations(read_examples(args),"cuda")
    text = TextBank(args.data,["article","keyboard"])
    plan = {k:v for k,v in vars(args).items() if k not in ("until","resume","validation")}
    plan = json.loads(json.dumps(plan,default=str))
    spec = dict(model.spec,base=str(args.pool/"keyboard.pt"),language_layers=net.cfg.language_layers)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,fused=True,weight_decay=.02)
    args.out.mkdir(exist_ok=True,parents=True)
    step = 0
    if args.resume:
        state = torch.load(args.resume,map_location="cpu",weights_only=True)
        if (state["spec"],state["schedule"])!=(spec,plan):
            raise ValueError("Use the original sources and settings for continuation")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        step = state["step"]
        print("Restored",step,len(opt.state),"Adam states",flush=True)
    else:
        with (args.out/"config.json").open("x") as f:
            json.dump(plan,f,indent=2)
    last = args.until or args.steps
    if not step<last<=args.steps:
        raise ValueError("Choose a later step in the same schedule")
    dev = SoundCases(list(validation(args.validation)),tok,args.stride) if last>=args.validate_every else None
    table = table.to("cuda")
    settings = [(1.,0.),(1.,1.),(1.,2.)]
    if dev and step<args.validate_every:
        dev.assess(model,net,table,step,settings=settings)
    stats = [[],[]]
    for t in range(step+1,last+1):
        use_text = t%args.period!=0
        if use_text:
            # The period is independent of the three-way text sampling cycle.
            data = observed.replay(text.draw(t,args.batch),args.stride)
        else:
            data = observed.actual(args.seed+t,args.batch,args.stride)
        words,slots,ids,gaps,targets = data
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(t,args.steps,args.warmup,.1)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores = model(net,table,words,slots,ids,gaps)
            loss,current = objective(scores,targets)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stats[int(use_text)].append(torch.cat([current,norm[None]]))
        if t%100==0 or t==last or t<=step+3:
            chunks = [torch.stack(x).mean(0).cpu().numpy().astype(float).round(4).tolist()
                      if x else [] for x in stats]
            print("Acoustic step",t,*chunks,"audio",dict(observed.hist),"text",dict(text.seen),
                  "peak",round(torch.cuda.max_memory_allocated()/2**30,3),
                  "seconds",round(monotonic()-start,1),flush=True)
            stats = [[],[]]
        if t%args.save_every==0 or t==last:
            snapshot(args,t,model,opt,spec,plan)
        if dev and (t%args.validate_every==0 or t==args.steps):
            dev.assess(model,net,table,t,settings=settings)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("init","examples","pool","data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--validation",nargs="+",type=Path,required=True)
    p.add_argument("--sources",nargs="+",default=["spellings","reviewRead","reviewSchool","reviewNews"])
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    p.add_argument("--lr",type=float,default=.00024)
    for name,v in (("steps",20000),("batch",96),("seed",159244),("stride",3),("period",2),
                   ("save-every",2000),("validate-every",2000),("warmup",500)):
        p.add_argument("--"+name,type=int,default=v)
    run(p.parse_args())
