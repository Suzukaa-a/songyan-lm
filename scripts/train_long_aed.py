#!/usr/bin/env python3
"""Fit low-rank updates on independent long audio, replaying shorter utterances.

Usage: python scripts/train_long_aed.py --source FireRedASR2-AED --vectors step_001000.pt \
    --calibration calEnc24.pt --cache frozenAudio --train reviewAudio24 --extension acousticMix24 \
    --long longSpeech24 --out speechUpdates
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

from train_mobile_aed_qat import unseen_transcripts
from songyan_omni.aed_adaptation import SpeechAdapter
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide, START, PAD
from songyan_omni.train_utils import cosine_warmup_lr_scale


def beam_inputs(labels):
    # Shift labels by one timestep with the same padding as the native decoder.
    y = torch.nn.utils.rnn.pad_sequence(labels,batch_first=True,padding_value=-100)
    x = torch.full_like(y,PAD)
    x[:,0] = START
    x[:,1:] = torch.where(y[:,1:] != -100,y[:,:-1],PAD)
    return x, y


def batches(pool, lengths, batch, seed):
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(pool)
        units = []
        width = batch*40
        for start in range(0,len(order),width):
            block = order[start:start+width]
            block = block[np.argsort(lengths[block],kind="stable")]
            units.extend(block[i:i+batch]for i in range(0,len(block),batch))
        rng.shuffle(units)
        yield from units


def split_sources(labels, boundary, first_long, quality):
    # Two entire long-form sources are used exclusively for validation here.
    # They include read Mandarin and spontaneous code-switched dialogue.
    held = unseen_transcripts(labels,boundary)
    short = np.arange(boundary,first_long)
    long = np.arange(first_long,len(labels))
    separate = np.array([labels[i][1].split(":")[0] in ("uncutDialogue","articleSpeech") for i in long])
    valid = long[separate]
    fitting = long[~separate]
    # Skip gross transcript/audio mismatches only. Confidence never generates
    # positive labels and neither validation set is filtered by model scores.
    use = (quality[fitting,0]<2.5)&(quality[fitting,1]<.55)
    return short, fitting[use], held, valid


def split_books(labels, boundary, first_long, lengths, seed):
    """Reserve complete readers and withhold their prompts from replay."""
    books = np.arange(first_long,len(labels))
    readers = np.array([r[1].split(":")[1] for r in labels[first_long:]])
    reserved = np.random.default_rng(seed).permutation(np.unique(readers))
    picked = np.isin(readers,reserved[:max(1,len(reserved)//10)])
    dev = books[picked]
    replay = [i for i in range(boundary,first_long) if labels[i][2]=="en"]
    def prompt(i):
        return tuple(tokenize_for_mer(labels[i][3],lang="en"))
    held = {prompt(i) for i in dev}
    pool = np.array([i for i in [*replay,*books[~picked]] if prompt(i) not in held],dtype=np.int64)
    short = (lengths[pool]<300) | (pool<first_long)
    brief = lengths[dev]<300
    return pool[short], pool[~short], dev[brief], dev[~brief]


class CachedSpeech:
    def __init__(self,args,device):
        labels = []
        shards = []
        for base in (args.train,args.extension,args.long):
            root = args.cache/base.name
            spec = json.loads((root/"config.json").read_text())
            if (spec["encoder"] != "/".join(args.vectors.parts[-2:]) or
                    spec["calibration"] != args.calibration.name or not spec["activation8"]):
                raise ValueError("Use cached frames from the same quantized acoustic model")
            with gzip.open(base/"references.jsonl.gz","rt")as stream:
                rows = [json.loads(line)for line in stream]
            if len(rows)!=spec["count"]:
                raise ValueError("Training recordings changed after encoding")
            if base==args.train:
                boundary=len(rows)//10
            if base==args.long:
                first_long=len(labels)
            for path in sorted(root.glob("frames_*.npz")):
                with np.load(path,allow_pickle=False) as z:
                    shards.append((path,len(labels)+z["ids"],z["frames"],z["tokens"],z["quality"]))
            labels.extend(rows)
        size=len(labels)
        ids=np.concatenate([row[1]for row in shards])
        if not np.array_equal(np.sort(ids),np.arange(size)):
            raise ValueError("The acoustic cache is incomplete")
        lengths=np.concatenate([row[2]for row in shards])
        self.lengths=np.empty(size,np.int64)
        self.lengths[ids]=lengths
        self.starts=np.empty(size,np.int64)
        self.starts[ids]=np.cumsum(lengths)-lengths
        self.quality=np.empty((size,2),np.float32)
        self.quality[ids]=np.concatenate([row[4]for row in shards])
        if getattr(args,"english_only",False):
            self.short,self.long,self.held,self.dev=split_books(labels,boundary,first_long,self.lengths,args.seed)
        else:
            self.short,self.long,self.held,self.dev=split_sources(labels,boundary,first_long,self.quality)
        for name,group in (("Replay",self.short),("Long",self.long),("Held",self.held),("Unseen",self.dev)):
            if not len(group):
                raise ValueError("Expected both training and validation recordings")
            print(name,len(group),dict(Counter(labels[i][2]for i in group)),
                  "hours",round(self.lengths[group].sum()/90000,2),
                  "base CE, error",self.quality[group].mean(0).round(4).tolist(),flush=True)
        self.device=device
        self.labels=[None]*size
        self.frames=torch.empty((int(lengths.sum()),1280),device=device,dtype=torch.float16)
        pos=0
        for path,batch,_,tokens,_ in shards:
            with np.load(path,allow_pickle=False)as z:
                features=torch.from_numpy(z["features"])
                self.frames[pos:pos+len(features)].copy_(features)
                pos+=len(features)
                targets=torch.from_numpy(z["labels"]).long().split(tokens.tolist())
                for i,target in zip(batch,targets,strict=True):
                    self.labels[i]=target
        print("Frozen speech frames",len(self.frames),round(self.frames.nbytes/2**30,2),"GiB",flush=True)

    def loss(self,guide,ids):
        lengths=self.lengths[ids]
        columns=torch.arange(int(lengths.max()),device=self.device)
        active=columns[None,:] < torch.as_tensor(lengths,device=self.device)[:,None]
        starts=torch.as_tensor(self.starts[ids],device=self.device)
        loc=starts[:,None]+columns[None,:]*active
        # The cache is portable FP16. CUDA backends may load the decoder in BF16.
        memory=self.frames[loc].to(guide.decoder.tgt_word_emb.weight.dtype)
        x,y=beam_inputs([self.labels[i]for i in ids])
        target=y.to(self.device)
        logits=guide.predict(memory,active[:,None,:],x.to(self.device))
        valid=target!=-100
        costs=F.cross_entropy(logits.flatten(0,1).float(),target.flatten(),reduction="none").view_as(target)
        errors=((logits.argmax(-1)!=target)&valid).sum()
        return costs.sum(),errors,valid.sum()


@torch.no_grad()
def evaluate(data,guide,batch,step):
    for name,ids in (("short",data.held),("long",data.dev)):
        order=ids[np.argsort(data.lengths[ids])]
        total=torch.zeros(3,device=data.device)
        for i in range(0,len(order),batch):
            total+=torch.stack(data.loss(guide,order[i:i+batch]))
        loss,errors,n=total.tolist()
        print("Held",step,name,len(ids),"labels",int(n),"ce",round(loss/n,5),
              "token error",round(errors/n,5),flush=True)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    guide=AedGuide(args.source,torch.device("cuda"))
    quantize_aed(guide.model,calibration=args.calibration)
    base=restore_aed_vectors(guide.model,args.vectors,args.calibration)
    enable_aed_activation8(guide.model)
    data=CachedSpeech(args,guide.device)
    spec=dict(architecture="FireRedASR2-AED",bits=4,activation8=True,
              encoder="/".join(args.vectors.parts[-2:]),step_base=base["step"],calibration=args.calibration.name,
              train=args.train.name,extension=args.extension.name,long=args.long.name,
              rank=args.rank,last_layers=args.last_layers,projections=list(SpeechAdapter.projections),
              seed=args.seed,steps=args.steps,warmup=args.warmup,batch=args.batch,lr=args.lr)
    if args.english_only:
        spec["english_only"]=True
    update=SpeechAdapter(guide.decoder,args.last_layers,args.rank)
    opt=torch.optim.AdamW(update.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.01,fused=True)
    print("Plan",spec,"parameters",sum(t.numel()for t in update.parameters()),
          "available",torch.cuda.mem_get_info(),flush=True)
    brief=batches(data.short,data.lengths,args.batch,args.seed)
    long=batches(data.long,data.lengths,args.batch,args.seed+1)
    def get(step):
        return next(brief if step%3==0 else long)
    first=0
    if args.resume:
        state=torch.load(args.resume,map_location="cpu",weights_only=True)
        if state["spec"]!=spec:
            raise ValueError("Resume with the original decoder, schedule and data")
        update.load_state_dict(state["adapter"])
        opt.load_state_dict(state["optimizer"])
        first=state["step"]
        for step in range(1,first+1):
            get(step)
        print("Resumed",first,flush=True)
    if not args.preflight:
        args.out.mkdir(parents=True,exist_ok=True)
    evaluate(data,guide,args.batch,first)
    start=monotonic()
    totals=torch.zeros(3,device=guide.device)
    last=min(args.steps,first+3)if args.preflight else args.steps
    for step in range(first+1,last+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup)
        loss,errors,n=data.loss(guide,get(step))
        (loss/n).backward()
        grad=torch.nn.utils.clip_grad_norm_(update.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        totals+=torch.stack((loss.detach(),errors,n))
        if step==first+1 or step%50==0 or step==last:
            loss,errors,n=totals.tolist()
            print("Updated",step,round(loss/n,5),round(errors/n,5),"grad",round(float(grad),4),
                  "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),
                  "seconds",round(monotonic()-start,1),flush=True)
            totals.zero_()
        if step%args.save_every==0 or step==last:
            if not args.preflight:
                target=args.out/f"step_{step:06d}.pt"
                tmp=target.with_suffix(".partial")
                torch.save(dict(step=step,spec=spec,adapter=update.state_dict(),optimizer=opt.state_dict()),tmp)
                tmp.replace(target)
                print("Saved",target,target.stat().st_size,flush=True)
            evaluate(data,guide,args.batch,step)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("train","extension","long","source","calibration","vectors","out","cache"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--last-layers",type=int,default=8)
    p.add_argument("--steps",type=int,default=4800)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--warmup",type=int,default=200)
    p.add_argument("--lr",type=float,default=.00025)
    p.add_argument("--seed",type=int,default=31885)
    p.add_argument("--save-every",type=int,default=1200)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--english-only",action="store_true",help="Fit English only and hold out entire audiobook readers")
    p.add_argument("--resume",type=Path)
    train(p.parse_args())

