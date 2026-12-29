#!/usr/bin/env python3
"""Locate Chinese and English spans in the frozen dictation encoder.

Usage: python scripts/train_script_evidence.py fit --cache frames --roots corpus \
    --out switch.pt --preflight
    python scripts/train_script_evidence.py score --source asr --panels speech --out switch.pt
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_aed_windows import CONDITIONS, recordings, slices, waveform
from train_dictation_route import acoustic, partition, project, references
from train_long_aed import batches
from songyan_omni.train_utils import cosine_warmup_lr_scale


def scripts(text):
    # Mark every character and word, preserving repetitions for CTC. Tags and
    # spoken numerals don't tell us which writing system to expect.
    tokens = re.findall(r"[㐀-鿿]|[a-zA-Z]+(?:['’][a-zA-Z]+)*",re.sub(r"<[^<>]+>"," ",text))
    return [1 if t[0]>="㐀" else 2 for t in tokens]


def frame_count(labels):
    return len(labels)+sum(a==b for a,b in zip(labels,labels[1:]))


class ScriptProbe(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.down=nn.Linear(1024,width)
        self.up=nn.Linear(width,3)

    def forward(self,x):
        return self.up(F.dropout(F.silu(self.down(x)),.1,self.training))


def contrary(logits,n):
    # Four peaks are enough to catch a short foreign name. Averaging over
    # all frames would hide it in a longer monolingual recording.
    valid = torch.arange(logits.size(1),device=logits.device)[None,:] < n[:,None]
    probs = logits.float().softmax(-1)[:,:,[2,1]]*valid[:,:,None]
    return probs.topk(min(4,probs.size(1)),dim=1).values.sum(1)


def cutoffs(scores,classes):
    # Derive rejection limits exclusively from single-script calibration speech.
    return torch.stack([scores[classes==j+1,j].quantile(.99,interpolation="higher") for j in range(2)])


class Frames:
    def __init__(self,args):
        rows, sizes, source, pooled = [],[],[],[]
        for root in args.roots:
            base=args.cache/root.name
            captions=references(root)
            n=np.load(str(base)+".lengths.npy")
            data=np.load(str(base)+".frames.npy",mmap_mode="r")
            if len(n)!=len(captions) or data.shape!=(n.sum(),1024):
                raise ValueError(f"Mismatched temporal cache for {root.name}")
            source.append(data)
            rows.extend(captions)
            sizes.append(n)
            pooled.append(np.load(str(base)+".npy"))
        self.n=np.concatenate(sizes)
        self.begin=self.n.cumsum()-self.n
        tokens=[scripts(row[3]) for row in rows]
        self.lengths=np.array(list(map(len,tokens)))
        self.classes=np.asarray([1 if set(s)=={1} else 2 if set(s)=={2} else 0 for s in tokens])
        enough=(np.array(list(map(frame_count,tokens)))<=self.n)&(self.lengths>0)
        train,cal,test=partition(rows,args.seed)
        self.train=train[enough[train]]
        self.cal=cal[self.lengths[cal]>0]
        self.test=test[self.lengths[test]>0]
        print("Unaligned",len(train)-len(self.train),flush=True)
        for title,ids in (("train",self.train),("cal",self.cal),("reserved",self.test)):
            print(title,len(ids),dict(Counter(rows[i][2]for i in ids)),
                  "mixed Han Latin",np.bincount(self.classes[ids],minlength=3).tolist(),flush=True)
        stats=np.concatenate(pooled)[self.train,:2048].astype("float64")
        mean,dev=np.split(stats,2,axis=1)
        mu=mean.mean(0)
        var=(dev**2+mean**2).mean(0)-mu**2
        self.center=torch.as_tensor(mu.astype("float32"),device="cuda")
        self.sigma=torch.as_tensor(np.sqrt(var.clip(min=1e-8)).astype("float32"),device="cuda")
        targets=np.zeros((len(rows),self.lengths.max()),np.int64)
        for i,y in enumerate(tokens):
            targets[i,:len(y)]=y
        self.targets=torch.as_tensor(targets,device="cuda")
        self.data=torch.empty((int(self.n.sum()),1024),device="cuda",dtype=torch.float16)
        offset=0
        for bank in source:
            for start in range(0,len(bank),32768):
                x=torch.from_numpy(bank[start:start+32768].copy()).cuda()
                x=((x.float()-self.center)/self.sigma).half()
                if not torch.isfinite(x).all():
                    raise ValueError("Invalid normalized acoustic frames")
                self.data[offset:offset+len(x)]=x
                offset+=len(x)


    def get(self,ids):
        n=torch.as_tensor(self.n[ids],device="cuda")
        first=torch.as_tensor(self.begin[ids],device="cuda")
        col=torch.arange(int(max(self.n[ids])),device="cuda")
        loc=first[:,None]+torch.minimum(col[None,:],n[:,None]-1)
        return self.data[loc].float(),n


@torch.no_grad()
def inspect_model(model,frames,batch,step):
    model.eval()
    def predict(ids):
        parts=[]
        for group in np.array_split(ids,(len(ids)+batch-1)//batch):
            x,n=frames.get(group)
            parts.append(contrary(model(x),n))
        return torch.cat(parts),torch.as_tensor(frames.classes[ids],device="cuda")
    z,labels=predict(frames.cal)
    threshold=cutoffs(z,labels)
    print("Calibration",step,"held back above",threshold.tolist(),flush=True)
    for name,(values,y) in (("cal", (z,labels)),("reserved",predict(frames.test))):
        approved=values<=threshold
        counts=[(approved[y==j].sum(0).tolist(),int((y==j).sum())) for j in (0,1,2)]
        print("Eligible",step,name,"mixed Han Latin",counts,flush=True)
    model.train()
    return threshold


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    frames=Frames(args)
    model=ScriptProbe(args.width).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.04,fused=True)
    spec=dict(roots=[p.name for p in args.roots],width=args.width,steps=args.steps,batch=args.batch,
              seed=args.seed,lr=args.lr,encoder="Qwen3-ASR-0.6B",quant="W8A8",depth=18,kind="script_ctc")
    stream=batches(frames.train,frames.n,args.batch,args.seed)
    start=monotonic()
    total=0.
    count=0
    last=8 if args.preflight else args.steps
    for step in range(1,last+1):
        ids=next(stream)
        x,n=frames.get(ids)
        size=torch.as_tensor(frames.lengths[ids],device="cuda")
        labels=frames.targets[torch.as_tensor(ids,device="cuda"),:int(max(frames.lengths[ids]))]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=args.lr*cosine_warmup_lr_scale(step,args.steps,100,.06)
        logp=model(x).log_softmax(-1).transpose(0,1)
        loss=F.ctc_loss(logp,labels,n,size,blank=0,reduction="sum")/size.sum()
        loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        total+=float(loss.detach())
        count+=1
        if step==1 or step%100==0 or step==last:
            print("Temporal",step,"loss",round(total/count,4),"norm",round(float(norm),3),
                  "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),
                  "seconds",round(monotonic()-start,2),flush=True)
            total=0.
            count=0
        if step%500==0 or step==last:
            threshold=inspect_model(model,frames,args.batch,step)
    if not args.preflight:
        tmp=args.out.with_suffix(".partial")
        torch.save(dict(spec=spec,step=last,params=model.state_dict(),optimizer=opt.state_dict(),
                        center=frames.center,sigma=frames.sigma,threshold=threshold),tmp)
        tmp.replace(args.out)
        print("Saved",args.out,args.out.stat().st_size,flush=True)


@torch.inference_mode()
def score(args):
    state=torch.load(args.out,map_location="cuda",weights_only=True)
    model=ScriptProbe(state["spec"]["width"]).cuda()
    model.load_state_dict(state["params"])
    model.eval()
    encoder=acoustic(args.source)
    for suite in args.suites:
        rows=[]
        for i,path in recordings(args.panels,suite,args.condition):
            rows.extend((i,j,w) for j,w in enumerate(slices(waveform(path),35)))
        rows.sort(key=lambda r:len(r[2]))
        risk=[]
        for j in range(0,len(rows),args.batch):
            x,n=project(encoder,[r[2] for r in rows[j:j+args.batch]])
            logits=model((x.float()-state["center"])/state["sigma"])
            risk.append(contrary(logits,n))
        values=torch.cat(risk)
        ids,piece,pcm=zip(*rows)
        root=args.panels/args.condition if args.condition else args.panels
        np.savez_compressed(root/f"{args.out.stem}_{suite}.npz",ids=ids,piece=piece,
                            frames=list(map(len,pcm)),risk=values.cpu().numpy(),
                            threshold=state["threshold"].cpu().numpy())
        print("Screened",suite,len(values),(values>state["threshold"]).sum(0).tolist(),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(required=True)
    train=sub.add_parser("fit")
    train.set_defaults(run=fit)
    train.add_argument("--cache",required=True,type=Path)
    train.add_argument("--roots",required=True,nargs="+",type=Path)
    train.add_argument("--width",type=int,default=96)
    train.add_argument("--steps",type=int,default=3000)
    train.add_argument("--seed",type=int,default=31885)
    train.add_argument("--lr",type=float,default=.002)
    train.add_argument("--preflight",action="store_true")
    dev=sub.add_parser("score")
    dev.set_defaults(run=score)
    dev.add_argument("--source",type=Path,required=True)
    dev.add_argument("--panels",type=Path,required=True)
    dev.add_argument("--suites",nargs="+",default=["natural","naturalEnglish","dialogue"])
    dev.add_argument("--condition",choices=CONDITIONS)
    for p,b in ((train,96),(dev,24)):
        p.add_argument("--out",type=Path,required=True)
        p.add_argument("--batch",type=int,default=b)
    args=cli.parse_args()
    args.run(args)
