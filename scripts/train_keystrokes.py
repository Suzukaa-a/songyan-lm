#!/usr/bin/env python3
"""Train the independent keystroke encoder on isolated Pinyin/Han pairs.

Usage: python scripts/train_keystrokes.py --data keySequences/training.npz \
    --out keySequences/encoder --preflight
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from songyan_omni.key_layouts import QWERTY_NEIGHBORS, syllable_to_flypy
from songyan_omni.keystrokes import DILATIONS, LAYOUTS, TO_NINE, KeyEncoder, encode_keys
from songyan_omni.train_utils import cosine_warmup_lr_scale


def variants(sound, alphabet):
    out = []
    for a,b in (("zh","z"),("ch","c"),("sh","s"),("l","n"),("f","h")):
        for left,right in ((a,b),(b,a)):
            if sound.startswith(left):
                out.append(right+sound[len(left):])
    for a,b in (("ang","an"),("eng","en"),("ing","in")):
        for left,right in ((a,b),(b,a)):
            if sound.endswith(left):
                out.append(sound[:-len(left)]+right)
    return sorted(set(out).intersection(alphabet)-{sound})


def encoded(layout,syllable):
    if layout=="flypy":
        syllable=syllable_to_flypy(syllable)
    elif layout=="nine":
        syllable=syllable.translate(TO_NINE)
    return encode_keys(layout,syllable)


class Channel:
    def __init__(self,sounds,device):
        self.device=device
        self.fractions=torch.tensor([.41,.53,.63,.73,.82,.91],device=device)
        lut=torch.zeros((3,len(sounds)+1,4,6),dtype=torch.long)
        vocab=set(sounds)
        for i,s in enumerate(sounds,1):
            options=variants(s,vocab) or [s]
            for j,k in enumerate(LAYOUTS):
                for r in range(4):
                    code=encoded(k,options[(r-1)%len(options)] if r else s)
                    lut[j,i,r,:len(code)]=torch.tensor(code)
        self.lut=lut.to(device)
        self.fuzzy=(lut[:,:,:,0].ne(0) & (lut!=lut[:,:,0:1]).any(-1)).any(-1).to(device)
        neighbors=torch.zeros((61,12),dtype=torch.long)
        for j,layout in enumerate(LAYOUTS):
            for key in "23456789" if j==2 else "abcdefghijklmnopqrstuvwxyz":
                if j==2:
                    row,col=divmod(int(key)-1,3)
                    nearby=[c for c in "23456789" if c!=key and
                            abs(row-(int(c)-1)//3)+abs(col-(int(c)-1)%3)==1]
                else:
                    nearby=[k for k,_ in QWERTY_NEIGHBORS[key]]
                ids=encode_keys(layout,nearby)
                neighbors[encode_keys(layout,key)[0]]=torch.tensor([ids[k%len(ids)] for k in range(12)])
        self.neighbors=neighbors.to(device)

    def draw(self,mode,phones,text,gen,*,tool=None):
        # The labels always come from the uncorrupted phrase. Each syllable
        # leaves one target at its final key and blanks at all earlier keys.
        b,n=phones.shape
        device=phones.device
        idx=torch.arange(b,device=device)
        random=torch.rand((7,b),generator=gen,device=device)
        ops=torch.bucketize(random[0],self.fractions)
        if tool is not None:
            ops.fill_(tool)
        noisy=self.fuzzy[mode,phones]
        selected=(torch.rand(phones.shape,generator=gen,device=device)*noisy).argmax(1)
        versions=torch.zeros_like(phones)
        versions[idx,selected]=(ops==6)*(1+(random[1]*3).long())
        codes=self.lut[mode,phones,versions]
        if mode==1:
            codes=codes[:,:,:2]
        size=codes.ne(0).sum(-1)
        ends=size.cumsum(1)-1
        length=ends[:,-1]+1
        total=codes.size(-1)*n+1
        keys=torch.zeros((b,total),device=device,dtype=torch.long)
        letters=codes.flatten(1)
        keys.scatter_add_(1,letters.ne(0).cumsum(1)-1,letters)
        at=(random[2]*length).long()
        # A deletion may shorten a syllable, never erase its only key.
        singleton=((size==1)&(ends==at[:,None])).any(-1)
        drop=((ops==3)&~singleton).long()
        insert=(ops==4).long()
        t=torch.arange(total,device=device)[None]
        shift=drop-insert
        source=(t+shift[:,None]*(t>=at[:,None])).clamp_(0,total-1)
        shuffled=keys.gather(1,source)
        ends=ends-shift[:,None]*(ends>=at[:,None])
        swap=(random[3]*(length-1)).long()
        change=(ops==2)
        shuffled[idx,swap]=torch.where(change,keys[idx,swap+1],shuffled[idx,swap])
        shuffled[idx,swap+1]=torch.where(change,keys[idx,swap],shuffled[idx,swap+1])
        edit=(ops==1)|(ops==4)|(ops==5)
        adjacent=self.neighbors[keys[idx,at],(random[4]*12).long()]
        shuffled[idx,at]=torch.where(edit,adjacent,shuffled[idx,at])
        other=(at+1+(random[5]*(length-1)).long())%length
        adjacent=self.neighbors[keys[idx,other],(random[6]*12).long()]
        shuffled[idx,other]=torch.where(ops==5,adjacent,shuffled[idx,other])
        target=torch.zeros_like(shuffled)
        target.scatter_add_(1,ends,text)
        return shuffled,target


class Phrases:
    def __init__(self,path,device):
        with np.load(path,allow_pickle=False)as f:
            self.sounds=f["sounds"].tolist()
            self.chars="".join(f["chars"].tolist())
            lengths=f["lengths"].astype(np.int64)
            tokens=f["tokens"].astype(np.int32)
        starts=lengths.cumsum()-lengths
        # Identical labels, including different readings of the same spelling,
        # must stay in one partition even when the phrase occurs more than once.
        code=lengths.copy()
        for j in range(int(lengths.max())):
            code=(code*131+tokens[starts+np.minimum(j,lengths-1),1])%1000000007
        held=code%503==0
        self.tokens=torch.from_numpy(tokens).to(device)
        loc=torch.from_numpy(np.stack([starts,lengths],1)).to(device)
        self.valid=loc[torch.from_numpy(held).to(device)]
        self.buckets=[]
        low=0
        for high in (6,10,15,max(19,int(lengths.max()))):
            ids=np.flatnonzero((lengths>low)&(lengths<=high)&~held)
            if len(ids):
                self.buckets.append((high,loc[torch.from_numpy(ids).to(device)]))
            low=high
        self.device=device
        self.width=int(lengths.max())
        self.channel=Channel(self.sounds,device)
        print("Examples",[(k,len(g))for k,g in self.buckets],"reserved",len(self.valid),
              "syllables",len(self.sounds),"characters",len(self.chars),flush=True)

    def get(self,rows,width):
        loc,n=rows.unbind(1)
        t=torch.arange(width,device=self.device)[None]
        ids=loc[:,None]+torch.minimum(t,n[:,None]-1)
        return (self.tokens[ids].long()*(t<n[:,None]).unsqueeze(-1)).unbind(-1)

    def sample_pairs(self,step,batch,seed):
        rng=torch.Generator(device=self.device).manual_seed(step+seed*1000000)
        # Fix the bucket draw by step, so a resume needs no data-loader state.
        size=sum(len(rows)for _,rows in self.buckets)
        offset=int(np.random.default_rng([step,seed]).integers(size))
        for width,rows in self.buckets:
            if offset<len(rows):
                selected=rows[torch.randint(len(rows),(batch,),generator=rng,device=self.device)]
                return self.get(selected,width),rng
            offset-=len(rows)
        raise ValueError("Empty training data")

    def sample(self,step,batch,seed):
        (phones,chars),rng=self.sample_pairs(step,batch,seed)
        mode=step%3
        return mode,self.channel.draw(mode,phones,chars,rng)

@torch.no_grad()
def validate(model,data,step,count=384):
    model.eval()
    ids=data.valid[:count]
    gen=torch.Generator(device=data.device).manual_seed(38015)
    for mode,name in enumerate(LAYOUTS):
        for corruption in (0,None):
            phones,chars=data.get(ids,data.width)
            x,y=data.channel.draw(mode,phones,chars,gen,tool=corruption)
            acc=torch.zeros(5,device=data.device,dtype=torch.long)
            for raw,target in zip(x.split(64),y.split(64),strict=True):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    scores=model.classifier(model(raw))
                answer=scores.argmax(-1)
                wrong=(answer!=target)&raw.ne(0)
                acc+=torch.stack([wrong.any(1).sum(),(wrong&target.ne(0)).sum(),target.ne(0).sum(),
                                  (wrong&target.eq(0)).sum(),(raw.ne(0)&target.eq(0)).sum()])
            miss,err,glyphs,extra,blanks=acc.tolist()
            print("Validation",step,name,"clean" if corruption==0 else "mixed",len(ids),
                  "aligned phrases",round(1-miss/len(ids),4),"character acc",round(1-err/glyphs,4),
                  "extra emissions",round(extra/blanks,5),flush=True)
    model.train()


def train(args):
    device=torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    data=Phrases(args.data,device)
    model=KeyEncoder(len(data.chars),args.width).to(device)
    spec=dict(width=args.width,distances=DILATIONS,layouts=LAYOUTS,chars=data.chars,seed=args.seed,
              steps=args.steps,batch=args.batch,lr=args.lr,classification="last_key")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.04,fused=True)
    first=1
    totals=Counter()
    if args.resume:
        state=torch.load(args.resume,map_location="cpu",weights_only=True)
        if state["spec"]!=spec:
            raise ValueError("Resume with the original schedule and key alphabet")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        first=state["step"]+1
        totals.update(state["examples"])
        print("Resumed",first-1,dict(totals),flush=True)
    print("Keystrokes",sum(w.numel()for w in model.parameters()),"width",args.width,
          "distances",DILATIONS,"batch",args.batch,"lr",args.lr,flush=True)
    if not args.preflight:
        args.out.mkdir(parents=True,exist_ok=True)
    start=monotonic()
    until=first+11 if args.preflight else args.steps
    running=torch.zeros((),device=device)
    seen=0
    for step in range(first,until+1):
        mode,(keys,y)=data.sample(step,args.batch,args.seed)
        totals[LAYOUTS[mode]]+=len(keys)
        opt.zero_grad(set_to_none=True)
        lr=args.lr*cosine_warmup_lr_scale(step,args.steps,800,.06)
        for group in opt.param_groups:
            group["lr"]=lr
        active=torch.nonzero(keys.flatten()).flatten()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            x=model(keys).flatten(0,1).index_select(0,active)
            logits=model.classifier(x)
            loss=F.cross_entropy(logits,y.flatten().index_select(0,active))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        running+=loss.detach()
        seen+=1
        if step%100==0 or step in (first,until):
            if not torch.isfinite(running) or not torch.isfinite(norm):
                raise FloatingPointError(f"Non-finite loss or gradient at step {step}")
            print("Keys",step,"loss",round(running.item()/seen,4),"norm",round(float(norm),4),
                  "lr",round(lr,7),"time",round(monotonic()-start,2),"peak GiB",
                  round(torch.cuda.max_memory_allocated()/2**30,2),"seen",dict(totals),flush=True)
            running.zero_()
            seen=0
        if step%args.save_every==0 or step in (800,until):
            validate(model,data,step,64 if args.preflight else 512)
            if args.preflight:
                continue
            path=args.out/f"step_{step:06d}.pt"
            tmp=path.with_suffix(".partial")
            torch.save(dict(spec=spec,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                            examples=dict(totals)),tmp)
            tmp.replace(path)
            print("Saved",path,path.stat().st_size,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=48000)
    p.add_argument("--save-every",type=int,default=4000)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--width",type=int,default=192)
    p.add_argument("--batch",type=int,default=384)
    p.add_argument("--seed",type=int,default=27383)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--resume",type=Path)
    train(p.parse_args())
