#!/usr/bin/env python3
"""Train a leave-one-out spelling head using the frozen keyboard embeddings.

Usage: PYTHONPATH=src python scripts/train_phonetic_context.py --keyboard FILE --data DIR \
    --out DIR --device mps --steps 32 --preflight
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from prepare_phonetic_context import BUCKETS
from songyan_omni.phone_context import PhoneContext, read_keyboard


class Samples:
    def __init__(self, root, seed, negatives):
        self.rng = np.random.default_rng(seed)
        self.negatives = negatives
        self.group = np.load(root/"group.npy")
        length = json.loads((root/"info.json").read_text())["length"]
        self.rows = {
            k: np.memmap(root/f"{k}.u16", mode="r", dtype="<u2").reshape(-1,length)
            for k in (*BUCKETS, "validation")}
        freq = np.zeros(len(self.group), dtype=np.float64)
        for name in BUCKETS:
            freq += np.bincount(self.rows[name].ravel(), minlength=len(freq))
        self.prior = np.log(freq.clip(min=1)).astype(np.float32)
        # Drawing candidates in proportion to count^0.7 lets the learned score
        # focus on context without adding the full unigram prior a second time.
        self.tables = np.zeros((int(self.group.max())+1, 1024), dtype=np.uint16)
        for g in np.unique(self.group):
            if not g:
                continue
            ids = np.flatnonzero(self.group==g)
            weights = freq[ids].clip(min=1)**.7
            if g<=2:
                ids, weights = ids[weights>1], weights[weights>1]
            cdf = weights.cumsum()/weights.sum()
            self.tables[g] = ids[np.searchsorted(cdf, (np.arange(1024)+.5)/1024)]
        self.seen = Counter()

    def sample(self, n):
        sizes = self.rng.multinomial(n, [.44,.25,.025,.095,.19])
        batch = []
        for name, count in zip(BUCKETS, sizes):
            data = self.rows[name]
            self.seen[name] += int(count)
            batch.append(data[self.rng.integers(0,len(data),size=count)])
        return np.concatenate(batch)

    def inputs(self, array, rng, device, *, corrupt):
        phone = self.group[array]
        j = rng.integers(0,self.tables.shape[1],size=(*array.shape,self.negatives),dtype=np.int32)
        others = self.tables[phone[...,None],j]
        candidates = np.concatenate([array[...,None],others],axis=2)
        tokens = array
        if corrupt:
            # The center is never passed as a neighbour of itself.
            change = (phone>2) & (rng.random(array.shape)<.08)
            tokens = np.where(change,others[:,:,0],array)
        return [torch.from_numpy(x.astype(np.int32)).to(device) for x in (tokens,phone,candidates)]


@torch.no_grad()
def evaluate(model, data, batch, device):
    model.eval()
    rng = np.random.default_rng(9621)
    total = np.zeros((2,4),dtype=float)
    v = data.rows["validation"]
    for i in range(0, len(v), batch):
        inputs = data.inputs(v[i:i+batch],rng,device,corrupt=False)
        scores = model(*inputs).float().cpu().numpy()
        ids = inputs[2].cpu().numpy()
        group = inputs[1].cpu().numpy()
        # Repeated draws of the same positive do not measure a spelling decision.
        diff = ids[:,:,0,None] != ids[:,:,1:]
        a = data.prior[ids]
        for k,mask in enumerate((group>2,(group==1)|(group==2))):
            valid = mask & diff.any(-1)
            def hit(x):
                return int((valid & (((x[:,:,0,None]>x[:,:,1:])|~diff).all(-1))).sum())
            total[k] += [valid.sum(),hit(a),hit(scores),hit(scores+.7*a)]
    model.train()
    return {k:[int(row[0]),*np.round(100*row[1:]/max(1,row[0]),2).tolist()]
            for k,row in zip(("han","en"),total)}


def run(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    word, spec, step = read_keyboard(args.keyboard)
    print("Frozen keyboard", step, word.shape, {k:spec.get(k) for k in
          ("n_layers","d_model","n_kv_heads","top_k","language_layers","vocab_size")}, flush=True)
    model = PhoneContext(word,args.width,args.depth).to(device)
    print("Acoustic encoder frozen, full window, LoRA off, no speech FFN",
          "trainable",sum(p.numel() for p in model.parameters()),model.spec,flush=True)
    samples = Samples(args.data,args.seed,args.negatives)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.01)
    args.out.mkdir(parents=True,exist_ok=True)
    print("Validation n, prior, context, both",evaluate(model,samples,args.batch,device),flush=True)
    start = monotonic()
    loss_sum = torch.zeros((),device=device)
    seen = 0
    for it in range(1,args.steps+1):
        raw = samples.sample(args.batch)
        tokens,phones,ids = samples.inputs(raw,samples.rng,device,corrupt=True)
        rate = min(1.,it/100.) * (.1+.9*math.cos(math.pi/2*it/args.steps)**2)
        opt.param_groups[0]["lr"] = args.lr*rate
        opt.zero_grad(set_to_none=True)
        values = model(tokens,phones,ids)
        active = phones.ne(0)
        loss = (-F.log_softmax(values,-1)[:,:,0] * active).sum()/active.sum()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        loss_sum += loss.detach()
        seen += 1
        if it==args.steps or it%100==0 or it in (1,8,32):
            memory = (torch.mps.driver_allocated_memory() if device.type=="mps" else
                      torch.cuda.max_memory_allocated() if device.type=="cuda" else 0)
            avg = float(loss_sum.item()/seen)
            if not math.isfinite(avg):
                raise ValueError("Non-finite spelling loss")
            print("step",it,"loss",round(avg,4),"grad",round(grad.item(),3),"seconds",round(monotonic()-start,2),
                  "memory MiB",round(memory/2**20),dict(samples.seen),flush=True)
            seen = 0
            loss_sum.zero_()
        if it==args.steps or it%args.save_every==0:
            val = evaluate(model,samples,args.batch,device)
            print("Validation",it,val,flush=True)
            if not args.preflight:
                torch.save(dict(step=it,spec=model.spec,keyboard_step=step,model=model.state_dict(),validation=val),
                           args.out/f"context_{it:06d}.pt")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("keyboard","data","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--seed",type=int,default=719123)
    p.add_argument("--negatives",type=int,default=9)
    p.add_argument("--save-every",type=int,default=800)
    p.add_argument("--preflight",action="store_true")
    run(p.parse_args())
