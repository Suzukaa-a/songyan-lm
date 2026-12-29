#!/usr/bin/env python3
"""Distill independent speech preferences into the detachable keyboard's causal MoE.

Usage: python scripts/train_audio_preferences.py --observations /dev/shm/songyan/trainPreferences \
    --experiment lectureTransfer --out audioChoice --data sourceDev --dev /dev/shm/songyan/zhValidation \
    --fleurs /dev/shm/songyan/fleurs --golden public_eval --until 24
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from audit_expert_value import corpus
from eval_audio_preferences import create_scorer, prepare, predict, summarize
from songyan_omni.audio_preferences import loss_and_counts
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot
from train_switch_density import setup


def natural_batches(lengths, batch_limit, token_limit, seed):
    """Shuffle complete groups of comparable lengths, with one use per recording."""
    rng = np.random.default_rng(seed)
    # Ties often originate in a single speaker's recording session.
    order = rng.permutation(len(lengths))
    order = order[np.argsort(-lengths[order], kind="stable")]
    batches = []
    start = 0
    while start<len(order):
        count = max(1,min(batch_limit,token_limit//int(lengths[order[start]])))
        batches.append(order[start:start+count])
        start += count
    rng.shuffle(batches)
    return batches


class PackedSpeech:
    """Store peaks by row, without expanding long recordings to a rectangular dataset."""

    def __init__(self,args):
        source = args.observations
        info = json.loads((source/"config.json").read_text())
        if info["experiment"] != str(args.experiment):
            raise ValueError("Select speech features made with the same acoustic model")
        files = [source/f"audio_{j:06d}.npz" for j in range(0,info["batches"],info["block"])]
        if args.blocks:
            files = files[:args.blocks]
        lengths, groups = [], []
        for f in files:
            with np.load(f,allow_pickle=False) as r:
                lengths.append(r["lengths"])
                groups.append(r["groups"])
        self.n = np.concatenate(lengths)
        self.group = np.concatenate(groups)
        self.start = self.n.cumsum(0)-self.n
        self.tensors = {}
        totals = self.n.sum(0)
        offset = np.zeros(2,dtype=np.int64)
        for i, path in enumerate(files):
            with np.load(path,allow_pickle=False) as data:
                for key in ("words","positions","choices","costs","labels","features","teacher"):
                    values = torch.from_numpy(data[key])
                    j = int(key!="words")
                    if i == 0:
                        self.tensors[key] = torch.empty((int(totals[j]),*values.shape[1:]),
                                                         dtype=values.dtype,device="cuda")
                    self.tensors[key][offset[j]:offset[j]+len(values)].copy_(values)
            offset += lengths[i].sum(0)
        self.args = args
        self.bins = {}
        self.order = []
        if args.epochs:
            for epoch in range(args.epochs):
                self.order.extend(natural_batches(self.n[:,0],args.batch,args.tokens,args.seed+epoch))
            args.steps = len(self.order)
            print("Steps for complete passes",args.steps,"passes",args.epochs,flush=True)
        else:
            for name in np.unique(self.group):
                keep = np.flatnonzero(self.group==name)
                ordered = keep[self.n[keep,0].argsort(kind="stable")]
                self.bins[name] = np.array_split(ordered,max(1,min(12,len(ordered)//args.batch)))
        labels = self.tensors["labels"]
        print("Speech examples",dict(Counter(self.group.tolist())),"tokens",totals.tolist(),
              "valid",(labels>=0).sum().item(),"correctable",(labels>0).sum().item(),flush=True)

    def draw(self,step):
        if self.order:
            return self.order[step-1]
        rng = np.random.default_rng(self.args.seed+step)
        # Pure English does not enter the Han rescoring layer.
        plan = ("cmn","csw","cmn","yue","cmn","regional_cmn","cmn","csw",
                "cmn","yue","cmn","cmn","csw","cmn","cmn","cmn")
        name = plan[(step-1)%len(plan)]
        bands = self.bins[name]
        band = bands[rng.integers(len(bands))]
        b = max(1,min(len(band),self.args.batch,self.args.tokens//self.n[band[-1],0]))
        return rng.choice(band,b,replace=False)

    def read(self,step):
        group = self.draw(step)
        b = len(group)
        width = int(self.n[group,0].max())
        token_ids = self.start[group,0,None]+np.arange(width)
        valid = np.arange(width)<self.n[group,0,None]
        token_ids[~valid] = 0
        columns = self.n[group,1]
        peaks = np.arange(columns.max())[None,:]
        ok = peaks<columns[:,None]
        slot_ids = (self.start[group,1,None]+peaks)[ok]
        index = torch.as_tensor(slot_ids,device="cuda")
        x = self.tensors
        words = x["words"][torch.as_tensor(token_ids,device="cuda")].long()
        words.masked_fill_(torch.as_tensor(~valid,device="cuda"),0)
        offsets = torch.as_tensor(np.repeat(np.arange(b)*width,columns),device="cuda")
        locations = offsets + x["positions"][index].long()
        return ((words,locations,x["features"][index],x["choices"][index].long(),x["costs"][index]),
                x["teacher"][index].float(),x["labels"][index].long(),self.group[group].tolist())


def run(args):
    t0 = monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.38)
    torch.set_float32_matmul_precision("high")
    cfg = setup(args.experiment)
    if args.context_encoder and args.text_prior:
        raise ValueError("The text prior already comes from the contextual encoder")
    net,tok,net_update = create_scorer(cfg.pool,args.context_encoder,args.rank,args.bottleneck)
    store = PackedSpeech(args)
    if args.text_prior:
        with torch.no_grad():
            net_update.lexical.weight.fill_diagonal_(args.text_prior)
    opt = torch.optim.AdamW(net_update.parameters(),lr=args.lr,weight_decay=.02,betas=(.9,.98),fused=True)
    spec = dict(net_update.spec, version=1, parent=str(args.context_encoder or cfg.pool/"keyboard.pt"),
                teacher="FireRedTeam/FireRedASR2-AED", encoder_window_mode="full",
                encoder_lora_active=True, speech_text_ffn_dim=0, frozen_acoustic=True,
                language_layers=0 if args.context_encoder else net.cfg.language_layers)
    args.out.mkdir(parents=True,exist_ok=True)
    config = args.out/"config.json"
    fields = {k:v for k,v in vars(args).items()
              if k not in ("until","resume","dev","data","golden","fleurs","limit")}
    if not args.context_encoder:
        del fields["context_encoder"]
    if not (args.epochs or args.feature_dropout or args.text_prior):
        for key in ("epochs","feature_dropout","text_prior"):
            del fields[key]
    plan = json.loads(json.dumps(dict(fields,examples=len(store.n),slots=int(store.n[:,1].sum())),default=str))
    first, last = 0, args.until or args.steps
    if args.resume:
        saved = torch.load(args.resume,map_location="cpu",weights_only=True)
        if (plan!=json.loads(config.read_text()) or saved["schedule"]!=plan or saved["spec"]!=spec):
            raise ValueError("Resume with the original keyboard, teacher and schedule")
        first = saved["step"]
        net_update.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"])
        print("Restored speech update",first,len(opt.state),"Adam moments",flush=True)
    else:
        with config.open("x") as f:
            json.dump(plan,f,indent=2)
    if not first<last<=args.steps:
        raise ValueError("Select a later step of the original schedule")
    if last>=args.validate_every:
        settings,cases = corpus(args)
        test,original = prepare(settings,tok,cases)
    print("Speech scorer",spec,"trainable",sum(x.numel() for x in net_update.parameters()),
          "embedding RMS",round(float(net_update.rms),5),flush=True)
    totals, seen = [], Counter()
    for step in range(first+1,last+1):
        inputs,teacher,labels,groups = store.read(step)
        seen.update(groups)
        if args.feature_dropout:
            words,loc,x,choices,costs = inputs
            x = torch.nn.functional.dropout(x.float(),p=args.feature_dropout)
            inputs = words,loc,x,choices,costs
        net_update.train()
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup,.08)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores = net_update(net,*inputs)
        loss, stats = loss_and_counts(scores,teacher,labels,args.temperature,args.soft)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net_update.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        totals.append(torch.cat((stats,norm[None])))
        if step<=first+2 or step%100==0 or step==last:
            print("Preferences",step,torch.stack(totals).mean(0).cpu().numpy().astype(float).round(5).tolist(),
                  "examples",dict(seen),"gain",round(float(net_update.strength.detach()),4),
                  "peak",round(torch.cuda.max_memory_allocated()/2**30,3),
                  "seconds",round(monotonic()-t0,1),flush=True)
            totals.clear()
        if step%args.save_every==0 or step==last:
            snapshot(args,step,net_update,opt,spec,plan)
        if step%args.validate_every==0 or (last>=args.validate_every and step==args.steps):
            margins = [0.,.75,1.5]
            for gap,answers in zip(margins,predict(net,net_update,test,original,margins),strict=True):
                summarize((step,gap),cases,original,answers)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","observations","out","data","dev","fleurs","golden"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--context-encoder",type=Path,help="Initialize a bidirectional spelling expert for speech")
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    p.add_argument("--blocks",type=int)
    p.add_argument("--epochs",type=int,default=0,help="Use all recordings once per epoch instead of group oversampling")
    p.add_argument("--feature-dropout",type=float,default=0.)
    p.add_argument("--text-prior",type=float,default=0.,help="Start from a fraction of the frozen lexical readout")
    for key,value in (("rank",16),("bottleneck",256),("steps",16000),("tokens",3072),("batch",64),
                      ("save-every",2000),("validate-every",2000),("seed",97711),("warmup",400),("limit",320)):
        p.add_argument("--"+key,type=int,default=value)
    for key,value in (("lr",.00085),("temperature",1.8),("soft",.7)):
        p.add_argument("--"+key,type=float,default=value)
    run(p.parse_args())
