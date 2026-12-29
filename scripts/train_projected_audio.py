#!/usr/bin/env python3
"""Distil the acoustic tower independently. The full reference decoder stays frozen.

Usage: python scripts/train_projected_audio.py --teacher experts/FireRed2 --speech pairedWild \
  --out audio640 --steps 3000 --batch 24 --save-every 1500
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from songyan_omni.aed_transfer import AedGuide, aed_labels, END
from songyan_omni.project_frames import acoustic_states, features, project_tower
from songyan_omni.projected_audio import ProjectedEncoder
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream
from train_long_speech import heldout, supplement
from train_projected_speech import snapshot


def stream(opts,calibration=False):
    return SpeechStream(opts.speech,opts.batch,seed=opts.seed+int(calibration),workers=opts.workers,
                        hotwords=0.,silence=0. if calibration else .08,concat=.12,long_form=.13,
                        limit_seconds=34.,speech_shares=opts.shares)


@torch.no_grad()
def calibrate(opts,guide,model):
    speech=stream(opts,True)
    try:
        batches=[features(guide,speech.batch()[0]) for _ in range(opts.calibration)]
        print("Selection",speech.counts,"sources",speech.sources,flush=True)
    finally:
        speech.close()
    project_tower(model,guide,batches)
    print("Projected",round(torch.cuda.max_memory_allocated()/2**30,2),"GiB",flush=True)


def distil(guide,model,waves,texts,beta):
    with torch.no_grad():
        feats,lengths=features(guide,waves)
        states,memory,mask=acoustic_states(guide.model.encoder,feats,lengths)
        targets=[h.float()@model.basis[i+1] for i,h in enumerate(states[1:])]
        del states
        x,y=aed_labels(guide.tokenizer,texts,guide.device)
        live=(y>=END)&(y[:,0]!=END)[:,None]
        gold=y[live]
        if gold.numel():
            ref=guide.predict(memory,mask,x)[live].float()
        frame=guide.model.ctc.ctc_lo
        valid=mask[:,0]
        teacher=frame(memory[valid]).float()
        # CTC supervision on actual peaks avoids learning the blank prior on every frame.
        active=1.-teacher.softmax(-1)[:,0]
        weight=.06+active
    with torch.autocast("cuda",dtype=torch.bfloat16):
        predicted,live_audio,align=model(feats.float(),lengths,targets)
    if not torch.equal(live_audio,mask):
        raise ValueError("The two frontends produced different frame counts")
    pred=predicted.to(memory.dtype)
    h=pred[valid].float()
    v=memory[valid].float()
    frame_error=(h-v).square().sum()/v.square().sum().clamp_min(.001)
    fstudent=frame(pred[valid]).float()
    post=F.kl_div(fstudent.log_softmax(-1),teacher.softmax(-1),reduction="none").sum(1)
    ctc=(weight*post).sum()/weight.sum()
    loss=align.mean()+.55*frame_error+.15*ctc
    metrics=dict(align=align.mean(),start=align[0],last=align[-1],feature=frame_error,ctc=ctc)
    # Entirely silent batches still train the acoustic and blank predictions.
    if gold.numel():
        guess=guide.predict(pred,mask,x)[live].float()
        kd=F.kl_div((guess/1.5).log_softmax(-1),(ref/1.5).softmax(-1),reduction="batchmean")*2.25
        ce=F.cross_entropy(guess,gold)
        loss=loss+beta*(.55*kd+.20*ce)
        metrics.update(kd=kd,ce=ce,err=(guess.argmax(1)!=gold).float().mean(),
                       ref=(ref.argmax(1)!=gold).float().mean())
    metrics["loss"]=loss
    return loss,metrics


@torch.inference_mode()
def validate(model,guide,dev,step,batch):
    model.eval()
    counts=torch.zeros(6,device=guide.device)
    for i in range(0,len(dev),batch):
        items=dev[i:i+batch]
        feats,lengths=features(guide,[r[0]for r in items])
        actual,_,mask=guide.model.encoder(feats,lengths)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            predicted,valid,_=model(feats.float(),lengths)
        x,y=aed_labels(guide.tokenizer,[r[1]for r in items],guide.device)
        live=y>=END
        reference=guide.predict(actual,mask,x).argmax(-1)
        guess=guide.predict(predicted.to(actual.dtype),valid,x).argmax(-1)
        delta=actual.float()[valid[:,0]]-predicted.float()[valid[:,0]]
        counts+=torch.stack([live.sum(),((reference!=y)&live).sum(),((guess!=y)&live).sum(),
                             ((guess!=reference)&live).sum(),delta.square().sum(),
                             actual.float()[valid[:,0]].square().sum()])
    total,teacher,student,change,err,energy=counts.tolist()
    print("Development",step,"tokens",int(total),"teacher",round(100*teacher/total,3),
          "student",round(100*student/total,3),"change",round(100*change/total,3),
          "feature",round(err/energy,4),flush=True)
    model.train()


def run(opts):
    start=0
    state=None
    if opts.resume:
        state=torch.load(opts.resume,weights_only=True,map_location="cpu",mmap=True)
        start=state["step"]
        if (state["seed"],state["batch"],state["schedule"],state["shares"])!=(opts.seed,opts.batch,opts.steps,opts.shares):
            raise ValueError("Resume with the original data and learning schedule")
    else:
        opts.out.mkdir(parents=True)
        (opts.out/"config.json").write_text(json.dumps(vars(opts),default=str,indent=2))
    teacher=AedGuide(opts.teacher,torch.device("cuda"))
    spec=dict(encoder_window_mode="full",encoder_lora_active=False,speech_text_ffn_dim=5120,
              encoder=dict(width=opts.width,ffn=opts.inner,heads=opts.heads,channels=opts.channels),
              teacher=opts.teacher.name,revision="2304afed56eacfee6256dee5937ed22ffa0b64ec")
    model=ProjectedEncoder(teacher.model.encoder,**spec["encoder"]).to(teacher.device)
    print("Tower",spec,"all",sum(p.numel()for p in model.parameters()),
          "trainable",sum(p.numel() for p in model.parameters()if p.requires_grad),flush=True)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=opts.lr,
                          betas=(.9,.98),weight_decay=.006,fused=True)
    if state:
        if state["spec"]!=spec:
            raise ValueError("Acoustic architecture changed")
        model.load_state_dict(state["model"])
        model.basis.copy_(state["adapter"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state
    else:
        calibrate(opts,teacher,model)
    dev=[s for s in heldout(opts.speech,opts.dev_per_group,join_limit=34*16000)if s[-1]!="quiet"]
    validate(model,teacher,dev,start,opts.batch)
    speech=stream(opts)
    for _ in range(start):
        speech.batch()
    stats=Counter()
    observations=Counter()
    seconds=0.
    clock=monotonic()
    for step in range(start+1,opts.steps+1):
        opt.zero_grad(set_to_none=True)
        scale=cosine_warmup_lr_scale(step,opts.steps,opts.warmup,.12)
        opt.param_groups[0]["lr"]=scale*opts.lr
        waves,texts,_,_=speech.batch()
        supplement(waves,texts,opts.seed,step)
        seconds+=sum(map(len,waves))/16000.
        loss,res=distil(teacher,model,waves,texts,min(1.,.12+.88*step/350))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        if not opts.preflight:
            opt.step()
        stats.update({k:float(v.detach()) for k,v in res.items()})
        observations.update(res.keys())
        if step in (1,10,50,opts.steps) or not step%100:
            if step in (1,50,opts.steps) or not step%500:
                n=sum(speech.counts.values())
                print("Draws",{k:round(v/n,4) for k,v in speech.counts.items()},"sources",speech.sources,flush=True)
            print(json.dumps(dict(step=step,elapsed=round(monotonic()-clock,1),hours=round(seconds/3600,2),
                                  gpu_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
                                  grad=round(float(norm),3),lr=round(scale*opts.lr,6),
                                  **{k:round(stats[k]/nobs,4)for k,nobs in observations.items()})),flush=True)
            stats.clear()
            observations.clear()
        if not opts.preflight and (not step%opts.save_every or step==opts.steps):
            snapshot(opts,step,model,spec,model.basis,opt)
        if not opts.preflight and (step==100 or not step%500 or step==opts.steps):
            validate(model,teacher,dev,step,opts.batch)
    speech.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("speech","out","teacher"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--save-every",type=int,default=1500)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--seed",type=int,default=72073)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--width",type=int,default=640)
    p.add_argument("--heads",type=int,default=10)
    p.add_argument("--inner",type=int,default=2048)
    p.add_argument("--channels",type=int,default=1024)
    p.add_argument("--calibration",type=int,default=14)
    p.add_argument("--dev-per-group",type=int,default=40)
    p.add_argument("--lr",type=float,default=.00012)
    p.add_argument("--warmup",type=int,default=110)
    args=p.parse_args()
    args.shares=dict(cmn=.26,en=.28,csw=.23,yue=.18,regional_cmn=.05)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    run(args)
