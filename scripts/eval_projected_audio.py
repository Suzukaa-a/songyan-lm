#!/usr/bin/env python3
"""Isolate acoustic compression in complete utterances, using the same frozen FireRed decoder.

Usage: python scripts/eval_projected_audio.py --teacher experts/FireRed2 --golden public_eval \
  --tower audio640/step_002000.pt --out verdict/tower2000
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.aed_transfer import AedGuide
from songyan_omni.golden import load_clips,score
from songyan_omni.project_frames import features
from songyan_omni.projected_audio import ProjectedEncoder


def load_tower(guide,file):
    state=torch.load(file,weights_only=True,map_location="cpu",mmap=True)
    model=ProjectedEncoder(guide.model.encoder,**state["spec"]["encoder"])
    model.load_state_dict(state["model"])
    return model.to(guide.device).eval()


def encode(guide,tower,waves):
    feats,lengths=features(guide,waves)
    if tower is None:
        h,_,mask=guide.model.encoder(feats,lengths)
    else:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            h,mask,_=tower(feats.float(),lengths)
        h=h.to(feats.dtype)
    return h,mask.byte()


@torch.inference_mode()
def run(opts):
    guide=AedGuide(opts.teacher,torch.device("cuda"))
    tower=load_tower(guide,opts.tower) if opts.tower else None
    if tower is not None:
        del guide.model.encoder
    enc=tower if tower is not None else guide.model.encoder
    params=sum(x.numel()for x in enc.parameters())
    print("Encoder",params,"decoder",sum(x.numel()for x in guide.decoder.parameters()),flush=True)
    samples=load_clips(opts.golden,per_split=opts.per_split)
    opts.out.mkdir(parents=True,exist_ok=True)
    timer=monotonic()
    outputs=[]
    with (opts.out/"predictions.jsonl").open("w")as f:
        for i in range(0,len(samples),opts.batch):
            group=samples[i:i+opts.batch]
            memory,mask=encode(guide,tower,[c.load()for c in group])
            paths=guide.decoder.batch_beam_search(memory,mask,opts.beam,1,0,1.25,.6,1.,None,0.)
            for c,p in zip(group,paths,strict=True):
                text=guide.tokenizer.detokenize(p[0]["yseq"].tolist())
                text=text.replace("<blank>","").replace("<sil>","").lower().strip()
                outputs.append(text)
                print(json.dumps(dict(id=c.uid,split=c.split,hyp=text),ensure_ascii=False),file=f)
            if not i%(5*opts.batch):
                f.flush()
                print("Measured",len(outputs),len(samples),round(monotonic()-timer,1),flush=True)
    metrics=score(samples,outputs)
    metrics.update(seconds=monotonic()-timer,encoder=str(opts.tower or opts.teacher),encoder_params=params,
                   decoder=opts.teacher.name,beam=opts.beam,context=False,per_split=opts.per_split)
    (opts.out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print("Raw",metrics["clean7_mer_pct"],{k:round(v.get("mer_pct",v.get("nonempty")),3)
                                          for k,v in metrics["splits"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("teacher","golden","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--tower",type=Path)
    p.add_argument("--per-split",type=int,default=0)
    p.add_argument("--batch",type=int,default=40)
    p.add_argument("--beam",type=int,default=1)
    run(p.parse_args())
