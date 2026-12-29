#!/usr/bin/env python3
"""Replay the packed ASR runtime with no prompt, hotwords or reference text at inference.

Usage: python scripts/eval_native_speech.py --native build --primary speech.syad --golden golden \
    --out scores.npz --gate speech.syag --decoder speech.sydr --encoder speech.syma
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np

from eval_native_aed import Automatic, Native
from songyan_omni.golden import load_clips, CLEAN_SPLITS
from songyan_omni.data_utils import compute_normalized_mer


def replay(models,root,out):
    clips=sorted(load_clips(root),key=lambda x:(x.split,x.uid))
    fields=("mer","relaxed","wall","budget","length","empty","routed")
    stats={name:np.full(len(clips),np.nan)for name in fields}
    tmp=out.with_suffix(".partial")
    order=np.random.default_rng(2735).permutation(len(clips))
    # Test candidate windows first. Each recording is still decoded from PCM.
    order=order[np.argsort([clips[i].seconds<15 for i in order],kind="stable")]
    start=monotonic()
    def score(item):
        engine,indices=item
        for index in indices:
            clip=clips[index]
            pcm=clip.load()
            tick=monotonic()
            if isinstance(engine,Automatic):
                text,stop,kind=engine(pcm)
            else:
                text,stop,_,kind=engine.routed(pcm)
            wall=monotonic()-tick
            if clip.split.startswith("halluc_"):
                raw=relaxed=float(bool(text.strip()))
            else:
                raw=100*compute_normalized_mer(clip.text,text,lang=clip.lang,yue_semantic_parity=False)
                relaxed=100*compute_normalized_mer(clip.text,text,lang=clip.lang) if clip.lang=="yue" else raw
            for k,v in zip(fields,(raw,relaxed,wall,stop,len(pcm)/16000,not text.strip(),kind),strict=True):
                stats[k][index]=v
    with ThreadPoolExecutor(max_workers=len(models))as pool:
        for offset in range(0,len(order),16):
            batch=order[offset:offset+16]
            list(pool.map(score,zip(models,np.array_split(batch,len(models)),strict=True)))
            with tmp.open("wb") as stream:
                np.savez(stream,**stats)
            tmp.replace(out)
            ok=np.isfinite(stats["mer"])
            routes=stats["routed"][ok].astype(int)
            print("Scored",int(ok.sum()),"routes",np.bincount(routes,minlength=3).tolist(),
                  "budget",int((stats["budget"][ok]>0).sum()),
                  "RTF",round(stats["wall"][ok].sum()/stats["length"][ok].sum(),3),
                  "elapsed",round(monotonic()-start,1),flush=True)
    splits=np.array([c.split for c in clips])
    print("Clean7",round(np.mean([stats["mer"][splits==s].mean()for s in CLEAN_SPLITS]),4))


def run(args):
    with ExitStack() as sessions:
        models=[]
        for _ in range(args.workers):
            if args.gate:
                model=Automatic(args.native,args.primary,args.gate,args.decoder,args.encoder,args.beam,args.activity)
            else:
                model=Native(args.native,args.primary,args.beam,args.window,reader_bits=args.reader_bits,activity=args.activity)
            sessions.callback(model.close)
            models.append(model)
        replay(models,args.golden,args.out)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("native","primary","golden","out","gate","decoder","encoder"):
        p.add_argument("--"+key,type=Path,required=key in ("native","primary","golden","out"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--beam",type=int,default=3,choices=range(1,5))
    p.add_argument("--window",type=int,default=35,choices=range(6,36))
    p.add_argument("--reader-bits",type=int,choices=(4,8))
    p.add_argument("--activity",type=Path)
    args=p.parse_args()
    if args.workers<1:
        p.error("Select at least one worker")
    if any((args.gate,args.decoder,args.encoder)) and not (
            args.gate and args.decoder and args.encoder and args.window==35 and not args.reader_bits):
        p.error("Automatic mode needs all three speech routing files and a 35-second window")
    run(args)
