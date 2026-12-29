#!/usr/bin/env python3
"""Compare teacher and student under the same prefix by vocabulary coverage, length and domain.

Usage: python scripts/audit_spoken_shift.py --run thinSharedM --step 3000 --golden public_eval \
  --speech pairedR4 --out distribution.json
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from songyan_omni.aed_transfer import AedGuide, aed_labels, END
from songyan_omni.golden import load_clips, CLEAN_SPLITS
from train_long_speech import heldout
from train_projected_speech import create


def count_labels(lines):
    texts=[json.loads(t)["text"]for t in lines]
    _,ids=aed_labels(tokenizer,texts,"cpu")
    return torch.bincount(ids[ids>END],minlength=8667).numpy()


def training_counts(speech,guide):
    global tokenizer
    tokenizer=guide.tokenizer
    lines=(speech/"train.jsonl").read_text().splitlines()
    with ProcessPoolExecutor(max_workers=7,mp_context=mp.get_context("fork"),initializer=torch.set_num_threads,initargs=(1,)) as pool:
        totals=sum(pool.map(count_labels,(lines[i:i+128]for i in range(0,len(lines),128))))
    return totals


@torch.inference_mode()
def run(opts):
    start=monotonic()
    config=json.loads((opts.run/"config.json").read_text())
    guide=AedGuide(Path(config["teacher"]),torch.device("cuda"))
    counts=training_counts(opts.speech,guide)
    print("Training symbols",int(counts.sum()),"zero",int((counts==0).sum()),"time",round(monotonic()-start),flush=True)
    state=torch.load(opts.run/f"step_{opts.step:06d}.pt",weights_only=True,map_location="cpu",mmap=True)
    keyboard,small,_,_=create(argparse.Namespace(pool=Path(config["pool"]),out=opts.run),guide,state)
    small.eval()
    tables=small.table(keyboard.embed.weight)
    def evaluate(waves,texts,groups):
        features,_,mask=guide.encode(waves)
        x,y=aed_labels(guide.tokenizer,texts,features.device)
        native=guide.predict(features,mask,x)
        t=native.argmax(-1)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,_,_,_=small(keyboard,small.index[x],tables,small.memory(features),mask[:,None].bool())
        student=small.teacher_ids[z.argmax(-1)+2]
        for group,w,ys,ts,ss in zip(groups,waves,y.tolist(),t.tolist(),student.tolist(),strict=True):
            name=group
            n=sum(k>END for k in ys)
            duration=len(w)/16000.
            spans[name].append((duration,n,n/duration))
            for j,(g,a,b) in enumerate(zip(ys,ts,ss,strict=True)):
                if g<=END:
                    continue
                how_many=counts[g]
                freq="rare" if how_many<10 else ("mid" if how_many<100 else "common")
                phase="start" if j<24 else ("midway" if j<72 else "late")
                for i in ("total",freq,phase):
                    buckets[name][i].update(n=1,ref=int(a!=g),stud=int(b!=g),
                                            regressed=int(a==g and b!=g),improved=int(b==g and a!=g))
    buckets=defaultdict(lambda:defaultdict(Counter))
    spans=defaultdict(list)
    dev=[s for s in heldout(opts.speech,opts.count,join_limit=34*16000)if s[-1]!="quiet"]
    for i in range(0,len(dev),opts.batch):
        batch=dev[i:i+opts.batch]
        evaluate([v[0]for v in batch],[v[1] for v in batch],["dev_"+v[-1]for v in batch])
    clips=[r for r in load_clips(opts.golden) if r.split in CLEAN_SPLITS]
    for i in range(0,len(clips),opts.batch):
        batch=clips[i:i+opts.batch]
        evaluate([r.load()for r in batch],[r.text for r in batch],[r.split for r in batch])
    summary={}
    for key,d in buckets.items():
        quantiles=np.percentile(spans[key],[10,50,90],axis=0).round(2).tolist()
        summary[key]=dict(quantiles=quantiles,bins=d)
        gap=d["total"]["stud"]-d["total"]["ref"]
        def rates(m):
            c=d[m]
            return (round(100*c["n"]/d["total"]["n"],1),round(100*c["ref"]/max(1,c["n"]),1),
                    round(100*c["stud"]/max(1,c["n"]),1),int(c["stud"]-c["ref"]))
        print(key,quantiles[1],"gap",int(gap),"all",rates("total"),"rare",rates("rare"),
              "common",rates("common"),"start",rates("start"),"late",rates("late"),flush=True)
    opts.out.write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","speech","golden","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--count",type=int,default=220)
    run(p.parse_args())
