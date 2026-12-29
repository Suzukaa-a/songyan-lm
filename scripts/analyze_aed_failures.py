#!/usr/bin/env python3
"""Separate token recognition under an oracle prefix from free decoding on the same examples.

Usage: python scripts/analyze_aed_failures.py --golden public_eval --run aedSharedM --step 1000 --output verdict/largeReader1k
"""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path

import torch

from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.aed_transfer import AedGuide, aed_labels, END
from songyan_omni.golden import load_clips, CLEAN_SPLITS
from train_aed_transfer import assemble


def error_counts(a,b):
    # An equally small edit path with fewer insertions and deletions is easier to interpret.
    prev = [(i,0,i,0) for i in range(len(b)+1)]
    for i,x in enumerate(a,1):
        row = [(i,i,0,0)]
        for j,y in enumerate(b,1):
            if x == y:
                row.append(prev[j-1])
                continue
            choices = []
            for src,d,n,r in ((prev[j-1],0,0,1),(prev[j],1,0,0),(row[-1],0,1,0)):
                choices.append((src[0]+1,src[1]+d,src[2]+n,src[3]+r))
            row.append(min(choices,key=lambda c:(c[0],c[1]+c[2])))
        prev = row
    return prev[-1]


@torch.inference_mode()
def measure(args):
    cfg = json.loads((args.run/"config.json").read_text())
    full = AedGuide(Path(cfg["teacher"]),torch.device("cuda"))
    snapshot = torch.load(args.run/f"step_{args.step:06d}.pt",weights_only=True,mmap=True,map_location="cpu")
    opts = argparse.Namespace(pool=Path(cfg["pool"]),out=args.run)
    if "decoder" in snapshot["spec"]:
        from train_projected_speech import create
        from eval_aed_transfer import ProjectedSpeech
        keyboard,small,_,_ = create(opts,full,snapshot)
        net = ProjectedSpeech(keyboard,small)
    else:
        net,_ = assemble(opts,full,restored=snapshot)
    net.eval()
    rows = [c for c in load_clips(args.golden) if c.split in CLEAN_SPLITS]
    predictions = {(r["split"], r["id"]):r["hyp"] for r in
                   map(json.loads,(args.output/"predictions.jsonl").read_text().splitlines())}
    rates = defaultdict(Counter)
    for k in range(0,len(rows),args.batch):
        group = rows[k:k+args.batch]
        features,_,mask = full.encode([c.load() for c in group])
        x,y = aed_labels(full.tokenizer,[c.text for c in group],features.device)
        ref = full.predict(features,mask,x).argmax(-1)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            t = net.speech.table(net.keyboard.embed.weight)
            if isinstance(t,tuple):
                memory = net.speech.memory(features)
                z,_,_,_ = net.speech(net.keyboard,net.speech.index[x],t,memory,mask[:,None].bool())
            else:
                memory = net.speech.memory(features,mask)
                z,_ = net.step(net.speech.index[x],t,memory)
            best = net.speech.teacher_ids[z.argmax(-1)+2]
        for c,g,t,s in zip(group,y.tolist(),ref.tolist(),best.tolist(),strict=True):
            a = tokenize_for_mer(c.text,lang=c.lang)
            b = tokenize_for_mer(predictions[c.split,c.uid],lang=c.lang)
            edits,d,i,r = error_counts(a,b)
            m = rates[c.split]
            m.update(dict(edits=edits,units=len(a),delete=d,insert=i,replace=r,clips=1,
                          short=int(len(b)<len(a)*.7),long=int(len(b)>len(a)*1.3)))
            for j,w in enumerate(g):
                if w < END:
                    continue
                if w == END:
                    m["eos"] += s[j]!=w
                    continue
                m["symbols"] += 1
                m["teacher"] += t[j]!=w
                m["student"] += s[j]!=w
                m["premature"] += s[j]==END
                m["shared"] += s[j]!=w and t[j]!=w
                if j==0:
                    m["start"] += s[j]!=w
                if j>=48:
                    m["late"] += s[j]!=w
                    m["long_count"] += 1
    for k in CLEAN_SPLITS:
        m = rates[k]
        def rate(key,total):
            return round(m[key]*100/max(1,m[total]),2)
        print(k, "S/D/I",*[rate(x,"units") for x in ("replace","delete","insert")],
              "short/long",m["short"],m["long"],"oracle-tchr/stud",rate("teacher","symbols"),
              rate("student","symbols"),"late", rate("late","long_count"),
              "end-missed",m["eos"],"early",m["premature"],flush=True)
    (args.output/"failure_counts.json").write_text(json.dumps(rates,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("golden","run","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--batch",type=int,default=24)
    measure(p.parse_args())
