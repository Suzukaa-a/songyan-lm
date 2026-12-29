#!/usr/bin/env python3
"""Compare mapped corrections to direct training counts for fixed transcripts.

Usage: python scripts/check_phrase_index.py --lib native/libsongyan_mobile.so --keyboard M/keyboard.sym \
 --index phrases.sypi --names names --articles wideTraining --rules phraseRules.json \
 --golden public_eval --decodes verdict/M
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import struct
from time import perf_counter_ns

from calibrate_phrase_spellings import collect,eligible,options,project
from calibrate_reading_fusion import select
from eval_mobile_runtime import Session,ms
from songyan_omni.golden import load_clips,score


def run(args):
    table=str.maketrans(json.loads((args.names/"phones.json").read_text()))
    rule=json.loads(args.rules.read_text())["text"]
    clips=load_clips(args.golden)
    with args.index.open("rb") as f:
        minimum=struct.unpack("<4sII",f.read(12))[-1]
    banks={}
    texts=set()
    for folder in args.decodes:
        with (folder/"predictions.jsonl").open() as source:
            rows={(r["split"],r["id"]):r["hyp"] for r in map(json.loads,source)}
        banks[folder]=[rows[c.split,c.uid] for c in clips]
        texts.update(h for c,h in zip(clips,banks[folder]) if eligible(h,c.seconds))
    phrases,names=project(args.articles,args.names,texts,table)
    kept={k:{w:c for w,c in terms.items() if c>=minimum} for k,terms in phrases.items()} if minimum else {}
    expected={h:select(h,options(h,[],collect(h,table,kept,names),False),rule) for h in texts}
    session=Session(args.lib,args.keyboard)
    try:
        session.attach_phrase_index(args.index)
        for folder,raw in banks.items():
            changed,drift=Counter(),Counter()
            timing=[]
            final=[]
            for c,h in zip(clips,raw,strict=True):
                samples=round(c.seconds*16000)
                start=perf_counter_ns()
                result=session.review_transcript(h,samples)
                if eligible(h,c.seconds):
                    timing.append(perf_counter_ns()-start)
                wanted=expected[h] if eligible(h,c.seconds) else h
                if result!=h:
                    changed[c.split]+=1
                if result!=wanted:
                    drift[c.split]+=1
                final.append(result)
            print("Phrase parity",folder.name,len(raw),"different",dict(drift),"changed",dict(changed),
                  "ms",ms(timing),flush=True)
            report=score(clips,final)
            print("Phrase parity scores",folder.name,round(report["clean7_mer_pct"],5),
                  {s:round(v["mer_pct"],4) for s,v in report["splits"].items() if s in changed},flush=True)
            if drift:
                raise RuntimeError("Mapped predictions differ from the direct character-count policy")
    finally:
        session.close()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("lib","keyboard","index","names","articles","rules","golden"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--decodes",type=Path,nargs="+",required=True)
    run(p.parse_args())

