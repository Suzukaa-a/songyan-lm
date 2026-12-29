#!/usr/bin/env python3
"""Measure automatic recovery of English phrases in Mandarin conversation on development audio.

Usage: python scripts/audit_embedded_english.py --experiment lectureTransfer --model experts/cohere2nano \
    --data sourceDev --golden public_eval --dev /dev/shm/songyan/zhValidation --fleurs /dev/shm/songyan/fleurs \
    --course-dev /dev/shm/songyan/courseDev
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import re
from time import monotonic

import torch

from audit_whole_switches import pairs
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.ctc_choices import distance
from songyan_omni.routed_acoustic import acoustic_forward
from train_bilingual_transfer import AudioBatches, held_samples
from train_shared_readout import fixed_speech
from train_speech_bridge import TranscriptionGuide
from train_switch_density import setup
from validate_source_speech import conversation

ENGLISH = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*(?: +[A-Za-z]+(?:'[A-Za-z]+)*)*")


@dataclass
class Span:
    clip: int
    begin: int
    end: int
    first: int
    last: int
    words: tuple

    def crop(self, samples, lag):
        # Estimate boundaries from adjacent CTC peaks. Never use the transcript
        # or a known splice time to decide which frames to send for a second pass.
        a = max(0,self.first-960*lag)
        b = min(samples,self.last-960*lag if self.last<samples else samples)
        return a,b


def locate(index, ids, pieces, samples, min_words):
    text,centres = [],[]
    for token,run in groupby(enumerate(ids),key=lambda item:item[1]):
        if not token:
            continue
        frames = [t for t,_ in run]
        part = pieces[token]
        text.append(part)
        centres.extend([200+480*(frames[0]+frames[-1])]*len(part))
    text = "".join(text)
    spans = []
    if re.search("[一-鿿]",text):
        for m in ENGLISH.finditer(text):
            words = tuple(tokenize_for_mer(m.group()))
            if len(words)<min_words:
                continue
            a,b = m.span()
            prev = next((centres[i] for i in range(a-1,-1,-1) if not text[i].isspace()),None)
            following = next((centres[i] for i in range(b,len(text)) if not text[i].isspace()),None)
            first = (centres[a]+prev)//2 if prev is not None else 0
            last = (centres[b-1]+following)//2 if following is not None else samples
            if last-first>=.55*16000:
                spans.append(Span(index,a,b,first,last,words))
    return text,spans


def corpus(args, cfg):
    for key in ("data","golden","fleurs","dev","course_dev"):
        setattr(cfg,key,getattr(args,key))
    held = held_samples(cfg,AudioBatches(cfg))
    real = list(conversation(args.data,args.golden))
    items,_,merged = pairs(real)
    for i,j,k in merged:
        a,b = items[i][-1],items[j][-1]
        if a!=b:
            w,t,l,_ = items[k]
            held.append((w,t,l,"joined_"+a[-2:]+b[-2:]))
    return sorted(held,key=lambda r:len(r[0]))


def replace(text, spans, predictions, use):
    for span, candidate in reversed(list(zip(spans,predictions,strict=True))):
        if candidate and use(span,candidate):
            text = text[:span.begin]+" ".join(candidate)+text[span.end:]
    return tokenize_for_mer(text)


def summarize(cases,draft,locations,options,lag):
    stats = defaultdict(Counter)
    for i,((wave,target,_,key),text) in enumerate(zip(cases,draft,strict=True)):
        gold = tokenize_for_mer(target)
        original = tokenize_for_mer(text)
        start = distance(gold, original)
        spans = locations[i]
        choices = options[i]
        out = stats[key]
        out.update(clips=1,segments=len(spans),units=len(gold),old=start,samples=len(wave),
                   replay=sum(b-a for a,b in (s.crop(len(wave),lag)for s in spans)))
        for mode,predicate in (
            ("all",lambda s,w:True),
            ("long",lambda s,w:len(s.words)>=4),
            ("bounded",lambda s,w:len(s.words)>=4 and abs(len(w)-len(s.words))<=1
             and (s.words[0]==w[0] or s.words[-1]==w[-1])),
            ("inside",lambda s,w:len(s.words)>=4 and s.words[0]==w[0] and s.words[-1]==w[-1])):
            end = distance(gold,replace(text,spans,choices,predicate)) if spans else start
            out[mode] += end-start
            out[mode+"_better"] += int(end<start)
            out[mode+"_worse"] += int(end>start)
    print("Measured",lag,"frames lag. Rows: n, segments, replay %, edits before, change all, 4+, bounded, inside, number helped/hurt with bounded",flush=True)
    for key,s in sorted(stats.items()):
        if s["segments"]:
            print("Span",lag,key,s["clips"],s["segments"],round(100*s["replay"]/s["samples"],2),
                  s["old"],s["all"],s["long"],s["bounded"],s["inside"],s["bounded_better"],s["bounded_worse"],flush=True)


@torch.inference_mode()
def run(args):
    torch.cuda.set_per_process_memory_fraction(.095)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    mark = monotonic()
    cfg = setup(args.experiment)
    cases = corpus(args,cfg)
    draft,locations = [],[]
    with fixed_speech(cfg) as model:
        for i in range(0,len(cases),12):
            rows = cases[i:i+12]
            z,n,_,_ = acoustic_forward(model,[v[0] for v in rows])
            for (wave,_,_,_),ids,size in zip(rows,z.argmax(-1).tolist(),n,strict=True):
                text,spans = locate(len(draft),ids[:size],model.speech.pieces,len(wave),args.min_words)
                draft.append(text)
                locations.append(spans)
    print("Embedded speech",len(draft),"clips",sum(map(len,locations)),"spans",round(monotonic()-mark,2),flush=True)
    guide = TranscriptionGuide(args.model)
    for lag in args.lags:
        crops = []
        outputs = [[None]*len(v) for v in locations]
        for i,spans in enumerate(locations):
            wave = cases[i][0]
            for j,s in enumerate(spans):
                a,b = s.crop(len(wave),lag)
                crops.append((i,j,wave[a:b]))
        crops.sort(key=lambda x:len(x[2]))
        for i in range(0,len(crops),16):
            rows = crops[i:i+16]
            query = guide.inputs([r[2] for r in rows])
            memory = guide.net.model.encoder(query.input_features,attention_mask=query.attention_mask)
            for (ix,j,_),text in zip(rows,guide.decode(memory,query),strict=True):
                candidate = tokenize_for_mer(text,lang="en")
                outputs[ix][j] = candidate if all(w.isascii() for w in candidate) else []
        summarize(cases,draft,locations,outputs,lag)
    print("Seconds",round(monotonic()-mark,2),"peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","model","data","golden","dev","fleurs","course-dev"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--min-words",type=int,default=2)
    p.add_argument("--lags",type=int,nargs="+",default=[0,2,4])
    run(p.parse_args())
