#!/usr/bin/env python3
"""Measure a Mandarin speech branch on frozen first-pass transcripts, without reference hints.

Usage: python scripts/eval_mandarin_reader.py --reader readProjection --base verdict/roundedM \
    --golden public_eval --out verdict/projectionM
    For development, also pass --panel devNativeM.json --experiment lectureTransfer --dev DIR --data DIR --fleurs DIR.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch

from audit_expert_value import corpus
from calibrate_mandarin_reader import prepared
from eval_audio_preferences import summarize
from eval_ctc_refinement import write_predictions
from songyan_omni.golden import load_clips
from songyan_omni.mandarin import may_read, usable, load_reader
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor


def network(reader,checkpoint=None,*,activations=False,unquantized=False,encoder_bits=4,decoder_bits=4):
    cfg = json.loads((reader/"recipe.json").read_text())
    keyboard = SongyanUnifiedTokenizer.load(Path(cfg["pool"])/"tokenizer.json")
    net = load_reader(Path(cfg["source"]),cfg["units"],keyboard).cuda().bfloat16()
    if not unquantized:
        prepared(net,reader,encoder_bits=encoder_bits,decoder_bits=decoder_bits)
    if activations:
        from songyan_omni.mobile_qat import prepare_activations
        prepare_activations(net)
    if checkpoint:
        from train_mandarin_reader import restore
        restore(net,reader,checkpoint,encoder_bits=encoder_bits,decoder_bits=decoder_bits)
    return net


def panel(args):
    if args.panel:
        _,cases = corpus(args)
        original = json.loads(args.panel.read_text())
        if [(n,k) for n,k,_ in original]!=[(len(w),k) for w,r,l,k in cases]:
            raise ValueError("The cached development audio order has changed")
        return cases,[h for n,k,h in original],None
    saved = {(r["split"],r["id"]):r["hyp"] for r in map(json.loads,(args.base/"predictions.jsonl").open())}
    clips = sorted(load_clips(args.golden),key=lambda c:c.seconds)
    cases = [(c.load(),c.text,c.lang,c.split) for c in clips]
    return cases,[saved[c.split,c.uid] for c in clips],clips


@torch.no_grad()
def second_pass(net,mel,waves,batch):
    output = []
    for i in range(0,len(waves),batch):
        group = waves[i:i+batch]
        output.extend(net.transcribe(group,[""]*len(group),mel,max_new=384))
    return output


def combine(cases,initial,indices,updates):
    combined = initial.copy()
    used,bypassed = Counter(),Counter()
    for i,after in zip(indices,updates,strict=True):
        key = cases[i][-1]
        if usable(initial[i],after):
            combined[i] = after
            used[key] += 1
        else:
            bypassed[key] += 1
    print("Used Mandarin branch",dict(used),"incomplete",dict(bypassed),flush=True)
    return combined


def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.22)
    net = network(args.reader,args.checkpoint)
    mel = MelExtractor(torch.device("cuda"))
    cases,initial,clips = panel(args)
    indices = [i for i,h in enumerate(initial) if may_read(h)]
    waves = [cases[i][0] for i in indices]
    result = second_pass(net,mel,waves,args.batch)
    after = combine(cases,initial,indices,result)
    summarize(args.reader.name,cases,initial,after)
    if clips is not None:
        info = [dict(changed=h!=p) for h,p in zip(initial,after,strict=True)]
        write_predictions(args.out,clips,after,info,monotonic()-start)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("golden","reader"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("base","out","panel","experiment","dev","data","fleurs","checkpoint"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--limit",type=int,default=320)
    p.add_argument("--batch",type=int,default=24)
    a = p.parse_args()
    if a.panel:
        if not (a.experiment and a.dev and a.data and a.fleurs):
            p.error("Development requires the original speech experiment and its held-out audio")
    elif not (a.base and a.out):
        p.error("Set the frozen decoder predictions and output directory")
    run(a)
