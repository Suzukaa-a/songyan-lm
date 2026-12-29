#!/usr/bin/env python3
"""Compare acoustic support for matched readouts on held-out audio. No optimization or relabelling.

Usage: python scripts/score_mandarin_evidence.py --reader bilingualReader --experiment lectureTransfer \
    --data sourceDev --dev zhValidation --fleurs fleurs --golden public_eval --panel devNativeM.json \
    --candidates bilingualDev.json --out evidence.npy
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from eval_mandarin_reader import network,panel
from songyan_omni.aligned import speech_answer
from songyan_omni.mandarin import usable
from songyan_omni.tokenizer import BYTE_OFFSET,EOS_ID
from songyan_omni.train_utils import MelExtractor


@torch.inference_mode()
def confidence(net,features,lengths,texts):
    answers = [speech_answer(net.tok,"cmn",s) for s in texts]
    x,ids,gold = net.audio_inputs(features,lengths,[""]*len(lengths),answers)
    scores = net.supervised(x,ids).float()
    sizes = torch.tensor([len(s) for s in answers],device="cuda")
    first = sizes.cumsum(0)-sizes
    language = scores[first].index_select(1,net.lang_rows).softmax(1)
    owner = ids//x.size(1)
    use = (gold>=BYTE_OFFSET)|(gold==EOS_ID)
    logits = scores[use].masked_fill(~net.text_rows,-torch.inf)
    labels = gold[use]
    row = owner[use]
    loss = F.cross_entropy(logits,labels,reduction="none")
    def total(v):
        return torch.zeros(len(lengths),device="cuda").scatter_add_(0,row,v.float())
    n = total(torch.ones_like(row))
    high = logits.topk(2).values
    errors = total(logits.argmax(-1)!=labels)/n
    delta = high[:,0]-high[:,1]
    return torch.stack([total(loss)/n,errors,total(delta)/n,total(delta<1.)/n,
                        total(delta<2.)/n,total(loss.clamp_max(4.))/n,language[:,0],n],1)


@torch.inference_mode()
def compare(net,cases,initial,other,batch):
    mel = MelExtractor(torch.device("cuda"))
    ids = [i for i,(a,b) in enumerate(zip(initial,other,strict=True)) if b and a and usable(a,b)]
    values = np.full((len(cases),2,8),np.nan,dtype=np.float32)
    start = monotonic()
    for j in range(0,len(ids),batch):
        group = ids[j:j+batch]
        waves = [cases[i][0] for i in group]
        y,lengths = net.features(waves,mel)
        for k,items in enumerate((initial,other)):
            values[group,k] = confidence(net,y,lengths,[items[i] for i in group]).cpu().numpy()
        if not j or j%(batch*20)==0:
            print("Acoustic support",j,len(ids),round(monotonic()-start,2),flush=True)
    return values


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.2)
    cases,initial,clips = panel(args)
    decoded = json.loads(args.candidates.read_text())
    if clips is None:
        other = decoded
    else:
        other = [""]*len(clips)
        for i,s in zip(*decoded,strict=True):
            other[i] = s
    net = network(args.reader,args.checkpoint)
    stats = compare(net,cases,initial,other,args.batch)
    np.save(args.out,stats)
    print("Scored comparable pairs",np.isfinite(stats[:,0,0]).sum(),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("reader","candidates","out","golden"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("data","dev","fleurs","panel","experiment","base"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--limit",type=int,default=320)
    p.add_argument("--batch",type=int,default=20)
    run(p.parse_args())
