#!/usr/bin/env python3
"""Select speech attention heads on the training partition by token-to-time locality.

Usage: python scripts/inspect_aed_attention.py --speech pairedR4 --teacher experts/FireRed2 --out heads.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from songyan_omni.aed_transfer import AedGuide, aed_labels
from songyan_omni.unified_batches import SpeechStream


@torch.no_grad()
def measure(opts):
    mix = {"cmn":.22, "en":.29, "csw":.26, "yue":.19, "regional_cmn":.04}
    data = SpeechStream(opts.speech, opts.batch, workers=6, speech_shares=mix, silence=0.,
                        concat=.2, hotwords=0., long_form=.16, seed=6028)
    teacher = AedGuide(opts.teacher, torch.device("cuda"))
    shape = (len(teacher.decoder.layer_stack), teacher.decoder.layer_stack[0].cross_attn.n_head)
    totals = torch.zeros((*shape, 5), device="cuda")
    hits = torch.zeros(3, device="cuda")
    for step in range(opts.steps):
        waves, texts, _, _ = data.batch()
        memory, sizes, mask = teacher.encode(waves)
        x, y = aed_labels(teacher.tokenizer, texts, memory.device)
        live = y >= 0
        lengths = live.sum(1)
        pos = torch.arange(y.shape[1], device=y.device)
        clock = torch.arange(memory.shape[1], device=y.device)
        steps = ((pos[None]+.5)/lengths[:, None]).clamp_max(1.)
        center = (clock[None]+.5)/sizes[:, None]
        use = (lengths[:, None] >= 5) & (pos[None] < lengths[:, None]-1)
        pairs = use[:, 1:]
        def capture(layer, q, k):
            if layer not in opts.inspect:
                return
            logits = (q @ k.transpose(-1,-2)) / q.shape[-1]**.5
            soft = logits.masked_fill(~mask[:,None].bool(), -torch.inf).float().softmax(-1)
            peak = soft.max(-1).values
            loc = (soft * center[:,None,None]).sum(-1)
            err = (loc-steps[:,None]).abs()
            back = (loc[...,1:] + .03 < loc[...,:-1]).float()
            h = -(soft*soft.clamp_min(1.e-9).log()).sum(-1)
            for idx, value in enumerate((peak,err,h)):
                totals[layer,:,idx] += (value*use[:,None]).sum((0,2))
            totals[layer,:,3] += (back*pairs[:,None]).sum((0,2))
            totals[layer,:,4] += use.sum()
        z = teacher.predict(memory,mask,x,capture)
        hits += torch.stack((live.sum(), (z.argmax(-1)==y).sum(), (y==1).sum()))
        if step == 0:
            print("Shape",tuple(memory.shape),tuple(z.shape), "layers and heads",shape,flush=True)
    data.close()
    rates = (totals[...,:4] / totals[...,4:].clamp_min(1)).cpu()
    choice = {}
    for layer in opts.inspect:
        peak, error, entropy, backwards = rates[layer].T
        # Encourage strongly localized heads without penalizing nonlinear speaking rates.
        cost = error + .45*backwards + .025*entropy
        ids = cost.argsort()[:opts.heads]
        choice[str(layer)] = ids.tolist()
        print("Layer",layer,"peak/offset/entropy/backwards",rates[layer,ids].mean(0).mul(1000).round().div(1000).tolist(),
              "heads",ids.tolist(),flush=True)
    print("Stream",data.counts,data.sources,"Teacher",hits.tolist(),"GPU GiB",torch.cuda.max_memory_allocated()/2**30)
    opts.out.write_text(json.dumps(choice))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("speech","teacher","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--steps",type=int,default=24)
    p.add_argument("--batch",type=int,default=36)
    p.add_argument("--inspect",type=int,nargs="+",default=list(range(16)))
    p.add_argument("--heads",type=int,default=8)
    measure(p.parse_args())
