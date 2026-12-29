#!/usr/bin/env python3
"""Measure the cost of bypassing whole layers, attention and FFNs on real training prefixes.

Usage: python scripts/profile_aed_decoder.py --teacher experts/FireRed2 --speech pairedR4 --out profile.json
"""
import argparse
from pathlib import Path
import json
from time import monotonic

import torch

from songyan_omni.aed_transfer import AedGuide, aed_labels, END
from songyan_omni.unified_batches import SpeechStream


def component(block, x, memory, allowed, mask, skip):
    if skip == "all":
        return x
    if skip != "self":
        n = block.self_attn_norm(x)
        x = x + block.self_attn(n,n,n,mask=allowed)
    if skip != "cross":
        x = x + block.cross_attn(block.cross_attn_norm(x),memory,memory,mask=mask)
    if skip != "ffn":
        x = x + block.mlp(block.mlp_norm(x))
    return x


def classify(dec, h):
    return dec.tgt_word_prj(dec.layer_norm_out(h))


def evaluate(z, y, ref):
    valid = y>=END
    ix = y.masked_fill(~valid,0)
    logp = z.float().log_softmax(-1)
    costs = -logp.gather(2,ix.unsqueeze(-1)).squeeze(-1)
    guess = z.argmax(-1)
    items = torch.stack((costs*valid, (guess!=ix)&valid, (guess!=ref)&valid, valid),dim=-1)
    return items.sum(1)

@torch.inference_mode()
def run(opts):
    mix = {"cmn":.22,"en":.27,"csw":.24,"yue":.18,"regional_cmn":.09}
    data = SpeechStream(opts.speech,opts.batch,workers=6,seed=4092026,hotwords=0.,silence=0.,
                        concat=.18,long_form=.17,speech_shares=mix)
    guide = AedGuide(opts.teacher,torch.device("cuda"))
    dec = guide.decoder
    n = len(dec.layer_stack)
    modes = ("all","self","cross","ffn")
    labels = ("total","en","yue","other","long")
    evidence = torch.zeros(1+len(modes)*n,len(labels),4,device="cuda")
    start = monotonic()
    for batch in range(opts.batches):
        waves,texts,langs,_ = data.batch()
        feats,_,mask = guide.encode(waves)
        x,y = aed_labels(guide.tokenizer,texts,feats.device)
        named = [[1.,float(l=="en"),float(l=="yue"),float(l not in ("en","yue")),float(len(w)>16*16000)]
                  for l,w in zip(langs,waves,strict=True)]
        weights = torch.tensor(named,device=feats.device).T
        allowed = dec.ignored_target_position_is_0(x,dec.pad_id)
        inputs = [dec.tgt_word_emb(x)*dec.scale+dec.positional_encoding(x)]
        for layer in dec.layer_stack:
            inputs.append(layer(inputs[-1],feats,allowed,mask))
        z = classify(dec,inputs[-1])
        answer = z.argmax(-1)
        evidence[0] += weights @ evaluate(z,y,answer)
        if batch==0:
            torch.testing.assert_close(guide.predict(feats,mask,x),z)
        # Reuse prefix activations. The original layers still process the perturbed suffix.
        for block,layer in enumerate(dec.layer_stack):
            if batch==0:
                matched = component(layer,inputs[block],feats,allowed,mask,None)
                torch.testing.assert_close(matched,inputs[block+1])
            for branch,mode in enumerate(modes):
                state = component(layer,inputs[block],feats,allowed,mask,mode)
                for j in range(block+1,n):
                    state = dec.layer_stack[j](state,feats,allowed,mask)
                evidence[1+block*len(modes)+branch] += weights @ evaluate(classify(dec,state),y,answer)
        if batch%4==0:
            print("Batches",batch+1,round(monotonic()-start,1),data.counts,flush=True)
    data.close()
    counts = evidence[...,3:4].clamp_min(1)
    values = (evidence[...,:3]/counts).cpu()
    base,delta = values[0],(values[1:]-values[0]).reshape(n,len(modes),len(labels),3)
    print("Counts",counts[0,:,0].tolist(),"Original",base[:,1].tolist(),flush=True)
    for j,mode in enumerate(modes):
        print(mode,"error delta (pp)",[round(f*100,2) for f in delta[:,j,0,1].tolist()],flush=True)
    opts.out.write_text(json.dumps(dict(n=counts[0,:,0].tolist(),base=base.tolist(),modes=modes,
                                         groups=labels,columns=("ce","error","change"),delta=delta.tolist())))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher","speech","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--batches",type=int,default=24)
    run(p.parse_args())
