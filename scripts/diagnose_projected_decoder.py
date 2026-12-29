#!/usr/bin/env python3
"""Locate acoustic language-model compression loss with exact prefix and suffix replacements.

Usage: python scripts/diagnose_projected_decoder.py --run thinSharedM --step 3000 \
  --speech pairedWild --out decoder_loss.json
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from songyan_omni.aed_transfer import AedGuide,aed_labels,END
from train_long_speech import heldout
from train_projected_speech import create


@torch.inference_mode()
def run(opts):
    config=json.loads((opts.run/"config.json").read_text())
    guide=AedGuide(Path(config["teacher"]),torch.device("cuda"))
    dec=guide.decoder
    state=torch.load(opts.run/f"step_{opts.step:06d}.pt",weights_only=True,map_location="cpu",mmap=True)
    keyboard,small,_,_=create(argparse.Namespace(pool=Path(config["pool"]),out=opts.run),guide,state)
    small.eval()
    labels,head=small.table(keyboard.embed.weight)
    samples=[s for s in heldout(opts.speech,opts.count,join_limit=34*16000) if s[-1]!="quiet"]
    n=len(small.layers)
    keys=["all","en","csw","cmn","yue","other","long"]
    kinds=["native_prefix","native_suffix","output_only","roundtrip"]
    results=torch.zeros(len(kinds),n+1,len(keys),4,device="cuda",dtype=torch.float64)
    start=monotonic()
    for k in range(0,len(samples),opts.batch):
        group=samples[k:k+opts.batch]
        feats,_,mask=guide.encode([r[0]for r in group])
        x,y=aed_labels(guide.tokenizer,[r[1]for r in group],guide.device)
        allowed=dec.ignored_target_position_is_0(x,dec.pad_id)
        valid=y>=END
        groups=[r[-1].removesuffix("_long")for r in group]
        # Hold out real utterances, including manually concatenated long-form batches.
        weights=torch.tensor([[1.,*(float(s==q) for q in keys[1:5]),float(s not in keys[1:5]),
                               float(len(example[0])>=16*16000)]for example,s in zip(group,groups,strict=True)],
                             device="cuda",dtype=torch.float64).T
        def score(ids):
            return weights@torch.stack(((ids!=y)&valid,(ids!=target)&valid,(ids==END)&(y>END),valid),-1).sum(1).double()
        native=[dec.tgt_word_emb(x)*dec.scale+dec.positional_encoding(x)]
        for layer in dec.layer_stack:
            native.append(layer(native[-1],feats,allowed,mask))
        def classify(h):
            return dec.tgt_word_prj(dec.layer_norm_out(h)).argmax(-1)
        target=classify(native[-1])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            mem=small.memory(feats)
            def residual(h,i):
                layer=small.layers[i]
                bank=keyboard.net.layers[i-1].moe if layer.moe_in is not None else None
                return layer(h,mem[i],mask[:,None].bool(),experts=bank)[0]
            def read(h):
                z=F.linear(small.final(h),head,small.bias)
                return small.teacher_ids[z.argmax(-1)+2]
            states=[F.embedding(small.index[x],labels)+small.positions[:x.size(1)]]
            for i in range(n):
                states.append(residual(states[-1],i))
            if not k:
                z,*_=small(keyboard,small.index[x],(labels,head),mem,mask[:,None].bool())
                torch.testing.assert_close(read(states[-1]),small.teacher_ids[z.argmax(-1)+2])
        for i in range(n+1):
            basis=small.basis
            baseline=native[i].float()
            projected=baseline@basis
            # Prefix replacement retains only the 512 coordinates available at deployment.
            with torch.autocast("cuda",dtype=torch.bfloat16):
                h=projected
                for j in range(i,n):
                    h=residual(h,j)
                results[0,i]+=score(read(h))
                results[2,i]+=score(read(states[i]))
            # Apply the original suffix to two equally narrow states. Their difference
            # isolates prediction error from the cost of a lossy interface.
            z=torch.cat([states[i].float(),projected],0)@basis.T
            z=z.to(feats.dtype)
            memory=feats.repeat(2,1,1)
            tgt=allowed.repeat(2,1,1)
            audio=mask.repeat(2,1,1)
            for j in range(i,n):
                z=dec.layer_stack[j](z,memory,tgt,audio)
            learned,perfect=classify(z).chunk(2)
            results[1,i]+=score(learned)
            results[3,i]+=score(perfect)
        if k==0:
            reference=score(target)
        else:
            reference+=score(target)
        if not k%(6*opts.batch):
            print("Recordings",k+len(group),len(samples),round(monotonic()-start,1),flush=True)
    data={"groups":keys,"cols":["errors","changed","early","n"],"reference":reference.long().tolist()}
    print("Reference",data["reference"][0],"elapsed",round(monotonic()-start,2),flush=True)
    for name,values in zip(kinds,results,strict=True):
        data[name]=values.long().tolist()
        for index in (0,1,6):
            print(name,keys[index],[round(x,2) for x in (100*values[:,index,0]/values[:,index,3]).tolist()],flush=True)
    opts.out.write_text(json.dumps(data,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","speech","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--count",type=int,default=96)
    p.add_argument("--batch",type=int,default=32)
    run(p.parse_args())
