#!/usr/bin/env python3
"""Measure acoustic width and information loss on independent recordings before reducing the encoder.

Usage: python scripts/profile_aed_memory.py --teacher experts/FireRed2 --speech pairedR4 --out memory_profile.json
"""
import argparse
import json
from pathlib import Path

import torch

from songyan_omni.aed_transfer import AedGuide,aed_labels,END
from songyan_omni.unified_batches import SpeechStream
from train_long_speech import heldout


@torch.inference_mode()
def profile(opts):
    device=torch.device("cuda")
    guide=AedGuide(opts.teacher,device)
    encoder=guide.model.encoder
    n=len(encoder.layer_stack)
    mix=dict(en=.3,cmn=.23,csw=.23,yue=.18,regional_cmn=.06)
    batches=SpeechStream(opts.speech,opts.batch,workers=6,seed=572301,hotwords=0.,silence=0.,
                         concat=.05,long_form=.08,speech_shares=mix)
    moments=torch.zeros(n,1280,1280,device=device)
    sums=torch.zeros(n,1280,device=device)
    def collect(i):
        def store(module,args,kwargs,hidden):
            mask=kwargs["pad_mask"].squeeze(1).bool()
            flat=hidden[mask].float()
            moments[i].addmm_(flat.T,flat)
            sums[i].add_(flat.sum(0))
        return store
    handles=[b.register_forward_hook(collect(i),with_kwargs=True)for i,b in enumerate(encoder.layer_stack)]
    frames=0
    try:
        for _ in range(opts.batches):
            waves,*_=batches.batch()
            _,_,mask=guide.encode(waves)
            frames+=int(mask.sum())
        print("Train",batches.counts,"frames",frames,flush=True)
    finally:
        batches.close()
        for handle in handles:
            handle.remove()
    avg=sums/frames
    moments=moments/frames-avg.unsqueeze(-1)@avg.unsqueeze(1)
    lam,bases=torch.linalg.eigh(moments)
    widths=opts.widths
    ratios={w:(lam[:,-w:].sum(1)/lam.sum(1)).tolist() for w in widths}
    for w,seq in ratios.items():
        print(w,"energy",[round(100*t,2)for t in seq],flush=True)
    dev=[s for s in heldout(opts.speech,opts.per_group,join_limit=35*16000)if s[-1]!="quiet"]
    counts=torch.zeros(len(widths)+1,5,device=device)
    for j in range(0,len(dev),opts.batch):
        group=dev[j:j+opts.batch]
        memory,_,mask=guide.encode([g[0]for g in group])
        x,y=aed_labels(guide.tokenizer,[g[1]for g in group],device)
        actual=y>=END
        ref=guide.predict(memory,mask,x)
        ref_ids=ref.argmax(-1)
        logp=ref[actual].float().log_softmax(-1)
        for i,w in enumerate([1280]+widths):
            if not i:
                logits=ref
            else:
                basis=bases[-1,:,-w:]
                lower=(memory.float()-avg[-1])@basis
                reconstructed=lower@basis.T+avg[-1]
                logits=guide.predict(reconstructed.to(memory.dtype),mask,x)
            prediction=logits.argmax(-1)
            z=logits[actual].float().log_softmax(-1)
            loss=-z.gather(1,y[actual][:,None]).sum()
            kl=(logp.exp()*(logp-z)).sum()
            counts[i]+=torch.stack([actual.sum(),(actual&(prediction!=y)).sum(),
                                    (actual&(prediction!=ref_ids)).sum(),loss,kl])
    results={}
    for w,values in zip([1280]+widths,counts.tolist(),strict=True):
        total,err,change,loss,kl=values
        results[w]=dict(error=100*err/total,change=100*change/total,ce=loss/total,kl=kl/total)
        print("Development",w,"symbols",int(total),[round(z,4)for z in results[w].values()],flush=True)
    opts.out.write_text(json.dumps(dict(energy=ratios,development=results),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("teacher","speech","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--widths",type=int,nargs="+",default=[256,384,512,640,768,1024])
    p.add_argument("--batches",type=int,default=30)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--per-group",type=int,default=120)
    profile(p.parse_args())
