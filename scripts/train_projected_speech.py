#!/usr/bin/env python3
"""Train a width-reduced speech decoder with the standalone keyboard's intact MoE blocks.

Usage: python scripts/train_projected_speech.py --teacher experts/FireRed2 --pool pool \
  --base aedSharedM --speech pairedR4 --out thinM --steps 3000
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.aed_transfer import AedGuide, aed_labels, END
from songyan_omni.ctc_refinement import vary_negative
from songyan_omni.mobile import MobileModel
from songyan_omni.language_routing import LanguageSupervision
from songyan_omni.project_aed import project
from songyan_omni.speech_projection import ReducedDecoder
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream
from songyan_omni.unified_moe import compute_ratio_gated_distill_loss


def keyboard_from_rows(pool, out, spec, adapter, device):
    tok=SongyanUnifiedTokenizer.load(out/"tokenizer.json")
    keyboard=MobileModel.from_checkpoint(pool/"keyboard.pt",tok)
    keyboard.eval().requires_grad_(False).to(device=device,dtype=torch.bfloat16)
    keyboard.embed.weight[spec["moved"]]=adapter.to(device=device,dtype=keyboard.embed.weight.dtype)
    return keyboard


def create(opts,guide,state=None):
    device=guide.device
    if state is not None:
        spec=state["spec"]
        adapter=state["adapter"]
    else:
        # Take only the word IDs and the projected rows from the previous run.
        # Its decoder, learned routing changes, and optimizer are not transferred.
        shared=torch.load(opts.base/"step_000500.pt",map_location="cpu",mmap=True,weights_only=True)
        spec={k:shared["spec"][k] for k in ("moved","native","shared","teacher","revision","encoder_window_mode",
                                           "encoder_lora_active","vocabulary")}
        adapter=shared["adapter"]
        spec.update(speech_text_ffn_dim=opts.inner,
                    decoder=dict(width=512,source=1280,depth=16,self_heads=opts.self_heads,
                                 cross_heads=opts.cross_heads,inner=opts.inner,symbols=len(spec["native"])))
        (opts.out/"tokenizer.json").write_bytes((opts.base/"tokenizer.json").read_bytes())
    keyboard=keyboard_from_rows(opts.pool,opts.out,spec,adapter,device)
    small=ReducedDecoder(**spec["decoder"]).to(device)
    if state is None:
        small.bind(spec["native"],spec["shared"])
    else:
        small.load_state_dict(state["model"])
    for b in small.layers:
        b.read.kv.requires_grad_(False)
    print("Width transfer",spec["decoder"],"trainable",sum(p.numel() for p in small.parameters() if p.requires_grad),
          "all speech",sum(p.numel() for p in small.parameters()),"shared experts",
          sum(p.numel() for layer in keyboard.net.layers for p in layer.moe.parameters()),flush=True)
    return keyboard,small,spec,adapter


def stream(opts,calibration=False):
    extra={}
    if opts.rapid:
        from songyan_omni.speech_tempo import rapid_batch
        extra["unpack"]=rapid_batch
    return SpeechStream(opts.speech,opts.batch,seed=opts.seed+int(calibration),workers=opts.workers,
                        hotwords=0.,silence=0. if calibration else .09,concat=.18,long_form=.27 if opts.rapid else .20,
                        limit_seconds=40. if opts.rapid else 34.,speech_shares=opts.shares,**extra)


@torch.no_grad()
def calibrate(opts,guide,keyboard,model):
    speech=stream(opts,True)
    batches=[]
    for _ in range(opts.calibration):
        waves,texts,_,_=speech.batch()
        features,_,mask=guide.encode(waves)
        x,y=aed_labels(guide.tokenizer,texts,features.device)
        batches.append((features,mask,x,y))
    print("Selection",speech.counts,flush=True)
    speech.close()
    project(model,keyboard,guide,batches)
    print("Projected",round(torch.cuda.max_memory_allocated()/2**30,2),"GiB",flush=True)


def train_batch(guide,model,keyboard,batch,routing,fraction):
    waves,texts,langs,_=batch
    with torch.no_grad():
        features,_,mask=guide.encode(waves)
        x,y=aed_labels(guide.tokenizer,texts,features.device)
        live=y>=END
        pos=live.flatten().nonzero().flatten()
        gold=model.index[y.flatten()[pos]]-2
        selected=model.student_ids[gold+2]
        prior=routing.targets(langs,y.size(1),pos,selected)
        reference={}
        def output(i):
            def record(layer,args,value):
                h=value.flatten(0,1).index_select(0,pos)
                reference[i]=h.float()@model.basis
            return record
        hooks=[b.register_forward_hook(output(i)) for i,b in enumerate(guide.decoder.layer_stack)]
        try:
            native=guide.predict(features,mask,x)
        finally:
            for handle in hooks:
                handle.remove()
        logits=native.flatten(0,1)[pos].index_select(1,model.teacher_ids[2:])
        quiet=y[:,0].eq(END)[pos//y.size(1)]
        logits=torch.where(quiet[:,None],F.one_hot(gold,logits.size(-1)).to(logits.dtype)*24.,logits)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        z,_,route,align=model(keyboard,model.index[x],model.table(keyboard.embed.weight),model.memory(features),
                              mask[:,None].bool(),route=prior,selected=pos,compare=reference)
        loss,ce,kl,_=compute_ratio_gated_distill_loss(z,logits,gold,temperature=1.6,
                                                       kl_max_weight=.70,kl_min_ratio=0.)
        first=pos.remainder(y.size(1))==0
        cost=F.cross_entropy(z.float(),gold,reduction="none")
        opening=(cost*first).sum()/first.sum().clamp_min(1)
        objective=loss+max(.2,1.35-2.*fraction)*align+.09*opening+.05*route
    with torch.no_grad():
        acc=(z.argmax(-1)==gold).float().mean()
        ref=(logits.argmax(-1)==gold).float().mean()
        return objective,dict(ce=ce,kl=kl,first=opening,route=route,align=align,acc=acc,teacher=ref)

def snapshot(opts,step,model,spec,adapter,opt):
    path=opts.out/f"step_{step:06d}.pt"
    state=dict(step=step,spec=spec,model=model.state_dict(),adapter=adapter,optimizer=opt.state_dict(),
               rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),seed=opts.seed,
               batch=opts.batch,schedule=opts.steps,shares=opts.shares)
    tmp=path.with_suffix(".writing")
    torch.save(state,tmp)
    tmp.replace(path)
    print("Saved",path,path.stat().st_size,flush=True)


def run(opts):
    start=0
    state=None
    if opts.resume:
        state=torch.load(opts.resume,weights_only=True,map_location="cpu",mmap=True)
        start=state["step"]
        if (state["seed"],state["batch"],state["schedule"],state["shares"])!=(opts.seed,opts.batch,opts.steps,opts.shares):
            raise ValueError("Resume with the original data and learning schedule")
    else:
        opts.out.mkdir(parents=True)
        (opts.out/"config.json").write_text(json.dumps(vars(opts),default=str,indent=2))
    teacher=AedGuide(opts.teacher,torch.device("cuda"))
    if opts.initialize:
        initial=torch.load(opts.initialize,weights_only=True,map_location="cpu",mmap=True)
        src=opts.initialize.parent
        print("Source",src,"step",initial["step"],"optimizer states",len(initial["optimizer"]["state"]),
              "prior shares",initial["shares"],"spec",{k:initial["spec"][k] for k in (
                  "decoder","encoder_window_mode","encoder_lora_active","speech_text_ffn_dim")},flush=True)
        if not state:
            (opts.out/"tokenizer.json").write_bytes((src/"tokenizer.json").read_bytes())
    else:
        initial=None
    keyboard,model,spec,adapter=create(opts,teacher,state or initial)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=opts.lr,
                           betas=(.9,.98),weight_decay=.006,fused=True)
    routing=LanguageSupervision(keyboard.tok,teacher.device)
    if not state and not initial:
        calibrate(opts,teacher,keyboard,model)
    del initial
    speech=stream(opts)
    if state:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        for _ in range(start):
            speech.batch()
        del state
    stats=Counter()
    pace=Counter()
    seconds=0.
    clock=monotonic()
    for step in range(start+1,opts.steps+1):
        opt.zero_grad(set_to_none=True)
        scale=cosine_warmup_lr_scale(step,opts.steps,opts.warmup,.12)
        opt.param_groups[0]["lr"]=scale*opts.lr
        batch=speech.batch()
        rng=np.random.default_rng([opts.seed,step])
        for i,lang in enumerate(batch[2]):
            if lang=="silence":
                batch[0][i]=vary_negative(batch[0][i],rng)
        seconds+=sum(map(len,batch[0]))/16000.
        for wave,text,lang in zip(*batch[:3],strict=True):
            if not text:
                continue
            length=len(wave)/16000.
            pace["utterances"]+=1
            pace["long"]+=int(length>=20.)
            pace["seconds"]+=length
            pace["high_density"]+=int(length>=20. and (len(text.split())>=2.6*length if lang=="en" else len(text)>=4.*length))
        loss,res=train_batch(teacher,model,keyboard,batch,routing,step/opts.steps)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        if not opts.preflight:
            opt.step()
        stats.update({k:float(v.detach()) for k,v in res.items()})
        stats["n"]+=1
        if step in (1,10,50,opts.steps) or not step%100:
            if step in (1,50,opts.steps) or not step%500:
                n=sum(speech.counts.values())
                print("Draws",{k:round(v/n,4) for k,v in speech.counts.items()},"sources",speech.sources,flush=True)
                print("Exposure",dict(pace),flush=True)
            print(json.dumps(dict(step=step,elapsed=round(monotonic()-clock,1),hours=round(seconds/3600,2),
                                  gpu_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
                                  grad=round(float(norm),3),lr=round(scale*opts.lr,6),
                                  **{k:round(stats[k]/stats["n"],4)for k in res})),flush=True)
            stats.clear()
        if not opts.preflight and (step%opts.save_every==0 or step==opts.steps):
            snapshot(opts,step,model,spec,adapter,opt)
    speech.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("pool","base","speech","out","teacher"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--initialize",type=Path,help="Start a new training schedule from a projected speech checkpoint")
    p.add_argument("--rapid",action="store_true",help="Include faster speech and longer continuous recordings")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--save-every",type=int,default=1000)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--seed",type=int,default=49519)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--self-heads",type=int,default=6)
    p.add_argument("--cross-heads",type=int,default=8)
    p.add_argument("--inner",type=int,default=1024)
    p.add_argument("--calibration",type=int,default=48)
    p.add_argument("--lr",type=float,default=.00036)
    p.add_argument("--warmup",type=int,default=110)
    args=p.parse_args()
    args.shares=dict(cmn=.22,en=.30,csw=.25,yue=.18,regional_cmn=.05)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    run(args)
