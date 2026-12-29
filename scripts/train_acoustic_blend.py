#!/usr/bin/env python3
"""Fit acoustic transfer coefficients on supervised multilingual speech with the keyboard frozen.

Usage: python scripts/train_acoustic_blend.py --pool pool --acoustic sense_small --source experts/funCTC \
    --speech shortRouteSpeech --base turnRouted/step_001400.pt --out speechBlend \
    --dev sourceDev --golden public_eval --frozen-route temporalRoute/step_002000.pt phraseDepth/step_007500.pt
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from songyan_omni.acoustic_blend import TransferRates
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream, read_record
from songyan_omni.acoustic_blend import source_weights
from train_deliberation import validation
from train_shared_speech import frozen_routing, supervision
from train_speech_mode import load_trunk
from validate_source_speech import conversation


SHARES = {"cmn": .17, "csw": .36, "regional_cmn": .16, "yue": .19, "en": .12}


def held(args):
    rows = validation(args.speech, 120)
    with ThreadPoolExecutor(4) as workers:
        waves = workers.map(lambda row: read_record(args.speech,row), rows)
        items = [(wave,row["text"],row["lang"],row["group"]) for wave,row in zip(waves,rows,strict=True)]
    items.extend(c for c,_ in conversation(args.dev,args.golden))
    print("Validation",dict(Counter(x[-1] for x in items)),flush=True)
    return sorted(items,key=lambda r:-len(r[0]))


@torch.no_grad()
def evaluate(args, draft, samples, traces, tag):
    rates = defaultdict(list)
    for i in range(0,len(samples),32):
        batch = samples[i:i+32]
        traces.clear()
        logits, lengths, _, _ = acoustic_forward(draft,[r[0] for r in batch])
        hyps = draft.speech.decode(logits,lengths)
        for (_,ref,lang,key),hyp in zip(batch,hyps,strict=True):
            rates[key].append(100*compute_normalized_mer(ref,hyp,lang=lang,yue_semantic_parity=False))
    print("Validation",tag,{k:round(float(np.mean(v)),4) for k,v in sorted(rates.items())},flush=True)
    np.savez(args.out/(tag+".npz"),**rates)


def save(args,step,factors,opt,stream):
    p = args.out/f"step_{step:06d}.pt"
    torch.save(dict(step=step,spec=factors.spec,model=factors.state_dict(),optimizer=opt.state_dict(),
                    shares=dict(stream.counts),seed=args.seed,batch=args.batch,rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state()),p.with_suffix(".new"))
    p.with_suffix(".new").replace(p)
    print("Saved",p,p.stat().st_size,flush=True)


def train(args,stream):
    started = monotonic()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.39)
    torch.manual_seed(args.seed)
    draft,trunk = load_trunk(args.pool,args.acoustic,args.base)
    encoder = draft.speech.encoder
    graph = SurfaceCTC(draft.speech.pieces,partial_han=True)
    config = {k:v for k,v in vars(args).items() if k not in ("resume","until","golden","dev")}
    config = json.dumps(dict(config,shares=SHARES),default=str,indent=2)
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/"config.json"
    if args.resume:
        if json.loads(config)!=json.loads(path.read_text()):
            raise ValueError("Keep the training configuration fixed on resume")
    else:
        with path.open("x") as f:
            f.write(config)
    args.expert_after = 50
    args.frozen_route = args.frozen_route or []
    samples = None
    with trunk.attach(encoder) as traces, frozen_routing(encoder,args):
        if not args.resume:
            samples = held(args)
            evaluate(args,draft,samples,traces,"original")
        factors = TransferRates(encoder,source_weights(args.source),channels=args.channels)
        opt = torch.optim.AdamW(factors.parameters(),lr=args.lr,weight_decay=.01,fused=True)
        first = 0
        if args.resume:
            z = torch.load(args.resume,weights_only=True,map_location="cpu")
            if z["spec"]!=factors.spec or z["seed"]!=args.seed or z["batch"]!=args.batch:
                raise ValueError("Incompatible acoustic transfer checkpoint")
            factors.load_state_dict(z["model"])
            opt.load_state_dict(z["optimizer"])
            first = z["step"]
            for _ in range(first):
                stream.batch()
            if dict(stream.counts)!=z["shares"]:
                raise ValueError("The recovered corpus does not reproduce the saved language counts")
            torch.set_rng_state(z["rng"])
            torch.cuda.set_rng_state(z["gpu_rng"])
            print("Restored",first,len(opt.state),"language counts",dict(stream.counts),flush=True)
        else:
            evaluate(args,draft,samples,traces,"uniform")
        last = args.until or args.steps
        if not first < last <= args.steps:
            raise ValueError("Check the saved step and acoustic training schedule")
        print("Fit",factors.dim,"coefficients",len(factors.index),"projections","full attention",
              "LoRA off in shared base","speech_text_ffn_dim",0,"free/total",torch.cuda.mem_get_info(),flush=True)
        stats = []
        for step in range(first+1,last+1):
            waves,texts,_,_ = stream.batch()
            lr = args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            traces.clear()
            scores,lengths,_,_ = acoustic_forward(draft,waves)
            ctc,valid = supervision(graph,scores,lengths,texts)
            weights = factors.values()
            loss = ctc+args.anchor*(weights-.25).square().mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(factors.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([ctc.detach(),valid.detach(),norm]))
            if step in (first+1,last) or step%50==0:
                means = torch.stack(stats).mean(0).tolist()
                stats.clear()
                values = weights.detach()
                print("Step",step,"CTC/coverage/grad",np.round(means,5).tolist(),
                      "mean/std",round(values.mean().item(),4),round(values.std().item(),4),
                      "GiB",round(torch.cuda.max_memory_allocated()/2**30,3),
                      "seconds",round(monotonic()-started,2),"seen",dict(stream.counts),flush=True)
            if step%args.save_every==0 or step==last:
                save(args,step,factors,opt,stream)
            if step%args.validate_every==0 or step==args.steps:
                if samples is None:
                    samples = held(args)
                evaluate(args,draft,samples,traces,f"learned_{step:06d}")


def run(args):
    stream = SpeechStream(args.speech,args.batch,workers=args.workers,seed=args.seed,
                          speech_shares=SHARES,silence=.03,hotwords=0.,concat=.14,dense_csw=.15)
    try:
        train(args,stream)
    finally:
        stream.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool","acoustic","source","speech","base","out","dev","golden"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--frozen-route",type=Path,nargs=2)
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--save-every",type=int,default=300)
    p.add_argument("--validate-every",type=int,default=300)
    p.add_argument("--channels",type=int,default=32)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--seed",type=int,default=235616)
    p.add_argument("--lr",type=float,default=.025)
    p.add_argument("--warmup",type=int,default=60)
    p.add_argument("--anchor",type=float,default=.3)
    run(p.parse_args())
