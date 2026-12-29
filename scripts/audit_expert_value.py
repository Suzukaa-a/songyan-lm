#!/usr/bin/env python3
"""Measure the value of the mixed and long-speech updates on independently held-out audio.

Usage: python scripts/audit_expert_value.py --experiment lectureTransfer --data sourceDev \
    --dev /dev/shm/songyan/zhValidation --golden public_eval --fleurs /dev/shm/songyan/fleurs \
    --out routeStudy
Only the validation loader checks for duplicate recordings in the benchmark. Routing
can use audio; reference-dependent oracle scores are for diagnosis only.
"""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager,ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from probe_encoder_transfer import Transfer
from songyan_omni.acoustic_blend import source_weights
from songyan_omni.acoustic_prompt import block
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.speech_mode import EarlySpeechMode,UpperExpert
from train_bilingual_transfer import held_samples
from train_speech_mode import load_trunk
from train_switch_density import setup


@contextmanager
def controlled_route(cfg):
    draft,trunk = load_trunk(cfg.pool,cfg.acoustic,cfg.base)
    encoder = draft.speech.encoder
    Transfer(draft.speech,source_weights(cfg.source)).apply(1,50,.25)
    def read(path):
        return torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    gate = EarlySpeechMode.restore(read(cfg.frozen_route[0])).cuda().eval().requires_grad_(False)
    def expert(path):
        return UpperExpert.from_shared(encoder,gate.depth,read(path)).cuda().eval().requires_grad_(False)
    bilingual,duration = expert(cfg.frozen_route[1]),expert(cfg.duration)
    state = {}
    with ExitStack() as stack:
        stack.callback(draft.close)
        traces = stack.enter_context(trunk.attach(encoder))
        def begin(_,inputs):
            traces.clear()
            state["time"] = ((inputs[1].float()-4)*.006-1).clamp(0,1)
        def mix(_,inputs,out):
            x,mask = out[:2]
            local = gate.gains(x.detach(),mask)[0]
            state["original"] = local
            state["mix"],state["long"] = state["choose"](x.detach(),mask,local,state["time"])
        stack.callback(encoder.register_forward_pre_hook(begin).remove)
        stack.callback(block(encoder,gate.depth).register_forward_hook(mix).remove)
        stack.enter_context(bilingual.install(encoder,lambda:state["mix"]))
        stack.enter_context(duration.install(encoder,lambda:state["long"]))
        yield draft,state,gate


def fixed(x,mask,mix,duration):
    return mix,duration


def policies():
    return {
        "local":fixed,
        "no_mix":lambda x,m,a,d:(a*0,d),
        "full_mix":lambda x,m,a,d:(torch.ones_like(a),d),
        "no_duration":lambda x,m,a,d:(a,d*0),
        "no_adapters":lambda x,m,a,d:(a*0,d*0),
        "continuous":lambda x,m,a,d:(a,torch.ones_like(d)),
        "hard":lambda x,m,a,d:((a>=.5).float(),d),
        "per_utterance":lambda x,m,a,d:(a[:,0],d)
    }


@torch.inference_mode()
def evaluate(draft,state,examples,policy,batch):
    metrics = defaultdict(list)
    state["choose"] = policy
    for i in range(0,len(examples),batch):
        group = examples[i:i+batch]
        z,n,_,_ = acoustic_forward(draft,[r[0] for r in group])
        decoded = draft.speech.decode(z,n)
        for (_,ref,lang,tag),hyp in zip(group,decoded,strict=True):
            metrics[tag].append(100*compute_normalized_mer(ref,hyp,lang=lang,yue_semantic_parity=False))
        del z
    return {k:np.asarray(v) for k,v in metrics.items()}


def corpus(args):
    cfg = setup(args.experiment)
    for key in ("dev","data","fleurs","golden"):
        setattr(cfg,key,getattr(args,key))
    cfg.course_dev = None
    cfg.dev_limit = args.limit
    return cfg,held_samples(cfg)


def run(args):
    t0 = monotonic()
    torch.manual_seed(381)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.17)
    torch.set_float32_matmul_precision("high")
    cfg,examples = corpus(args)
    results = {}
    args.out.mkdir(exist_ok=True,parents=True)
    with controlled_route(cfg) as (draft,state,gate):
        print("Gating",gate.spec,"ranked",list(policies()),flush=True)
        for name,fn in policies().items():
            result = evaluate(draft,state,examples,fn,args.batch)
            np.savez(args.out/(name+".npz"),**result)
            results[name] = result
            print("Routed",name,{k:round(float(v.mean()),3) for k,v in result.items()},
                  round(monotonic()-t0,2),flush=True)
    for group in results["local"]:
        scores = np.stack([x[group] for x in results.values()])
        print("Routing upper bound",group,scores.shape[1],np.round(scores.mean(1),3).tolist(),
              "oracle",round(float(scores.min(0).mean()),3),
              "improvable",int((scores.min(0)<scores[0]).sum()),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","data","dev","golden","fleurs","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--limit",type=int,default=320)
    p.add_argument("--batch",type=int,default=24)
    run(p.parse_args())
