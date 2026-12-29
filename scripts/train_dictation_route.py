#!/usr/bin/env python3
"""Decide on the small speech encoder whether a second audio pass is needed.

Usage: python scripts/train_dictation_route.py cache --source officialDev22/0.6B \
    --roots reviewAudio24 acousticMix24 longSpeech24 bookSpeech24 --cache voiceFeatures
       python scripts/train_dictation_route.py fit --roots reviewAudio24 acousticMix24 \
    longSpeech24 bookSpeech24 --cache voiceFeatures --out readGate.pt
       python scripts/train_dictation_route.py score --source officialDev22/0.6B \
    --out readGate.pt --panels officialDev22
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_aed_windows import CONDITIONS, recordings, slices, waveform
from prepare_commute_audio import excerpts
from probe_aed_quiet import statistics
from train_aed_language_gate import ENGLISH, MANDARIN, OTHER, choose, gate_targets, language_family
from songyan_omni.aligned import native_encoder
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.mobile_qat import MobileLinear, row8
from songyan_omni.train_utils import MelExtractor


def target(lang, text):
    """Prefer the conversational recognizer for hesitation or more than one English word."""
    latin = re.findall("[A-Za-z]+",text)
    han = re.search("[\u3400-\u9fff]",text)
    if lang=="en" and latin and not han:
        return ENGLISH
    if lang in ("cmn","csw") and han and len(latin)<=1 and not re.search("[呃嗯]",text):
        return MANDARIN
    return OTHER


def partition(rows, seed):
    # Keep all prompts from each test reader out of the short replay set as well.
    books = {i:row[1].split(":")[1] for i,row in enumerate(rows)
             if str(row[1]).startswith("approvedBooks:")}
    readers = np.random.default_rng(seed).permutation(np.unique(list(books.values())))
    held = set(readers[:max(1,len(readers)//10)])
    separate = np.array([str(r[1]).split(":")[0] in ("articleSpeech","uncutDialogue")
                         or books.get(i) in held for i,r in enumerate(rows)])
    prompts = {tuple(tokenize_for_mer(rows[i][3],lang=rows[i][2])) for i in np.flatnonzero(separate)}
    keep = np.array([tuple(tokenize_for_mer(r[3],lang=r[2])) not in prompts for r in rows])
    train = np.random.default_rng(seed+1).permutation(np.flatnonzero(keep & ~separate))
    cut = len(train)//12
    return train[cut:], train[:cut], np.flatnonzero(separate)


@torch.no_grad()
def acoustic(source):
    # Only read the original 18-layer audio tower. No decoder, token embeddings
    # or generated hypotheses participate in fitting the acoustic decision.
    from safetensors import safe_open
    from songyan_asr.qwen3_bridge import build_key_mapping

    net = native_encoder("M").eval().requires_grad_(False)
    names = {src:dst.removeprefix("encoder.") for src,dst in build_key_mapping(len(net.layers),0).items()
             if dst.startswith("encoder.")}
    state = {}
    for file in source.glob("*.safetensors"):
        with safe_open(file,framework="pt",device="cpu") as f:
            for key in names.keys() & set(f.keys()):
                state[names[key]] = f.get_tensor(key)
    net.load_state_dict(state)
    net.cuda()
    for name,layer in list(net.named_modules()):
        if isinstance(layer,(nn.Conv2d,nn.Linear)) and name!="subsampler.conv1":
            w=layer.weight
            w.copy_(row8(w.flatten(1)).view_as(w))
            if isinstance(layer,nn.Linear):
                net.set_submodule(name,MobileLinear(layer))
    print("Speech encoder",len(net.layers),"window",104,"output",net.proj2.out_features,
          "W8A8 simulation",sum(p.numel() for p in net.parameters()),flush=True)
    return net.bfloat16().eval(),MelExtractor(torch.device("cuda"))


@torch.no_grad()
def project(encoder, waves):
    net, mel = encoder
    x,n = mel.batch_wavs_to_mels(waves,torch.bfloat16)
    y = net(x,causal=False,valid_lengths=n)["audio_embeds"]
    return y,n


def summarize(encoder, waves):
    return statistics(*project(encoder, waves))


def references(path):
    with gzip.open(path/"references.jsonl.gz","rt") as stream:
        return [json.loads(line) for line in stream]


def cache(args):
    encoder = acoustic(args.source)
    if not args.preflight:
        args.cache.mkdir(exist_ok=True,parents=True)
    started=monotonic()
    for root in args.roots:
        audio=excerpts(root,"original")
        labels=references(root)
        if len(audio)!=len(labels):
            raise ValueError("Need exactly one transcript per recording")
        print("Recordings",root.name,len(labels),Counter(r[2]for r in labels),flush=True)
        order=np.argsort(list(map(len,audio)),kind="stable")
        if args.preflight:
            order=np.r_[order[:args.batch],order[-args.batch:]]
        frames = None
        if args.frames and not args.preflight:
            lengths = np.asarray(encoder[1].compute_post_cnn_lens_cpu(audio),np.int64)
            offsets = np.r_[0,lengths.cumsum()]
            final = args.cache/(root.name+".frames.npy")
            frames = np.lib.format.open_memmap(final.with_suffix(".partial"),mode="w+",
                                                  dtype="<f2",shape=(int(offsets[-1]),1024))
        features = np.empty((len(order),3072),np.float32)
        for pos in range(0,len(order),args.batch):
            ids=order[pos:pos+args.batch]
            y,n=project(encoder,[audio[i] for i in ids])
            values=statistics(y,n).cpu().numpy()
            if frames is not None:
                packed = y.half().cpu().numpy()
                for i,row in zip(ids,packed,strict=True):
                    frames[offsets[i]:offsets[i+1]] = row[:lengths[i]]
            features[pos:pos+len(ids)]=values
            if pos%4096==0 or pos+len(ids)==len(order):
                print("Projected",root.name,pos+len(ids),len(order),"seconds",round(monotonic()-started,1),
                      "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        if not np.isfinite(features).all():
            raise ValueError("Non-finite acoustic summary")
        if not args.preflight:
            np.save(args.cache/(root.name+".npy"),features[np.argsort(order)])
            if frames is not None:
                frames.flush()
                del frames
                np.save(args.cache/(root.name+".lengths.npy"),lengths)
                final.with_suffix(".partial").replace(final)
                print("Temporal features",root.name,int(offsets[-1]),"frames",final.stat().st_size,flush=True)


def classifier():
    return nn.Sequential(nn.Dropout(.2),nn.Linear(3072,96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,2))


def report(name,labels,logits,cutoff):
    routes=choose(logits,cutoff)
    print(name,"rows other Mandarin English",torch.bincount(3*labels+routes,minlength=9).reshape(3,3).tolist(),
          "cutoff",cutoff.tolist(),flush=True)


def fit(args):
    rows=[]
    features=[]
    for root in args.roots:
        chunk=references(root)
        x=np.load(args.cache/(root.name+".npy"),mmap_mode="r",allow_pickle=False)
        if x.shape!=(len(chunk),3072):
            raise ValueError("Use the frozen features paired with these recordings")
        features.append(x)
        rows.extend(chunk)
    train,cal,reserved=partition(rows,args.seed)
    # Classify accent and language independently of the downstream transcript
    # guard. Mixed speech stays out of this classifier's optimization.
    truth=np.array([language_family(r[2]) if args.family else target(r[2],r[3]) for r in rows])
    if args.family:
        train=train[truth[train]>=0]
        cal=cal[truth[cal]>=0]
    labels=torch.as_tensor(truth.clip(min=0),device="cuda")
    for name,ids in (("train",train),("calibration",cal),("held",reserved)):
        print("Split",name,len(ids),Counter(rows[i][2]for i in ids),
              "classes",torch.bincount(labels[ids],minlength=3).tolist(),flush=True)
    train,cal,reserved=[torch.tensor(k,device="cuda")for k in (train,cal,reserved)]
    a=torch.from_numpy(np.concatenate(features)).cuda()
    center=a[train].mean(0)
    sigma=a[train].std(0).clamp_min(1.e-5)
    a=(a-center)/sigma
    y=gate_targets(labels)
    model=classifier().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.04,fused=True)
    spec=dict(encoder="Qwen3-ASR-0.6B",precision="W8A8",depth=18,window=104,output=1024,
              width=96,roots=[r.name for r in args.roots],seed=args.seed,steps=args.steps,batch=args.batch,
              family=args.family)
    start=monotonic()
    last=3 if args.preflight else args.steps
    for step in range(1,last+1):
        model.train()
        ids=train[torch.randint(len(train),(args.batch,),device="cuda")]
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(model(a[ids]),y[ids].float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%250==0 or step==last:
            print("Fit",step,round(float(loss.detach()),5),"peak GiB",
                  round(torch.cuda.max_memory_allocated()/2**30,2),"time",round(monotonic()-start,1),flush=True)
    model.eval()
    with torch.no_grad():
        logits=model(a[cal])
        # The cutoff comes exclusively from the calibration split. Never route
        # to a specialist if its estimated probability of mismatch exceeds 1/2.
        cutoff=torch.stack([logits[y[cal,j],j].quantile(.01,interpolation="lower")for j in range(2)]).clamp_max(0)
        report("Calibration",labels[cal],logits,cutoff)
        report("Reserved",labels[reserved],model(a[reserved]),cutoff)
    if not args.preflight:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(spec=spec,step=step,center=center,sigma=sigma,params=model.state_dict(),
                        optimizer=opt.state_dict(),threshold=cutoff),args.out)
        print("Saved",args.out,args.out.stat().st_size,flush=True)


@torch.inference_mode()
def score(args):
    state=torch.load(args.out,map_location="cuda",weights_only=True)
    encoder=acoustic(args.source)
    model=classifier().cuda()
    model.load_state_dict(state["params"])
    model.eval()
    for suite in args.suites:
        pool=[]
        for idx,path in recordings(args.panels,suite,args.condition):
            wave=waveform(path)
            for j,w in enumerate(slices(wave,35)):
                pool.append((idx,j,w))
        pool.sort(key=lambda item:len(item[2]))
        scores=[]
        for start in range(0,len(pool),args.batch):
            batch=pool[start:start+args.batch]
            x=summarize(encoder,[w for _,_,w in batch])
            scores.append(model((x-state["center"])/state["sigma"]))
        risk=torch.cat(scores)
        ids,parts,pcm=zip(*pool)
        choice=choose(risk,state["threshold"])
        target = args.panels/args.condition if args.condition else args.panels
        target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/f"{args.out.stem}_{suite}.npz",
                            ids=ids,piece=parts,frames=list(map(len,pcm)),risk=risk.cpu().numpy(),
                            threshold=state["threshold"].cpu().numpy(),routes=choice.cpu().numpy())
        print("Detected",suite,len(pool),torch.bincount(choice,minlength=3).tolist(),flush=True)


if __name__=="__main__":
    main=ArgumentParser(description=__doc__)
    commands=main.add_subparsers(required=True,dest="action")
    for task in (cache,fit,score):
        p=commands.add_parser(task.__name__)
        p.set_defaults(run=task)
        if task==cache:
            p.add_argument("--frames",action="store_true",help="Retain the valid time steps for CTC training")
        if task!=fit:
            p.add_argument("--source",type=Path,required=True)
        if task!=score:
            p.add_argument("--roots",nargs="+",type=Path,required=True)
            p.add_argument("--cache",type=Path,required=True)
            p.add_argument("--preflight",action="store_true")
        if task!=cache:
            p.add_argument("--out",type=Path,required=True)
        if task==fit:
            p.add_argument("--steps",type=int,default=2000)
            p.add_argument("--family",action="store_true",help="Use only language and accent for the acoustic decision")
        if task==score:
            p.add_argument("--condition",choices=CONDITIONS)
            p.add_argument("--panels",type=Path,required=True)
            p.add_argument("--suites",nargs="+",default=["natural","naturalEnglish","dialogue"])
        p.add_argument("--seed",type=int,default=31885)
        p.add_argument("--batch",type=int,default=256 if task==fit else 24)
    args=main.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    args.run(args)
