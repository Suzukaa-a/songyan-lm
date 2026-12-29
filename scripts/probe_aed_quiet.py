#!/usr/bin/env python3
"""Calibrate a conservative speech detector on paired training-room recordings.

Usage: python scripts/probe_aed_quiet.py fit --source FireRedASR2-AED --calibration cal.pt \
    --vectors step_001000.pt --out activity.pt --train review --extension mix --noise roomBank \
    --vehicle gaps pairs --transit training_scenes
       python scripts/probe_aed_quiet.py score --source FireRedASR2-AED --calibration cal.pt \
    --vectors step_001000.pt --out activity.pt --root car --conditions original close
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare_commute_audio import excerpts, levels, transit_recordings
from train_aed_presence import encoded
from train_mobile_aed_qat import Recordings, microphone_pairs
from songyan_omni.acoustic_channel import MobileChannel
from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide


def field_excerpt(bank, count, rng):
    x = np.asarray(bank.ambient[rng.integers(len(bank.ambient))],np.float32)
    start = rng.integers(len(x))
    return x[(np.arange(count)+start)%len(x)]


def ambient(bank, count, rng):
    mode = rng.integers(8)
    if mode < 5:
        return field_excerpt(bank, count, rng)
    # Stationary sensor noise and low-frequency motor harmonics complement
    # field recordings without using any evaluation waveforms.
    x = rng.standard_normal(count,dtype=np.float32)
    if mode==6:
        hz = np.fft.rfftfreq(count,1./16000)
        tilt = np.sqrt(1+(hz/rng.uniform(20.,1400.))**2)
        x = np.fft.irfft(np.fft.rfft(x)/tilt,n=count).astype(np.float32)
    if mode==7:
        t = np.arange(count,dtype=np.float32)*(2*np.pi/16000.)
        freq = rng.uniform(42.,900.)
        for h in range(1,6):
            x += np.sin(t*(freq*h)+rng.uniform(-np.pi,np.pi))*rng.uniform(.2,5.)/h
    return x


def pairs(corpus, indices, bank, seed, held=False, *, field_only=False):
    rng = np.random.default_rng(seed)
    rows = []
    for i in indices:
        x = np.asarray(corpus.pcm[i],np.float32)
        voice = x[:min(len(x),160000)]
        if rng.random() < .45:
            # A brief answer can occur anywhere inside a long recording.
            span = min(len(x),int(rng.integers(4000,18001)))
            t = int(np.square(x[:len(x)//320*320].reshape(-1,320)).sum(1).argmax())*320
            left = min(max(0,t-span//2),len(x)-span)
            voice = x[left:left+span]
        n = len(voice)+int(rng.integers(0,48001))
        pos = int(rng.integers(0,n-len(voice)+1))
        clean = np.zeros(n,np.float32)
        clean[pos:pos+len(voice)] = voice
        noise = field_excerpt(bank,n,rng) if field_only else ambient(bank,n,rng)
        level = rng.uniform(-60.,-14.)
        if field_only or rng.random()<.80:
            noisy = bank.mix(clean,rng,competing=False,snr_db=float(rng.uniform(-3,18)),other=noise,
                             wet=float(rng.uniform(.15,.95)))
        else:
            noisy = clean
        rows.append((levels(noisy,level),1))
        quiet = not field_only and rng.random()<.12
        rows.append((levels(noise,rng.uniform(-87,-60) if quiet else level),0))
        if field_only:
            continue
        if held or rng.random()<.25:
            rows.append((levels(voice,rng.uniform(-60.,-12.)),1))
    return rows


def transit_pairs(root, corpus, ids, rooms, seed):
    # Bystanders may be audible. Compare each scene to the same scene with
    # foreground speech, at the same level, to avoid learning a scene blacklist.
    return pairs(corpus, ids, MobileChannel(rooms, transit_recordings(root), []), seed, field_only=True)


def statistics(memory, lengths):
    x = memory.float()
    valid = torch.arange(x.shape[1],device=x.device)[None,:] < lengths[:,None]
    frames = lengths[:,None].float()
    x = x.masked_fill(~valid[:,:,None],0)
    mean = x.sum(1)/frames
    scale = (x.square().sum(1)/frames-mean.square()).clamp_min(0).sqrt()
    movement = ((x[:,1:]-x[:,:-1]).abs()*valid[:,1:,None]).sum(1)/(frames-1).clamp_min(1)
    return torch.cat((mean,scale,movement),1)


def probe(width):
    return nn.Sequential(nn.Dropout(.25),nn.Linear(width,48),nn.SiLU(),nn.Dropout(.2),nn.Linear(48,1))


def vehicle_pairs(gaps, speech, rng):
    import soundfile as sf

    meta = json.loads((gaps/"training.json").read_text())
    raw, rate = sf.read(gaps/"background.flac", dtype="float32")
    if (meta["split"] != "train" or meta["channel"] != "DX01C01" or rate != 16000
            or meta["samples"] != 32000 or raw.shape != (len(meta["spans"])*32000,)):
        raise ValueError("Use the training gaps from the distant microphone")
    groups = [s for s, _ in meta["spans"]]
    ids = rng.permutation(sorted(set(groups)))
    held = set(ids[:len(ids)//5])
    records, pairs = microphone_pairs(speech)
    # Keep the same physical channel on both sides. A headset recording
    # would let the detector learn microphone identity instead of activity.
    positives = [[], []]
    for (_, key, _, _), turn in zip(records, pairs, strict=True):
        if 32000 <= len(turn) <= 160000:
            positives[int(key.split(":")[2] in held)].append(turn)
    splits = [[], []]
    for session, clip in zip(groups, raw.reshape(-1, 32000), strict=True):
        splits[int(session in held)].append((clip, 0))
    for split, voices in zip(splits, positives, strict=True):
        take = rng.permutation(len(voices))[:len(split)]
        split.extend((voices[i].read()[:, 1].copy(), 1) for i in take)
        print("Vehicle", len(split)-len(take), "gaps", len(take), "utterances", flush=True)
    return splits


def fit(args, guide, spec):
    corpus = Recordings(args.train, args.extension, args.supplement)
    bank = MobileChannel.load(args.noise,"train")
    rng = np.random.default_rng(args.seed)
    def partition(items):
        ids = rng.permutation(len(items))
        cut = len(ids)*4//5
        return [items[i]for i in ids[:cut]], [items[i]for i in ids[cut:]]
    a,b = partition(bank.ambient)
    r,s = partition(bank.rooms)
    ids = rng.choice(corpus.train,size=min(args.examples,len(corpus.train)),replace=False)
    started = monotonic()
    def extract(rows):
        signals,labels=[],[]
        for j,(x,n,y) in enumerate(encoded(guide,rows,args.batch)):
            signals.append(statistics(x,n))
            labels.extend(y)
            if j%100==0:
                print("Encoded",len(labels),len(rows),round(monotonic()-started,1),flush=True)
        return torch.cat(signals),torch.tensor(labels,device=guide.device,dtype=torch.float32)
    train_rows = pairs(corpus,ids,MobileChannel(r,a,[]),args.seed)
    valid_rows = pairs(corpus,corpus.held,MobileChannel(s,b,[]),args.seed+1,True)
    if args.vehicle:
        fit_car, valid_car = vehicle_pairs(*args.vehicle, rng)
        train_rows.extend(fit_car)
        valid_rows.extend(valid_car)
    if args.transit:
        field = transit_pairs(args.transit, corpus, ids[::3], r, args.seed+2)
        train_rows.extend(field)
        print("Transit foreground and background pairs",len(field)//2,flush=True)
    training,truth = extract(train_rows)
    dev,reference = extract(valid_rows)
    positive = reference.bool()
    center = training.mean(0)
    sigma = training.std(0).clamp_min(1.e-4)
    training = (training-center)/sigma
    dev = (dev-center)/sigma
    model = probe(training.size(1)).to(guide.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.03)
    for epoch in range(1,13):
        model.train()
        for take in torch.randperm(len(training),device=guide.device).split(256):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(training[take]).flatten(),truth[take])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            values = model(dev).flatten()
            threshold = torch.amin(values[positive])
            print("Held",epoch,"positive",int(positive.sum()),"accepted background",
                  int(((values>=threshold)&~positive).sum()),int((~positive).sum()),
                  "minimum speech logit",round(float(threshold),4),flush=True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    torch.save(dict(spec=spec,center=center,sigma=sigma,params=model.state_dict(),
                    threshold=float(threshold),examples=len(ids),seed=args.seed,
                    train=args.train.name, extension=args.extension.name, noise=args.noise.name,
                    vehicle=[p.name for p in args.vehicle] if args.vehicle else None,
                    transit=args.transit.name if args.transit else None,
                    supplement=args.supplement.name if args.supplement else None), args.out)
    print("Saved",args.out,args.out.stat().st_size,flush=True)


@torch.no_grad()
def score(args, guide, spec):
    state = torch.load(args.out,map_location=guide.device,weights_only=True)
    if state["spec"]!=spec:
        raise ValueError("Use the same acoustic model for the detector and the speech decoder")
    model=probe(len(state["center"])).to(guide.device)
    model.load_state_dict(state["params"])
    model.eval()
    for name in args.conditions:
        signals=excerpts(args.root,name)
        result=np.empty(len(signals),np.float32)
        for x,n,take in encoded(guide,list(zip(signals,range(len(signals)))),args.batch):
            features=(statistics(x,n)-state["center"])/state["sigma"]
            result[list(take)]=model(features).flatten().cpu().numpy()-state["threshold"]
        np.save(args.root/f"{args.out.stem}_{name}.npy",result)
        print("Measured",args.root.name,name,len(result),"rejected",sum(result<0),flush=True)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    guide=AedGuide(args.source,torch.device("cuda"))
    quantize_aed(guide.model,calibration=args.calibration)
    restore_aed_vectors(guide.model,args.vectors,args.calibration)
    enable_aed_activation8(guide.model)
    spec=dict(source=args.source.name,encoder="/".join(args.vectors.parts[-2:]),calibration=args.calibration.name)
    (fit if args.command=="fit"else score)(args,guide,spec)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(required=True,dest="command")
    for name in ("fit","score"):
        task=cmd.add_parser(name)
        for key in ("source","vectors","calibration","out"):
            task.add_argument("--"+key,type=Path,required=True)
        task.add_argument("--batch",type=int,default=24)
        task.add_argument("--seed",type=int,default=12038)
        if name=="fit":
            for key in ("train","extension","noise"):
                task.add_argument("--"+key,type=Path,required=True)
            task.add_argument("--supplement", type=Path, help="Same extra speech split as acoustic training")
            task.add_argument("--vehicle", type=Path, nargs=2, metavar=("GAPS", "SPEECH"),
                              help="Training gaps and screened real microphone pairs")
            task.add_argument("--transit", type=Path,
                              help="DEMAND training channels TBUS.wav, PSTATION.wav and PCAFETER.wav")
            task.add_argument("--examples",type=int,default=4800)
        else:
            task.add_argument("--root",type=Path,required=True)
            task.add_argument("--conditions",nargs="+",required=True)
    run(p.parse_args())

