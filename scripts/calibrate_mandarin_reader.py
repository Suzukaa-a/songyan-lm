#!/usr/bin/env python3
"""Calibrate the Mandarin emission matrices on published training speech.

Usage: PYTHONPATH=src:scripts:../songyan-asr/src python scripts/calibrate_mandarin_reader.py \
    --source DIR --pool pool --aishell readAishell --thchs readTsinghua --articles articleSpeech \
    --speech variedRouteSpeech --rows longRecordings/long_route_rows.jsonl.gz --out readProjection
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import islice
import gzip
import json
from pathlib import Path
import random
from time import monotonic

import torch
from torch import nn

from speech_training_audio import SOURCES, permitted, utterance
from songyan_omni.acoustic_quant import calibrated_group32, pack_group32
from songyan_omni.aligned import NativeTranscriptControl,speech_answer
from songyan_omni.mandarin import load_reader, source_bytes, mandarin_units
from songyan_omni.tokenizer import BYTE_OFFSET, VOCAB_SIZE, SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import bucket


def inventory(args):
    tokenizer = NativeTranscriptControl(args.source).source
    freq = Counter()
    for directory in (args.aishell,args.thchs,args.articles,args.speech):
        with (directory/"train.jsonl").open() as f:
            texts = (r["text"].replace(" ","") for r in map(json.loads,f)
                     if bucket(r) in ("cmn","regional_cmn") and permitted(r))
            while batch := list(islice(texts,1024)):
                for ids in tokenizer(batch,add_special_tokens=False).input_ids:
                    freq.update(ids)
    switches = None
    if args.switches:
        switches = Counter()
        for directory in (args.articles,args.speech,*args.switches):
            with (directory/"train.jsonl").open() as f:
                texts = (r["text"] for r in map(json.loads,f) if bucket(r)=="csw" and permitted(r))
                while batch := list(islice(texts,1024)):
                    for ids in tokenizer(batch,add_special_tokens=False).input_ids:
                        switches.update(ids)
    units = mandarin_units(source_bytes(args.source),freq,args.classes,
                           switches=switches,switch_weight=args.switch_weight)
    if switches:
        print("Switch coverage",switches.total(),round(sum(switches[k] for k in units)/switches.total(),7),flush=True)
    share = sum(freq[k] for k in units)/freq.total()
    print("Mandarin coverage",len(units),freq.total(),round(share,7),flush=True)
    return units


def selected(args):
    # Long readings refer to the original speaker-disjoint selection. Keep
    # a separate training sample for the rare acoustic transitions in articles.
    with (args.aishell/"train.jsonl").open() as f:
        aishell = list(map(json.loads,f))
    if not all(r["source"]==SOURCES["aishell1"] and permitted(r) for r in aishell):
        raise ValueError("Expected the screened original AISHELL-1 training set")
    groups = defaultdict(list)
    with gzip.open(args.rows,"rt") as f:
        for _,source,indices in map(json.loads,f):
            if source!="aishell":
                continue
            clips = [(args.aishell,aishell[i]) for i in indices]
            if len({r["speaker"] for _,r in clips})!=1:
                raise ValueError("Reading speakers differ")
            groups["aishell"].append(clips)
    for name,path,expected in (("article",args.articles,"google/fleurs:cmn_hans_cn/train"),
                               ("thchs",args.thchs,SOURCES["thchs30"])):
        with (path/"train.jsonl").open() as f:
            for r in map(json.loads,f):
                if bucket(r)!="cmn":
                    continue
                if r["source"]!=expected or not permitted(r):
                    raise ValueError("Expected original Mandarin training labels")
                groups[name].append([(path,r)])
    print("Reader training", {k:len(v) for k,v in groups.items()},flush=True)
    return groups


def speech_inputs(net,mel,waves,texts):
    features,lengths = net.features(waves,mel)
    answers = [speech_answer(net.tok,"cmn",t) for t in texts]
    x,indices,labels = net.audio_inputs(features,lengths,[""]*len(lengths),answers)
    return x,indices,labels


def projections(net):
    return {k:op for k,op in net.named_modules() if k.startswith(("encoder.layers.","decoder.layers."))
            and isinstance(op,nn.Linear)}


@torch.no_grad()
def calibrate(net,mel,args,groups):
    layers = projections(net)
    moments = {op:torch.zeros((op.in_features,op.in_features),device="cuda") for op in layers.values()}

    def observe(op,inputs):
        x = inputs[0]
        live = torch.arange(x.shape[1],device=x.device)[None,:]<lengths[:,None]
        active = (x*live.unsqueeze(-1)).flatten(0,1).float()
        moments[op].addmm_(active.T,active)

    handles = [op.register_forward_pre_hook(observe) for op in layers.values()]
    rng = random.Random(args.seed)
    seen = Counter()
    try:
        for i in range(args.batches):
            group = ("aishell","article","aishell","thchs")[i%4]
            sample = rng.sample(groups[group],args.batch)
            waves,texts = zip(*(utterance(clips) for clips in sample),strict=True)
            lengths = torch.tensor(mel.compute_post_cnn_lens_cpu(waves),device="cuda")
            x,ids,_ = speech_inputs(net,mel,waves,texts)
            # The last supervised row is the final live input in each sequence.
            lengths = torch.zeros(len(waves),device="cuda",dtype=torch.long)
            lengths.scatter_reduce_(0,ids//x.size(1),ids%x.size(1)+1,reduce="amax")
            net.decoder(inputs_embeds=x,use_cache=False)
            seen[group] += len(waves)
    finally:
        for handle in handles:
            handle.remove()
    print("Held calibration readings",dict(seen),flush=True)
    return moments


@torch.no_grad()
def pack(net,moments,directory):
    batches = defaultdict(list)
    for key,op in projections(net).items():
        batches[op.weight.shape].append((key,op))
    directory.mkdir(exist_ok=True,parents=True)
    for shape,group in batches.items():
        for start in range(0,len(group),32):
            names,ops = zip(*group[start:start+32],strict=True)
            gram = torch.stack([moments.pop(op) for op in ops])
            w = torch.stack([op.weight for op in ops]).float()
            codes,scales = calibrated_group32(w,gram)
            data = pack_group32(codes).cpu()
            for name,row,scale in zip(names,data,scales.cpu(),strict=True):
                torch.save((row.contiguous().clone(),scale.contiguous().clone()),directory/(name+".pt"))
        print("Calibrated speech matrices",tuple(shape),len(group),flush=True)


def dequant(codes,scales):
    q = codes.unflatten(1,(-1,16))
    signed = torch.cat((q&15,q>>4),2).float()-8.
    return (signed*scales.float().unsqueeze(-1)).flatten(1)


@torch.no_grad()
def prepared(net,checkpoint,*,encoder_bits=4,decoder_bits=4):
    from songyan_omni.mobile_qat import row8

    for key,layer in projections(net).items():
        if (encoder_bits if key.startswith("encoder.") else decoder_bits) == 8:
            layer.weight.copy_(row8(layer.weight))
            continue
        data,scale = torch.load(checkpoint/"matrices"/(key+".pt"),map_location="cpu",weights_only=True)
        layer.weight.copy_(dequant(data.to(layer.weight.device),scale.to(layer.weight.device)))
    # Both the decoder lookup and the projection use the same 8-bit rows.
    for part in (net.embed,net.encoder.subsampler.conv2,net.encoder.subsampler.conv3,
                 net.encoder.subsampler.out_proj,net.encoder.proj1,net.encoder.proj2):
        w = part.weight.float().flatten(1)
        d = w.abs().amax(-1,keepdim=True).clamp_min(1.e-8)/127
        part.weight.copy_(((w/d).round()*d).view_as(part.weight))


def run(args):
    t0 = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.36)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(exist_ok=True,parents=True)
    units = inventory(args)
    config = dict(vars(args),units=units)
    (args.out/"recipe.json").write_text(json.dumps(config,default=str))
    keyboard = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    net = load_reader(args.source,units,keyboard).cuda().bfloat16()
    groups = selected(args)
    mel = MelExtractor(torch.device("cuda"))
    stats = calibrate(net,mel,args,groups)
    pack(net,stats,args.out/"matrices")
    prepared(net,args.out)
    print("Ready",len(units),"peak GiB",round(torch.cuda.max_memory_allocated()/2**30,3),
          "seconds",round(monotonic()-t0,2),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("source","pool","aishell","thchs","articles","speech","rows","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--switches",type=Path,nargs="+")
    p.add_argument("--switch-weight",type=float,default=.3)
    p.add_argument("--classes",type=int,default=VOCAB_SIZE-BYTE_OFFSET)
    p.add_argument("--seed",type=int,default=23425)
    p.add_argument("--batches",type=int,default=72)
    p.add_argument("--batch",type=int,default=12)
    run(p.parse_args())
