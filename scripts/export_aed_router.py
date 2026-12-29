#!/usr/bin/env python3
"""Pack a Mandarin/English acoustic classifier or acoustic activity detector.

Usage: python scripts/export_aed_router.py --source FireRedASR2-AED --gate family.pt \
    --vectors step.pt --calibration cal.pt --out speech.syag
       python scripts/export_aed_router.py --source FireRedASR2-AED --activity activity.pt \
    --vectors step.pt --calibration cal.pt --out speech.syav
       python scripts/export_aed_router.py --quick family.pt --out speech.syaf
       python scripts/export_aed_router.py --quick family.pt --script switch.pt --out speech.syat
"""
from argparse import ArgumentParser
from pathlib import Path
import struct

import torch

from export_mobile_aed import SpeechWriter
from songyan_omni.cross_tokenizer import FireRedAcoustics


def _write_probe(dst, state, magic, dim, hidden, outputs, extra=()):
    p = state["params"]
    # The runtime uses a zero decision boundary after calibration on speech.
    tensors = [state["center"], state["sigma"], p["1.weight"], p["1.bias"],
               p["4.weight"], p["4.bias"] - state["threshold"]]
    width = dim * 3
    if ([tuple(t.shape) for t in tensors] != [(width,), (width,), (hidden,width), (hidden,),
                                             (outputs,hidden), (outputs,)]
            or not all(torch.isfinite(t).all() for t in tensors) or not (state["sigma"]>0).all()):
        raise ValueError("Invalid speech classifier or normalization")
    writer = SpeechWriter(dst,{},4)
    for tensor in (*tensors,*extra):
        writer.vector(tensor)
    size = dst.tell()
    dst.seek(0)
    dst.write(struct.pack("<4s3IQ",magic,1,dim,hidden,size))


def write_activity(dst, state):
    _write_probe(dst,state,b"SYAV",1280,48,1)


def script_weights(script):
    params = script["params"]
    cfg = script["spec"]
    if (cfg["kind"],cfg["encoder"],cfg["depth"],cfg["quant"],cfg["width"]) != (
            "script_ctc","Qwen3-ASR-0.6B",18,"W8A8",96):
        raise ValueError("Choose the three-class CTC probe for the W8 speech projection")
    # Fold the affine normalization into the first layer to avoid a full
    # buffer of normalized acoustic frames on the phone.
    down = params["down.weight"]/script["sigma"]
    bias = params["down.bias"]-down@script["center"]
    layers = (down,bias,params["up.weight"],params["up.bias"],script["threshold"])
    if ([tuple(t.shape) for t in layers]!=[(96,1024),(96,),(3,96),(3,),(2,)]
            or not all(torch.isfinite(t).all() for t in layers)):
        raise ValueError("Invalid temporal speech projection")
    return layers


def write_fast_route(dst, state, script=None):
    spec = dict(encoder="Qwen3-ASR-0.6B",precision="W8A8",depth=18,window=104,
                output=1024,width=96,family=True)
    if any(state["spec"].get(k)!=v for k,v in spec.items()):
        raise ValueError("Use a language classifier trained on the packed dictation encoder")
    if script is None:
        _write_probe(dst,state,b"SYAF",1024,96,2)
    else:
        _write_probe(dst,state,b"SYAT",1024,96,2,script_weights(script))


def write_router(dst, state, ctc):
    w = state["weights"]
    tensors = [w["down.weight"], w["down.bias"], w["up.weight"], w["up.bias"], state["threshold"]]
    if ([tuple(t.shape) for t in tensors] != [(64,1280),(64,),(2,64),(2,),(2,)] or
            not all(torch.isfinite(t).all() for t in tensors) or
            tuple(ctc.weight.shape)!=(8667,1280) or ctc.bias is None):
        raise ValueError("Invalid speech classifier or CTC projection")
    writer = SpeechWriter(dst,{},4)
    for tensor in tensors:
        writer.vector(tensor)
    writer.projection(ctc)
    size = dst.tell()
    dst.seek(0)
    dst.write(struct.pack("<4s5IQ",b"SYAG",1,8667,1280,64,4,size))


@torch.no_grad()
def run(args):
    state = torch.load(args.gate or args.activity or args.quick,map_location="cpu",weights_only=True)
    if not args.quick:
        spec = dict(encoder="/".join(args.vectors.parts[-2:]),calibration=args.calibration.name)
        spec.update(dict(source=args.source.name) if args.activity else dict(family=True))
        if state["spec"] != spec:
            raise ValueError("Use a classifier trained with the same acoustic weights")
    tmp = args.out.with_suffix(".partial")
    with tmp.open("wb") as f:
        if args.quick:
            script = torch.load(args.script,map_location="cpu",weights_only=True) if args.script else None
            write_fast_route(f,state,script)
        elif args.activity:
            write_activity(f,state)
        else:
            guide = FireRedAcoustics(args.source,torch.device("cuda"))
            write_router(f,state,guide.model.ctc.ctc_lo)
    tmp.replace(args.out)
    print("Speech classifier",args.out.name,args.out.stat().st_size,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("source","vectors","calibration","out"):
        p.add_argument("--"+k,type=Path,required=k=="out")
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--gate",type=Path)
    choice.add_argument("--activity",type=Path)
    choice.add_argument("--quick",type=Path)
    p.add_argument("--script",type=Path,help="CTC switch detector paired with --quick")
    args=p.parse_args()
    if args.script and not args.quick:
        p.error("--script requires --quick")
    if not args.quick and not (args.source and args.vectors and args.calibration):
        p.error("--gate and --activity need --source, --vectors and --calibration")
    run(args)
