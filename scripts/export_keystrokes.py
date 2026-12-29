#!/usr/bin/env python3
"""Pack the independent Pinyin, Xiaohe and nine-key encoder for native typing.

Usage: python scripts/export_keystrokes.py --checkpoint step_048000.pt --out typing.syke
"""
from argparse import ArgumentParser
from pathlib import Path
import struct

import numpy as np
import torch

from export_mobile import Writer
from songyan_omni.keystrokes import DILATIONS, LAYOUTS, KeyEncoder


@torch.no_grad()
def write_encoder(stream,state):
    cfg=state["spec"]
    chars=cfg["chars"]
    if (cfg["width"]!=192 or cfg["layouts"]!=LAYOUTS or cfg["distances"]!=DILATIONS
            or cfg["classification"]!="last_key" or not chars or len(set(chars))!=len(chars)
            or any(not "㐀"<=c<="鿿" for c in chars)):
        raise ValueError("Expected the three-layout 192-wide key encoder and its Han inventory")
    net=KeyEncoder(len(chars))
    net.load_state_dict(state["model"])
    if not all(torch.isfinite(t).all() for t in net.parameters()):
        raise ValueError("Non-finite keyboard parameters")
    lut=np.zeros(0xa000-0x3400,dtype="<u2")
    for i,c in enumerate(chars,1):
        lut[ord(c)-0x3400]=i
    w=Writer(stream,{},8)
    w.raw(lut.tobytes())
    w.array(net.letters.weight)
    for b in net.blocks:
        w.array(b.norm.weight)
        w.matrix(b.mix.weight)
        w.array(b.ff_norm.weight)
        w.matrix(b.expand.weight)
        w.matrix(b.reduce.weight)
    w.array(net.norm.weight)
    w.matrix(net.classifier.weight)
    w.array(net.classifier.bias)
    size=stream.tell()
    stream.seek(0)
    stream.write(struct.pack("<4s5IQ",b"SYKE",1,cfg["width"],len(DILATIONS),len(chars),8,size))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    partial=args.out.with_suffix(".partial")
    with partial.open("wb")as f:
        write_encoder(f,state)
    partial.replace(args.out)
    print("Keyboard",state["step"],args.out,args.out.stat().st_size)
