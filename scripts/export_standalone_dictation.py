#!/usr/bin/env python3
"""Materialize the independent speech model's emission alphabet in the decoder.

Usage: python scripts/export_standalone_dictation.py --reader mandarin.symr \
    --encoder mandarin.syma --labels tokenizer.json --out dictation
    python scripts/export_standalone_dictation.py --compact-from dictation/speech.sydr \
    --calibration calibratedReader --out dictation4
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import struct

import numpy as np


def read(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("Truncated dictation alphabet")
    stream.seek(-count % 64, 1)
    return data


def write(stream, data):
    stream.write(data)
    stream.write(bytes(-len(data) % 64))


def emissions(offsets, ids, labels):
    if (offsets[0] or offsets[32] or len(ids) != offsets[-1] or
            np.any(offsets[:-1] > offsets[1:]) or np.any(ids >= len(labels))):
        raise ValueError("Invalid dictation label offsets")
    words = [b"".join(labels[k] for k in ids[a:b])for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
    # Byte fragments may span multiple emissions; keep them intact until the transcript ends.
    if len(set(words[32:])) != len(words)-32 or b"" in words[32:]:
        raise ValueError("The dictation alphabet does not match the exported speech labels")
    return words


def compact_matrix(src, out, path, rows, cols):
    import torch

    old = np.frombuffer(read(src,rows*cols),np.int8).reshape(rows,cols)
    gain = np.frombuffer(read(src,rows*4),"<f4")
    codes, scales = torch.load(path,weights_only=True,map_location="cpu")
    if (codes.shape != (rows,cols//2) or scales.shape != (rows,cols//32)
            or codes.dtype != torch.uint8 or scales.dtype != torch.float16):
        raise ValueError(f"Expected a calibrated W4G32 matrix for {path}")
    # The calibration directory and the decoder may be from different
    # backbones. Compare their projections before keeping a fitted adapter.
    q = codes.numpy().reshape(rows,-1,16)
    levels = np.concatenate([q&15,q>>4],axis=-1).astype(np.float32)-8
    reference = old*gain[:,None]
    delta = (levels*scales.numpy()[:,:,None]).reshape(rows,cols)-reference
    relative = np.sqrt(np.sum(delta**2)/np.sum(reference**2))
    if not relative < .35:
        raise ValueError(f"Calibration weights do not match {path.name} ({relative:.3f})")
    write(out,codes.numpy().tobytes())
    write(out,scales.numpy().astype("<f2",copy=False).tobytes())
    return relative


def compact(decoder, calibration, destination):
    """Keep the original speech labels, W8 tied embeddings and long-form adapter."""
    destination.mkdir(parents=True,exist_ok=True)
    target = destination/"speech.sydr"
    partial = target.with_suffix(".partial")
    if target.resolve() == decoder.resolve():
        raise ValueError("Use a separate output directory for the 4-bit decoder")
    errors = []
    with decoder.open("rb") as src,partial.open("wb") as out:
        header = bytearray(read(src,128))
        magic,version,total,d,depth,q,k,u = struct.unpack_from("<4s7I",header)
        if ((magic,version,d,depth,q,k,u)!=(b"SYDR",2,1024,28,16,8,3072)
                or not 32768<=total<=131072 or struct.unpack_from("<I",header,88)[0]!=8
                or struct.unpack_from("<Q",header,64)[0]!=decoder.stat().st_size):
            raise ValueError("Select a standalone W8 speech decoder")
        out.write(header)
        write(out,read(src,4))
        offsets = read(src,(total+1)*4)
        size = struct.unpack_from("<I",offsets,4*total)[0]
        if size>total*128:
            raise ValueError("Invalid speech piece lengths")
        write(out,offsets)
        write(out,read(src,size))
        for n in (total*d,total*4,d*4):
            write(out,read(src,n))
        for i in range(depth):
            def replace(name,rows,cols):
                path = calibration/"matrices"/f"decoder.layers.{i}.{name}.pt"
                errors.append(compact_matrix(src,out,path,rows,cols))
            for n in (d,128,128):
                write(out,read(src,n*4))
            for key,rows in (("q",q),("k",k),("v",k)):
                replace(f"self_attn.{key}_proj",rows*128,d)
            replace("self_attn.o_proj",d,q*128)
            write(out,read(src,d*4))
            replace("mlp.gate_proj",u,d)
            replace("mlp.up_proj",u,d)
            replace("mlp.down_proj",d,u)
        shutil.copyfileobj(src,out,1<<20)
        final = out.tell()
        out.seek(64)
        out.write(struct.pack("<Q",final))
        out.seek(88)
        out.write(struct.pack("<I",4))
    partial.replace(target)
    print("W4G32 dictation",len(errors),"matrices, relative RMS median/max",
          np.round(np.quantile(errors,[.5,1]),4),"bytes",final,"saved",decoder.stat().st_size-final,flush=True)


def run(args):
    labels = [bytes.fromhex(s) for s in json.loads(args.labels.read_text())["tokens_hex"]]
    with args.encoder.open("rb") as f:
        audio = read(f,128)
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out/"speech.sydr.partial"
    with args.reader.open("rb") as src, tmp.open("wb") as out:
        header = bytearray(read(src,128))
        magic, version, total, width, depth = struct.unpack_from("<4s4I",header)
        if (magic != b"SYNR" or version != 2 or not 32768 <= total <= 131072 or
                width != 1024 or depth != 28 or audio[:4] != b"SYNA" or header[72:88] != audio[72:88] or
                struct.unpack_from("<Q", header, 64)[0] != args.reader.stat().st_size or
                struct.unpack_from("<Q", audio, 64)[0] != args.encoder.stat().st_size):
            raise ValueError("Expected matching long-form speech weights")
        rows, = struct.unpack_from("<I",read(src,24),16)
        if rows != 32768 or rows >= total:
            raise ValueError("Expected separate Mandarin and extended English emissions")
        offsets = np.frombuffer(read(src,(total+1)*4),dtype="<u4")
        if offsets[-1] > total*32:
            raise ValueError("Oversized dictation label table")
        ids = np.frombuffer(read(src,int(offsets[-1])*2),dtype="<u2")
        words = emissions(offsets,ids,labels)
        header[:4] = b"SYDR"
        out.write(header)
        write(out,struct.pack("<I",rows))
        write(out,np.cumsum([0,*map(len,words)],dtype="<u4").tobytes())
        write(out,b"".join(words))
        shutil.copyfileobj(src,out,1<<20)
        size = out.tell()
        out.seek(64)
        out.write(struct.pack("<Q",size))
    tmp.replace(args.out/"speech.sydr")
    print("Dictation",total,"labels","decoder",size,"encoder",args.encoder.stat().st_size,
          "bytes",flush=True)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--reader",type=Path)
    source.add_argument("--compact-from",type=Path)
    for key in ("encoder","labels","calibration"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.compact_from:
        if not args.calibration:
            p.error("Supply the matching speech projection directory with --calibration")
        compact(args.compact_from,args.calibration,args.out)
    else:
        if not args.encoder or not args.labels:
            p.error("Supply --encoder and --labels to convert the older format")
        run(args)
