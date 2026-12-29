#!/usr/bin/env python3
"""Export optional English dictation with UTF-8 labels and a frozen speech CTC projection.

Usage: python scripts/export_aed_english.py --source FireRedASR2-AED --english english.syen \
    --vocabulary tokenizer_v10.json --out english.syae
The source vocabulary is only used to recover the byte strings of the old ASR rows.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import struct

import numpy as np
import torch

from export_mobile_aed import SpeechWriter
from songyan_omni.cross_tokenizer import FireRedAcoustics


def read_aligned(stream, n):
    block = stream.read(n)
    if len(block)!=n:
        raise ValueError("Incomplete English speech table")
    stream.seek(-n % 64, 1)
    return block


def expand_rows(offsets, ids, pieces):
    if offsets[0] or np.any(offsets[:-1]>offsets[1:]) or offsets[-1]!=len(ids):
        raise ValueError("Invalid offsets in English speech table")
    if np.any(ids>=len(pieces)):
        raise ValueError("Unknown symbol in the converted English speech table")
    out = []
    for i in range(0, len(offsets)-1, 2):
        item = b"".join(pieces[k] for k in ids[offsets[i]:offsets[i+1]])
        initial = b"".join(pieces[k] for k in ids[offsets[i+1]:offsets[i+2]])
        if initial!=item.lstrip(b" "):
            raise ValueError("The selected vocabulary differs from the exported English symbols")
        out.append(item)
    return out


def write_english(writer, old, pieces):
    header = old.read(128)
    if (len(header)!=128 or header[:4]!=b"SYNE" or struct.unpack_from("<I",header,4)[0]!=6
            or struct.unpack_from("<3I",header,88)!=(4,24,768)
            or struct.unpack_from("<Q",header,64)[0]!=Path(old.name).stat().st_size):
        raise ValueError("Expected a complete 24-layer W4 English ASR branch")
    # Skip the old language gate. The new gate reads only speech CTC symbols.
    counts = (2,512,512,512*128,128,5*128,128,128,1,2*128*128,128,128,1)
    old.seek(128+sum((n*4+63)//64*64 for n in counts))
    layout = read_aligned(old, 32)
    n = struct.unpack("<8I",layout)[-1]
    if not 4<=n<=16384:
        raise ValueError("Unexpected English speech alphabet")
    offsets = np.frombuffer(read_aligned(old,(2*n+1)*4),dtype="<u4")
    if int(offsets[-1])>2*n*64:
        raise ValueError("Oversized English emission table")
    ids = np.frombuffer(read_aligned(old,int(offsets[-1])*2),dtype="<u2")
    words = expand_rows(offsets,ids,pieces)
    writer.raw(layout)
    writer.raw(np.cumsum([0,*map(len,words)],dtype="<u4").tobytes())
    writer.raw(b"".join(words))
    shutil.copyfileobj(old,writer.stream,1<<20)
    print("English speech symbols",n,"bytes",sum(map(len,words)),flush=True)


@torch.no_grad()
def run(args):
    pieces = [bytes.fromhex(t) for t in json.loads(args.vocabulary.read_text())["tokens_hex"]]
    guide = FireRedAcoustics(args.source, torch.device("cuda"))
    head = guide.model.ctc.ctc_lo
    if tuple(head.weight.shape)!=(8667,1280) or head.bias is None:
        raise ValueError("The CTC projection does not match the standalone acoustic model")
    tmp = args.out.with_suffix(".partial")
    with args.english.open("rb") as old, tmp.open("wb") as f:
        writer = SpeechWriter(f, {}, 4)
        writer.projection(head)
        write_english(writer,old,pieces)
        size = f.tell()
        f.seek(0)
        f.write(struct.pack("<4s3I",b"SYAE",1,8667,1280))
        f.seek(64)
        f.write(struct.pack("<Q16x3I",size,4,24,768))
    tmp.replace(args.out)
    print("Exported",args.out.name,size,"bytes",flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("source","english","vocabulary","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(p.parse_args())
