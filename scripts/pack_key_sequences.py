#!/usr/bin/env python3
"""Collect aligned Pinyin and Han characters from the isolated keyboard partition.

Usage: python scripts/pack_key_sequences.py --typing screened --tokenizer pool/tokenizer.json \
    --out keystrokes/training.npz
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from songyan_omni.tokenizer import IME_HZ_ID, IME_PY_ID, VOCAB_SIZE, SongyanUnifiedTokenizer


def aligned(table, ids, readings, glyphs):
    start, size, first, _ = table.T.astype(np.int64)
    n = size-first-1
    # Every retained character has exactly one verified pronunciation. The
    # words before IME_PY are previous context and must never enter the keys.
    marker = start+first-n-2
    take = (n>0) & (marker>=start+2) & (ids[start+first-1]==IME_HZ_ID)
    rows = np.flatnonzero(take & (ids[marker.clip(min=0)]==IME_PY_ID))
    if not len(rows):
        return np.empty((0,2),np.uint16),np.empty(0,np.int64)
    width = n[rows]
    cols = np.arange(width.max())[None,:]
    live = cols < width[:,None]
    clipped = np.minimum(cols,width[:,None]-1)
    phones = readings[ids[marker[rows,None]+1+clipped]]
    text = glyphs[ids[(start+first)[rows,None]+clipped]]
    valid = ((phones!=0) & (text!=0)).all(1)
    keep = live & valid[:,None]
    return np.stack([phones[keep],text[keep]],1),width[valid]


def pack(typing,tokenizer,out):
    group=json.loads((typing/"typing.json").read_text())["groups"]["py"]
    tok=SongyanUnifiedTokenizer.load(tokenizer)
    index=np.memmap(typing/"index.u32",mode="r",dtype="<u4").reshape(-1,4)
    ids=np.memmap(typing/"ids.u16",mode="r",dtype="<u2")
    sounds=sorted(tok.pinyin_to_id)
    chars=sorted(c for c in tok.unicode_char_to_id if "㐀"<=c<="鿿")
    readings=np.zeros(VOCAB_SIZE,np.uint16)
    glyphs=np.zeros_like(readings)
    for i,s in enumerate(sounds,1):
        readings[tok.pinyin_to_id[s]]=i
    for i,c in enumerate(chars,1):
        glyphs[tok.unicode_char_to_id[c]]=i
    rows=np.flatnonzero(index[:,3]==group)
    batches=[]
    for a in range(0,len(rows),65536):
        batches.append(aligned(index[rows[a:a+65536]],ids,readings,glyphs))
    tokens,lens=map(np.concatenate,zip(*batches))
    if not len(lens) or lens.max()>255:
        raise ValueError("Expected aligned keyboard phrases of up to 255 characters")
    out.parent.mkdir(exist_ok=True,parents=True)
    partial=out.with_suffix(".partial")
    with partial.open("wb")as f:
        np.savez_compressed(f,tokens=tokens,lengths=lens.astype(np.uint8),sounds=sounds,chars=chars)
    partial.replace(out)
    print("Keyboard phrases",len(lens),"excluded",len(rows)-len(lens),"characters",len(tokens),
          "inventory",len(chars),len(sounds),"lengths",np.bincount(lens).tolist(),
          "bytes",out.stat().st_size,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("typing","tokenizer","out"):
        p.add_argument("--"+key,type=Path,required=True)
    pack(**vars(p.parse_args()))
