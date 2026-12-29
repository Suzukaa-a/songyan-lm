#!/usr/bin/env python3
"""Keep selected projections at W8 in a pair of calibrated W4G32 dictation files.

Example: python scripts/export_mixed_dictation.py --base original --compact recovered \
    --keep keep.json --out mixed
The keep file lists projection names, e.g. ["encoder.16.v", "decoder.23.k"].
Use the same list during scale training. Both inputs retain the W8 vocabulary.
"""
import argparse
from contextlib import contextmanager
import json
import mmap
from pathlib import Path
import struct


def padded(n):
    return (n + 63) & ~63


@contextmanager
def mapped(path):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        yield data


def projections(data, kind):
    """Yield the fixed bytes before each projection, its dimensions and its calibration key."""
    if kind == b"SYNA":
        # Mel bank, analysis window, three convolution stages and the subsampling projection.
        gap = sum(padded(n*4) for n in (128*201, 400, 480*9, 480))
        for rows, cols in ((480, 480*9), (480, 480*9), (896, 480*16)):
            gap += padded(rows*cols) + padded(rows*4)
            if rows == 480:
                gap += padded(rows*4)
        for layer in range(18):
            for key, rows, cols in (("q",896,896), ("k",896,896), ("v",896,896), ("out",896,896),
                                    ("fc1",3584,896), ("fc2",896,3584)):
                if key in ("q", "fc1"):
                    gap += 2*896*4
                yield gap, rows, cols, f"encoder.{layer}.{key}"
                gap = rows*4
    else:
        total = struct.unpack_from("<I",data,8)[0]
        size = struct.unpack_from("<I",data,128+64+4*total)[0]
        gap = 64 + padded(4*(total+1)) + padded(size) + padded(total*1024) + padded(4*total) + 4096
        for layer in range(28):
            for key, rows, cols in (("q",2048,1024), ("k",1024,1024), ("v",1024,1024), ("o",1024,2048),
                                    ("gate",3072,1024), ("up",3072,1024), ("down",1024,3072)):
                if key == "q":
                    gap += (1024+128+128)*4
                if key == "gate":
                    gap += 1024*4
                yield gap, rows, cols, f"decoder.{layer}.{key}"
                gap = 0


def header(src, kind, width):
    h = bytearray(src[:128])
    if len(h) != 128 or struct.unpack_from("<Q",h,64)[0] != len(src):
        raise ValueError("Truncated dictation weights")
    magic, version, total, d, depth, q, k, ff = struct.unpack_from("<4s7I",h)
    if ((magic,version,d,depth,q,k,ff) != (kind,2,1024,28,16,8,3072) or not 32768 <= total <= 131072
            or struct.unpack_from("<3I",h,88) != (width,18,896)):
        raise ValueError(f"Expected standalone {kind.decode()} W{width}")
    struct.pack_into("<Q",h,64,0)
    struct.pack_into("<I",h,88,0)
    return h


def combine(original, compact, dst, kind, keep):
    h = header(original,kind,8)
    if h != header(compact,kind,4):
        raise ValueError("Use two exports from the same speech model")
    blocks = list(projections(original,kind))
    widths = bytes(8 if name in keep else 4 for *_, name in blocks)
    dst.write(h)
    dst.write(widths.ljust(padded(len(widths)),b"\0"))
    p8 = p4 = 128
    for width,(gap,rows,cols,_) in zip(widths,blocks,strict=True):
        dst.write(memoryview(compact)[p4:p4+gap])
        p8 += gap
        p4 += gap
        n8 = padded(rows*cols) + padded(4*rows)
        n4 = padded(rows*cols//2) + padded(rows*cols//16)
        if width == 8:
            dst.write(memoryview(original)[p8:p8+n8])
        else:
            dst.write(memoryview(compact)[p4:p4+n4])
        p8 += n8
        p4 += n4
    if p8 > len(original) or len(original)-p8 != len(compact)-p4:
        raise ValueError("Mismatched dictation layout")
    dst.write(memoryview(compact)[p4:])
    size = dst.tell()
    dst.seek(64)
    dst.write(struct.pack("<Q",size))
    dst.seek(size)
    print(kind.decode(),widths.count(8),"W8,",widths.count(4),"W4,",size,"bytes")
    return h[72:88], {name for *_,name in blocks}


def export(base, compact, keep, out):
    out.mkdir(parents=True, exist_ok=True)
    known = set()
    staged = []
    pair = None
    for filename,kind in (("mandarin.syma",b"SYNA"), ("speech.sydr",b"SYDR")):
        target = out/filename
        if target.exists():
            raise FileExistsError("Choose an empty output directory")
        tmp = target.with_suffix(target.suffix+".partial")
        with mapped(base/filename) as full, mapped(compact/filename) as low, tmp.open("wb") as dst:
            identifier, names = combine(full,low,dst,kind,keep)
        if pair is not None and pair != identifier:
            raise ValueError("These audio and text weights belong to different dictation models")
        pair = identifier
        known.update(names)
        staged.append((tmp,target))
    if keep-known:
        raise ValueError(f"Unknown projection names: {sorted(keep-known)}")
    for tmp,target in staged:
        tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base","compact","keep","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    export(args.base,args.compact,set(json.loads(args.keep.read_text())),args.out)
