#!/usr/bin/env python3
"""Benchmark the standalone bilingual speech reader. No reference text enters inference.

Usage: python scripts/eval_standalone_dictation.py --native build --encoder mandarin.syma \
    --decoder speech.sydr --panels development --out results --suites natural naturalEnglish
"""
from argparse import ArgumentParser
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import local
from time import monotonic

import numpy as np

from eval_aed_windows import CONDITIONS, recordings, slices, join, waveform
from eval_native_aed import Automatic


class Dictation:
    def __init__(self, build, decoder, encoder, update=True):
        name = "libsongyan_dictation.dylib" if sys.platform == "darwin" else "libsongyan_dictation.so"
        self.lib = c.CDLL(str((build/name).absolute()))
        self.lib.sym_dictation_open.argtypes = (c.c_char_p, c.c_char_p, c.POINTER(c.c_void_p))
        self.lib.sym_dictation_close.argtypes = (c.c_void_p,)
        self.lib.sym_dictation_close.restype = None
        self.lib.sym_dictation_read.argtypes = (c.c_void_p, c.POINTER(c.c_float), c.c_uint, c.c_int,
                                               c.c_char_p, c.c_size_t, c.POINTER(c.c_int), c.POINTER(c.c_int))
        self.net = c.c_void_p()
        self.update = update
        rc = self.lib.sym_dictation_open(bytes(decoder),bytes(encoder),c.byref(self.net))
        if rc:
            raise ValueError(f"Cannot open paired speech weights: {rc}")

    def close(self):
        self.lib.sym_dictation_close(self.net)

    def __call__(self, samples):
        buf = c.create_string_buffer(65536)
        stop, language = c.c_int(), c.c_int()
        pcm = np.ascontiguousarray(samples,dtype=np.float32)
        rc = self.lib.sym_dictation_read(self.net,pcm.ctypes.data_as(c.POINTER(c.c_float)),len(pcm),
                                          self.update,buf,len(buf),c.byref(stop),c.byref(language))
        if rc < 0:
            raise ValueError(f"Dictation failed for {len(pcm)} samples: {rc}")
        return buf.raw[:rc].decode("utf8"),stop.value,language.value


def run(args):
    state = local()
    handles = []
    def predict(item):
        idx,path = item
        if not hasattr(state,"engine"):
            if args.gate:
                state.engine = Automatic(args.native,args.primary,args.gate,args.decoder,args.encoder,
                                         activity=args.activity)
            else:
                state.engine = Dictation(args.native,args.decoder,args.encoder,not args.plain)
            handles.append(state.engine)
        pcm = waveform(path)
        start = monotonic()
        # Automatic mode can change its mind if a later window switches language.
        rows = [state.engine(pcm)] if args.gate else [state.engine(chunk) for chunk in slices(pcm,args.window)]
        return (idx,len(pcm),join(w for w,_,_ in rows),max(z for _,z,_ in rows),
                sum(k==2 for _,_,k in rows),sum(k==0 for _,_,k in rows),
                len(rows),monotonic()-start)
    suites = {}
    for name in args.suites:
        files = recordings(args.panels,name,args.condition)
        order = np.random.default_rng(71852).permutation(len(files))[:args.limit]
        suites[name] = [files[i]for i in order]
    out = args.out/args.condition if args.condition else args.out
    out.mkdir(exist_ok=True,parents=True)
    started = monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for offset in range(0,max(map(len,suites.values())),args.chunk):
                for name, batch in suites.items():
                    if offset>=len(batch):
                        continue
                    dest = out/f"{name}_{offset:05d}.npz"
                    if dest.exists():
                        continue
                    rows = list(pool.map(predict,batch[offset:offset+args.chunk]))
                    ids,n,words,stops,eng,unused,parts,seconds = zip(*rows,strict=True)
                    tmp = dest.with_suffix(".tmp")
                    with tmp.open("wb")as f:
                        np.savez_compressed(f,ids=ids,sizes=n,words=words,stops=stops,
                                            english=eng,abstain=unused,pieces=parts,wall=seconds,
                                            window=args.window,update=not args.plain,automatic=bool(args.gate))
                    tmp.replace(dest)
                    print("Dictated",name,offset+len(rows),"parts",sum(parts),"English",sum(eng),
                          "unused",sum(unused),"budget",sum(stops),"rtf",round(sum(seconds)*16000/sum(n),3),
                          "elapsed",round(monotonic()-started,2),flush=True)
    finally:
        for net in handles:
            net.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("native","encoder","decoder","panels","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--suites",nargs="+",choices=("natural","naturalEnglish","dialogue","replies"),required=True)
    p.add_argument("--window",type=int,choices=range(6,36),default=35)
    p.add_argument("--chunk",type=int,default=8)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--limit",type=int)
    p.add_argument("--gate",type=Path)
    p.add_argument("--condition",choices=CONDITIONS)
    p.add_argument("--primary",type=Path)
    p.add_argument("--activity",type=Path,help="Use the deployed voice detector with the automatic route")
    p.add_argument("--plain",action="store_true")
    args=p.parse_args()
    if bool(args.gate)!=bool(args.primary) or (args.gate and (args.plain or args.window!=35)):
        p.error("Automatic mode needs both --gate and --primary with the 35 second window")
    if args.activity and not args.gate:
        p.error("The voice detector requires the primary acoustic model")
    run(args)
