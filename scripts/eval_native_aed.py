#!/usr/bin/env python3
"""Replay actual packed mobile AED weights on a fixed panel of raw 16 kHz PCM.

Usage: python scripts/eval_native_aed.py --root car --native build --weights phone.syad \
    --beam 1 --conditions original close --limit 24 --label Packed
       python scripts/eval_native_aed.py --root car --native build --weights phone.syad \
    --beam 3 --conditions original close --activity voice.syav --label AutomaticM \
    --auto voice.syat speech.sydr mandarin.syma
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from pathlib import Path
import sys
from threading import local
from time import monotonic

import numpy as np

Reader = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(c.c_float), c.c_uint)


class Native:
    def __init__(self, build, weights, beam, window=35, english=None, reader_bits=None, activity=None):
        name = "libsongyan_speech.dylib" if sys.platform == "darwin" else "libsongyan_speech.so"
        lib = c.CDLL(str((build/name if build.is_dir() else build).absolute()))
        lib.sym_aed_open.argtypes = (c.c_char_p, c.POINTER(c.c_void_p))
        lib.sym_aed_close.argtypes = (c.c_void_p,)
        lib.sym_aed_close.restype = None
        lib.sym_aed_attach_english.argtypes = (c.c_void_p, c.c_char_p)
        lib.sym_aed_transcribe_routed.argtypes = (c.c_void_p, c.POINTER(c.c_float), c.c_uint, c.c_uint,
                                                 c.c_uint, c.c_char_p, c.c_size_t, c.POINTER(c.c_int),
                                                 c.POINTER(c.c_uint))
        self.reader_bits = reader_bits
        if reader_bits:
            lib.sym_aed_transcribe_reader.argtypes = (c.c_void_p, Reader, c.c_void_p, c.c_uint,
                                                     c.c_uint, c.c_uint, c.c_uint, c.c_char_p,
                                                     c.c_size_t, c.POINTER(c.c_int), c.POINTER(c.c_uint))
        self.weights = c.c_void_p()
        rc = lib.sym_aed_open(bytes(weights), c.byref(self.weights))
        if rc:
            raise ValueError(f"Cannot open {weights}: {rc}")
        if activity:
            lib.sym_aed_attach_activity.argtypes = (c.c_void_p, c.c_char_p)
            rc = lib.sym_aed_attach_activity(self.weights, bytes(activity))
            if rc:
                lib.sym_aed_close(self.weights)
                raise ValueError(f"Cannot open {activity}: {rc}")
        if english:
            rc = lib.sym_aed_attach_english(self.weights, bytes(english))
            if rc:
                lib.sym_aed_close(self.weights)
                raise ValueError(f"Cannot open {english}: {rc}")
        self.lib = lib
        self.beam = beam
        self.window = window

    def close(self):
        self.lib.sym_aed_close(self.weights)

    def __call__(self, pcm):
        return self.routed(pcm)[:3]

    def routed(self, pcm):
        buf = c.create_string_buffer(65536)
        stop = c.c_int()
        english = c.c_uint()
        x = np.ascontiguousarray(pcm,dtype=np.float32)
        start = monotonic()
        if self.reader_bits:
            offset = 0
            @Reader
            def read(ctx, dst, count):
                nonlocal offset
                if offset+count > len(x):
                    return -1
                c.memmove(dst, x.ctypes.data+offset*x.itemsize, count*x.itemsize)
                offset += count
                return 0
            n = self.lib.sym_aed_transcribe_reader(self.weights,read,None,len(x),self.beam,
                                                 self.window,self.reader_bits,buf,len(buf),c.byref(stop),
                                                 c.byref(english))
            if n >= 0 and offset != len(x):
                raise ValueError("Decoder stopped before the end of the recording")
        else:
            n = self.lib.sym_aed_transcribe_routed(self.weights,x.ctypes.data_as(c.POINTER(c.c_float)),
                                                 len(x),self.beam,self.window,buf,len(buf),c.byref(stop),
                                                 c.byref(english))
        if n < 0:
            raise ValueError(f"Cannot transcribe {len(x)} samples: {n}")
        return buf.raw[:n].decode("utf-8"), stop.value, monotonic()-start, english.value


class Automatic:
    """Keep one mutable recording context per worker."""
    def __init__(self,build,primary,gate,decoder,encoder,beam=3,activity=None):
        self.primary = Native(build,primary,beam,activity=activity)
        self.lib = lib = self.primary.lib
        lib.sym_speech_router_open.argtypes = (c.c_char_p,c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p))
        lib.sym_speech_router_close.argtypes = (c.c_void_p,)
        lib.sym_speech_router_close.restype = None
        lib.sym_aed_transcribe_auto.argtypes = (c.c_void_p,c.c_void_p,c.POINTER(c.c_float),c.c_uint,
                                                c.c_uint,c.c_char_p,c.c_size_t,c.POINTER(c.c_int),
                                                c.POINTER(c.c_int))
        self.router = c.c_void_p()
        rc = lib.sym_speech_router_open(bytes(gate),bytes(decoder),bytes(encoder),c.byref(self.router))
        if rc:
            self.primary.close()
            raise ValueError(f"Cannot open the speech selector and its recognizer: {rc}")

    def close(self):
        self.lib.sym_speech_router_close(self.router)
        self.primary.close()

    def __call__(self,samples):
        buf = c.create_string_buffer(65536)
        stop, language = c.c_int(),c.c_int()
        pcm = np.ascontiguousarray(samples,dtype=np.float32)
        size = self.lib.sym_aed_transcribe_auto(self.primary.weights,self.router,
                  pcm.ctypes.data_as(c.POINTER(c.c_float)),len(pcm),self.primary.beam,buf,len(buf),
                  c.byref(stop),c.byref(language))
        if size < 0:
            raise ValueError(f"Recognition failed for {len(pcm)} samples: {size}")
        return buf.raw[:size].decode("utf8"),stop.value,language.value


def recordings(args):
    if args.long_over or args.selected:
        import json
        import soundfile as sf
        if args.selected:
            files = {i: (name,n) for i,(name,_,n) in enumerate(json.loads((args.root/"selected.json").read_text()))}
        else:
            samples = json.loads((args.root/"sizes.json").read_text())
            files = {int(i): (f"clip_{int(i):05d}.wav",n) for i,n in samples.items() if n > args.long_over*16000}

        def read(i):
            name, size = files[i]
            wave, rate = sf.read(args.root/name,dtype="float32")
            if wave.ndim != 1 or rate != 16000 or len(wave) != size:
                raise ValueError("Expected original mono 16 kHz recording")
            return wave
        return sorted(files), {"original": read}
    from prepare_commute_audio import excerpts

    signals = {c: excerpts(args.root, c) for c in args.conditions}
    total = len(next(iter(signals.values())))
    return np.arange(total), {k: v.__getitem__ for k,v in signals.items()}


def run(args):
    rows, signals = recordings(args)
    ids = np.random.default_rng(71852).permutation(rows)[:args.limit]
    state = local()
    engines = []

    def decode(wave):
        if not hasattr(state, "engine"):
            if args.auto:
                state.engine = Automatic(args.native, args.weights, *args.auto, args.beam, args.activity)
            else:
                state.engine = Native(args.native, args.weights, args.beam, args.window,
                                      args.english, args.reader_bits, args.activity)
            engines.append(state.engine)
        if not args.auto:
            return state.engine.routed(wave)
        tick = monotonic()
        text, stop, language = state.engine(wave)
        return text, stop, monotonic()-tick, int(language == 2)

    print("Opened",args.weights,args.weights.stat().st_size,"beam",args.beam,"rows",len(ids),flush=True)
    start = monotonic()
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for offset in range(args.first_chunk*args.chunk,len(ids),args.chunk):
                part = ids[offset:offset+args.chunk]
                for cond, waves in signals.items():
                    path = args.root/f"{args.label}_{cond}_{offset:05d}.npz"
                    if path.exists():
                        with np.load(path,allow_pickle=False) as loaded:
                            if (not np.array_equal(loaded["ids"],part) or int(loaded["beam"]) != args.beam
                                    or int(loaded.get("window",35)) != args.window
                                    or int(loaded.get("reader_bits",0)) != (args.reader_bits or 0)
                                    or bool(loaded.get("routed",False)) != bool(args.english)
                                    or bool(loaded.get("automatic",False)) != bool(args.auto)
                                    or bool(loaded.get("activity",False)) != bool(args.activity)):
                                raise ValueError("Changed search or panel order")
                        continue
                    batch = [waves(i) for i in part]
                    texts, stops, seconds, english = zip(*pool.map(decode,batch))
                    sizes = np.array(list(map(len,batch)))
                    tmp = path.with_suffix(".partial")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f,ids=part,sizes=sizes,words=texts,stops=stops,
                                            english=english,routed=bool(args.english),seconds=seconds,beam=args.beam,
                                            window=args.window,reader_bits=args.reader_bits or 0,
                                            automatic=bool(args.auto),activity=bool(args.activity))
                    tmp.replace(path)
                    print("Packed",cond,offset+len(part),"wall",round(monotonic()-start,2),
                          "rtf",round(sum(seconds)*16000/sizes.sum(),3),
                          "empty",sum(not t for t in texts),"budget",sum(stops),
                          "english",sum(english),flush=True)
    finally:
        for engine in engines:
            engine.close()


if __name__=="__main__":
    p = ArgumentParser()
    for k in ("root","native","weights"):
        p.add_argument("--"+k, type=Path, required=True)
    panel = p.add_mutually_exclusive_group(required=True)
    panel.add_argument("--conditions", nargs="+")
    panel.add_argument("--selected", action="store_true", help="Read original WAVs listed in selected.json")
    p.add_argument("--english", type=Path, help="Attach a standalone English speech package")
    p.add_argument("--auto", type=Path, nargs=3, metavar=("GATE", "DECODER", "ENCODER"),
                   help="Use the full M speech router and both speech decoders")
    p.add_argument("--activity", type=Path, help="Suppress background-only windows with a trained detector")
    panel.add_argument("--long-over", type=float, help="Read original indexed WAVs longer than this many seconds")
    p.add_argument("--beam", type=int, choices=(1,2,3,4), default=1)
    p.add_argument("--window", type=int, default=35)
    p.add_argument("--reader-bits", type=int, choices=(4,8), help="Read sequentially with a bounded float buffer")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--chunk", type=int, default=24)
    p.add_argument("--first-chunk", type=int, default=0,
                   help="Skip complete chunks of the same seeded order when splitting a long evaluation")
    p.add_argument("--limit", type=int)
    p.add_argument("--label", required=True)
    options = p.parse_args()
    if options.first_chunk < 0 or options.chunk < 1:
        p.error("Use a non-negative first chunk and a positive chunk size")
    if options.auto and (options.window != 35 or options.reader_bits or options.english):
        p.error("Automatic routing requires a 35-second window and its own speech specialists")
    run(options)
