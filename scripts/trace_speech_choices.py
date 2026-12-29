#!/usr/bin/env python3
"""Record candidates from an offline mobile build, without reference transcripts.

Usage: cmake -S runtime -B tracing -DSONGYAN_SPELLING_TRAINING=ON -DCMAKE_BUILD_TYPE=Release
       cmake --build tracing --target songyan_mobile_shared
       python scripts/trace_speech_choices.py --root panel --native tracing --model mobile \
           --conditions original metro5opus12 --label M
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import gzip
import json
from pathlib import Path
import struct
from threading import local
from time import monotonic

import numpy as np

from eval_commute_audio import load_mobile
from prepare_commute_audio import excerpts

Observer = c.CFUNCTYPE(None, c.c_int, c.c_uint32, c.c_void_p, c.c_size_t, c.c_float)


class Trace:
    def __init__(self, native, model):
        self.session = load_mobile(native, model)
        listen = self.session.api.sym_training_observe
        listen.argtypes = (c.c_void_p, Observer)
        listen.restype = None
        self.callback = Observer(self.record)
        listen(self.session.ctx, self.callback)

    def record(self, kind, index, pointer, size, value):
        data = c.string_at(pointer, size)
        if kind == 7:
            self.row["edits"].append((*struct.unpack("=4I", data), int(value)))
            return
        text = data.decode("utf-8", errors="replace")
        if kind in (1, 2):
            blocks = self.row["beam"]
            if index == len(blocks):
                blocks.append([])
            blocks[index].append([text, int(kind == 1), round(value, 4)])
        else:
            self.row[("draft", "reader", "left", "right")[kind-3]] = text

    def run(self, item):
        i, x = item
        self.row = {"index": int(i), "samples": len(x), "beam": [], "edits": []}
        text, stop, en = self.session.transcribe_routed(x, limit=1024)
        self.row.update(text=text, stop=stop, english=en)
        return self.row


def trace(args):
    start = monotonic()
    signals = {name: excerpts(args.root, name) for name in args.conditions}
    n = len(next(iter(signals.values())))
    order = np.random.default_rng(71852).permutation(n)[:args.limit]
    thread = local()
    sessions = []

    def run(item):
        if not hasattr(thread, "tracer"):
            thread.tracer = Trace(args.native, args.model)
            sessions.append(thread.tracer.session)
        return thread.tracer.run(item)

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for offset in range(0, len(order), 96):
                ids = order[offset:offset+96]
                for name, audio in signals.items():
                    dest = args.root/f"{args.label}_choices_{name}_{offset:05d}.json.gz"
                    if dest.exists():
                        with gzip.open(dest, "rt") as f:
                            if [r["index"] for r in json.load(f)] != ids.tolist():
                                raise ValueError("Changed recording order")
                        continue
                    rows = list(pool.map(run, [(i, audio[i]) for i in ids]))
                    tmp = dest.with_suffix(".partial")
                    with gzip.open(tmp, "wt", encoding="utf-8") as f:
                        json.dump(rows, f, ensure_ascii=False, separators=(",", ":"))
                    tmp.replace(dest)
                    print("Traced", args.label, name, offset+len(ids), "beam", sum(bool(r["beam"]) for r in rows),
                          "edits", sum(len(r["edits"]) for r in rows), "seconds", round(monotonic()-start, 1),
                          flush=True)
    finally:
        for session in sessions:
            session.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--conditions", required=True, nargs="+")
    p.add_argument("--native", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    trace(p.parse_args())
