#!/usr/bin/env python3
"""Measure the effect of local spelling changes against screened training transcripts.

Build the shared library with -DSONGYAN_SPELLING_TRAINING=ON. Then run
python scripts/collect_spelling_choices.py --library build/libsongyan_mobile.so --model mobile \
    --packed packed/shards.json --eligible eligible.jsonl.gz --out paired.npz [--turns short.jsonl.gz]
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import json
from pathlib import Path
from threading import local
from time import monotonic

import numpy as np

from eval_mobile_runtime import Session
from select_training_speech import selected_ids
from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.unified_batches import bucket, read_record
from train_mandarin_reader import packed_recordings, spoken_turns


def compare(session, signal):
    waveform = np.ascontiguousarray(signal, np.float32)
    tokens = np.empty((2, 64), np.uint32)
    counts = np.empty(2, np.uint32)
    features = np.empty((64, 57), np.float32)
    f32 = c.POINTER(c.c_float)
    u32 = c.POINTER(c.c_uint32)
    collect = session.api.sym_training_spellings
    collect.argtypes = (c.c_void_p, f32, c.c_uint32, u32, u32, f32)
    n = collect(session.ctx, waveform.ctypes.data_as(f32), len(waveform),
                tokens.ctypes.data_as(u32), counts.ctypes.data_as(u32), features.ctypes.data_as(f32))
    if not 0 <= n <= 64 or max(counts) > 64 or not np.isfinite(features[:n]).all():
        raise ValueError(f"Invalid native spelling comparison ({n})")
    left, right = [session.decode(row[:m].tolist()) if m else "" for row, m in zip(tokens, counts)]
    if [len(left), len(right)] != counts.tolist():
        raise ValueError("A spelling segment must consist of individual Han characters")
    return left, right, features[:n]


def edit_counts(text, left, right, parts):
    reference = tokenize_for_mer(text, lang="cmn")

    def errors(value):
        return distance(reference, tokenize_for_mer(value, lang="cmn"))

    result = np.empty((len(parts), 4), np.int16)
    if len(parts):
        result[:, :3] = len(reference), errors(left), errors(right)
        for i, (a, b, x, y) in enumerate(parts):
            result[i, 3] = errors(left[:a]+right[x:y]+left[b:])
    return result


def run(args):
    start = monotonic()
    data = packed_recordings(args.packed.parent, json.loads(args.packed.read_text()), selected_ids(args.eligible))
    if args.turns:
        data = spoken_turns(data, args.turns)
    selected = [pair for seconds, [pair] in data
                if seconds < 8 and bucket(pair[1]) in ("cmn", "regional_cmn", "csw")]
    order = np.random.default_rng(args.seed).permutation(len(selected))[:args.limit]
    selected = [selected[i] for i in order]
    print("Speech", len(selected), Counter(bucket(row) for _, row in selected), flush=True)
    tls = local()
    sessions = []

    def prepare():
        m = args.model
        s = Session(args.library, m/"keyboard.sym", 1024)
        sessions.append(s)
        s.attach(m/"audio.syma")
        s.attach_mandarin(m)
        s.attach_mandarin_gate(m/"mandarin.syrg")
        s.attach_english(m/"english.syen")
        tls.session = s

    def one(pair):
        root, row = pair
        a, b, features = compare(tls.session, read_record(root, row))
        costs = edit_counts(row["text"], a, b, features[:, :4].astype(int))
        return row["source"], features[:, 4:].copy(), costs

    args.out.parent.mkdir(exist_ok=True, parents=True)
    partial = args.out.with_suffix(".partial")
    columns = {"ids": np.empty(0, int), "row": np.empty(0, int), "source": np.empty(0, str),
               "x": np.empty((0, 53), np.float32), "cost": np.empty((0, 4), np.int16)}
    if args.out.exists():
        with np.load(args.out, allow_pickle=False) as prev:
            columns = {k: prev[k] for k in columns}
        if not np.array_equal(columns["ids"], order[:len(columns["ids"])]):
            raise ValueError("Use the original training split and sampling order to resume")
    try:
        with ThreadPoolExecutor(args.workers, initializer=prepare) as executor:
            for base in range(len(columns["ids"]), len(selected), 256):
                part = selected[base:base+256]
                sources, x, costs = zip(*executor.map(one, part))
                ids = order[base:base+len(part)]
                batch = dict(ids=ids, row=np.repeat(ids, list(map(len, x))), source=sources,
                             x=np.vstack(x), cost=np.vstack(costs))
                columns = {k: np.concatenate((before, batch[k])) for k, before in columns.items()}
                with partial.open("wb") as f:
                    np.savez_compressed(f, **columns)
                partial.replace(args.out)
                gains = columns["cost"][:, 1] - columns["cost"][:, 3]
                print("Compared", len(columns["ids"]), len(selected), "changes", len(gains),
                      "helpful", int((gains > 0).sum()), "harmful", int((gains < 0).sum()),
                      "seconds", round(monotonic()-start, 2), flush=True)
    finally:
        for s in sessions:
            s.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("packed", "eligible", "model", "library", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--turns", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=22013)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
