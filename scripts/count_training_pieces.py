#!/usr/bin/env python3
"""Count supervised text pieces using the active keyboard table, excluding all key sequences.

Usage: python scripts/count_training_pieces.py --typing typing_fixed --source artifacts/v10/tokenizer_v10.json \
    --tokenizer pool/tokenizer.json --out spoken_counts.npy
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from songyan_omni.tokenizer import SongyanUnifiedTokenizer, VOCAB_SIZE


def setup(directory, original, active):
    global ids, index, source, target
    ids = np.memmap(directory / "ids.u16", dtype="<u2", mode="r")
    index = np.memmap(directory / "index.u32", dtype="<u4", mode="r").reshape(-1, 4)
    source = SongyanUnifiedTokenizer.load(original)
    target = SongyanUnifiedTokenizer.load(active)


def count(start, size):
    values = []
    for offset, n, begin, _ in index[start:start+size].tolist():
        text = source.decode(ids[offset+begin:offset+n].tolist())
        values.extend(target.encode(text))
    return np.bincount(values, minlength=VOCAB_SIZE)


def run(opt):
    start = monotonic()
    n = (opt.typing/"index.u32").stat().st_size//16
    total = np.zeros(VOCAB_SIZE, np.int64)
    with ProcessPoolExecutor(max_workers=opt.workers, mp_context=mp.get_context("fork"),
                             initializer=setup, initargs=(opt.typing, opt.source, opt.tokenizer)) as pool:
        step = 32000
        for i, freq in enumerate(pool.map(count, range(0, n, step), repeat(step)), 1):
            total += freq
            if not i % 50:
                print("Sequences", i*step, "elapsed",round(monotonic()-start),flush=True)
    tok = SongyanUnifiedTokenizer.load(opt.tokenizer)
    print("Text-only ASCII in use", int((total[sorted(tok.text_only_ascii)]>0).sum()), len(tok.text_only_ascii))
    np.save(opt.out, total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("typing", "source", "tokenizer", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    run(p.parse_args())
