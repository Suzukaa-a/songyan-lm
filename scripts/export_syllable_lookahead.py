#!/usr/bin/env python3
"""Pack the keyboard's two-syllable search prior for the native runtime.

Usage: python scripts/export_syllable_lookahead.py --model futureM --out mobile/keyboard.syla
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct

import numpy as np

from songyan_omni.tokenizer import VOCAB_SIZE


def write_prior(stream, config, table):
    lut, phones, bonus = table["lut"], table["sounds"], table["bonus"]
    count, steps, classes = bonus.shape
    if (lut.shape != (VOCAB_SIZE,) or phones.shape != (count,) or steps != 2 or
            lut.max() >= count or phones.max() >= classes or classes != config["classes"] or
            count > VOCAB_SIZE or not 1 <= classes <= 512 or
            lut.dtype != np.dtype("<u2") or phones.dtype != np.dtype("<u2") or bonus.dtype != np.int8):
        raise ValueError("Use the keyboard projection and table from one training run")
    stream.write(struct.pack("<4s5I104x", b"SYLA", 1, VOCAB_SIZE, config["dim"], count, classes))
    for data in (lut, phones, bonus):
        stream.write(data.tobytes())
        stream.write(bytes((-stream.tell()) % 64))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.model/"config.json").read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial")
    with np.load(args.model/"lookahead.npz", allow_pickle=False) as table, tmp.open("wb") as f:
        write_prior(f, config, table)
    tmp.replace(args.out)
    print("Keyboard", config["dim"], "prior bytes", args.out.stat().st_size)
