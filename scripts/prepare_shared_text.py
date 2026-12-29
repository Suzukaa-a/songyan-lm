#!/usr/bin/env python3
"""Re-encode the selected training rows once for both sizes of the keyboard.

Usage: python scripts/prepare_shared_text.py --typing typing_fixed --accepted accepted.npz \
    --original artifacts/v10/tokenizer_v10.json --tokenizer pool/tokenizer.json --out shared_text
"""
from argparse import ArgumentParser
from collections import Counter
import gc
import json
import multiprocessing as mp
from pathlib import Path
import struct
from time import monotonic

import numpy as np

from songyan_omni.tokenizer import BOS_ID, EOS_ID, UNK_ID, SongyanUnifiedTokenizer
from songyan_omni.unified_batches import recode_example


def convert(block):
    start, stop = block
    output, index, stats = bytearray(), bytearray(), Counter()
    for offset, n, boundary, group in table[accepted[start:stop]].tolist():
        old = ids[offset:offset+n].tolist()
        new, first = recode_example(old, boundary, source, tokenizer)
        if new[0] != BOS_ID or new[-1] != EOS_ID or UNK_ID in new or len(new) > 192:
            stats["excluded"] += 1
            continue
        # Check a sample of the actual character strings rather than trusting
        # that both tokenizers assigned the same number of pieces to a label.
        if not stats[group] and source.decode(old[boundary:]) != tokenizer.decode(new[first:]):
            raise ValueError("Possible loss of text at a supervision boundary")
        index.extend(struct.pack("<IIII", len(output)//2, len(new), first, group))
        output.extend(np.asarray(new, dtype="<u2").tobytes())
        stats[group] += 1
    return output, index, stats


def prepare(args):
    global table, accepted, ids, source, tokenizer
    source = SongyanUnifiedTokenizer.load(args.original)
    tokenizer = SongyanUnifiedTokenizer.load(args.tokenizer)
    table = np.memmap(args.typing/"index.u32", dtype="<u4", mode="r").reshape(-1, 4)
    ids = np.memmap(args.typing/"ids.u16", dtype="<u2", mode="r")
    with np.load(args.accepted) as data:
        if tuple(map(int, data["size"])) != (len(table), len(ids)):
            raise ValueError("Select training rows from this corpus")
        accepted = np.cumsum(data["deltas"], dtype=np.int64)
    if not len(accepted) or accepted[0] < 0 or accepted[-1] >= len(table) or not np.all(accepted[1:] > accepted[:-1]):
        raise ValueError("Invalid training selection")
    groups = json.loads((args.typing/"typing.json").read_text())["groups"]
    counts = Counter()
    blocks = [(start, min(start+8192, len(accepted))) for start in range(0, len(accepted), 8192)]
    gc.collect()
    gc.freeze()
    args.out.mkdir(parents=True)
    start = monotonic()
    print("Retokenizing", len(accepted), len(blocks), flush=True)
    with (mp.get_context("fork").Pool(args.workers) as workers,
          (args.out/"index.u32").open("wb") as index, (args.out/"ids.u16").open("wb") as stream):
        for i, (payload, entries, stats) in enumerate(workers.imap(convert, blocks)):
            rows = np.frombuffer(entries, dtype="<u4").reshape(-1, 4)
            rows[:, 0] += stream.tell()//2
            index.write(entries)
            stream.write(payload)
            counts.update(stats)
            if i % 100 == 0:
                print("Batches", i+1, len(blocks), round(monotonic()-start, 1), flush=True)
    results = dict(groups=groups, counts={k:counts[v] for k,v in groups.items()}, excluded=counts["excluded"])
    (args.out/"typing.json").write_text(json.dumps(results, indent=2))
    print("Prepared training text", results, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("typing", "accepted", "original", "tokenizer", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    prepare(parser.parse_args())
