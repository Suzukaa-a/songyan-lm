#!/usr/bin/env python3
"""Match two real uses of tone-identical hanzi with the same previous or next character.

Usage: python scripts/prepare_competing_readings.py --contexts paired/contexts.npz --out paired/rivals.npy
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def contextual_rivals(words, edges, readings, *, seed=9713):
    indices = edges[:, 0]
    table = words.ravel()
    rng = np.random.default_rng(seed)
    output = []
    for side in (-1, 1):
        # A rival must already occur in this bigram in a different training sentence.
        # Exclude identical trigrams, which can also be valid alternative spellings.
        order = np.lexsort((table[indices], table[indices+side], readings))
        ordered = indices[order]
        code = readings[order]
        new = ((np.diff(code) != 0) | (np.diff(table[ordered+side]) != 0))
        spellings = new | (np.diff(table[ordered]) != 0)
        ranges = np.r_[0, np.flatnonzero(new)+1, len(order)]
        blocks = np.r_[0, np.flatnonzero(spellings)+1, len(order)]
        sizes = np.diff(ranges)
        group = np.repeat(ranges[:-1], sizes)
        lengths = np.diff(blocks)
        offset = np.repeat(blocks[:-1], lengths)
        width = np.repeat(lengths, lengths)
        room = np.repeat(sizes, sizes)-width
        draw = group+(rng.random(len(order))*room).astype(int)
        draw += (draw >= offset)*width
        usable = room > 0
        a, b = ordered[usable], ordered[draw[usable]]
        keep = (a//words.shape[1] != b//words.shape[1]) & (table[a-side] != table[b-side])
        # The objective uses both directions. Retain an unordered pair only once.
        output.append(np.sort(np.column_stack([a[keep], b[keep]]), axis=1))
    rivals = np.concatenate(output).astype('<i4', copy=False)
    _, keep = np.unique(rivals.view('<u8').ravel(), return_index=True)
    return rivals[keep]


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=9713)
    options = p.parse_args()
    with np.load(options.contexts) as src:
        words, edges = src["words"], src["edges"]
        rivals = contextual_rivals(words, edges, src["readings"], seed=options.seed)
    print("Pairs", len(edges), "with a shared neighbor", len(rivals),
          "distinct glyphs", len(np.unique(words.ravel()[rivals])), flush=True)
    np.save(options.out, rivals, allow_pickle=False)
