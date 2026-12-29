#!/usr/bin/env python3
"""Build a read-only word index for full pinyin, Xiaohe and optional nine-key input.

Usage: PYTHONPATH=src python scripts/export_spelling.py --lexicon FILE.tsv.gz --out FILE
"""
import argparse
from array import array
import gzip
from pathlib import Path
import struct
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from songyan_omni.key_layouts import syllable_to_flypy
from songyan_omni.tokenizer import MANDARIN_SYLLABLES_413


def write_trie(items, out, first=ord("a")):
    """Store siblings together. The next record supplies the end of both ranges."""
    items.sort()
    nodes, payload = array("I"), array("I")
    current = [(0, len(items), 0)]
    depth = 0
    while current:
        following = []
        next_id = len(nodes)//2 + len(current)
        for start, stop, code in current:
            nodes.extend((code << 27 | (next_id+len(following)), len(payload)))
            while start < stop and len(items[start][0]) == depth:
                payload.append(items[start][1])
                start += 1
            while start < stop:
                ch = items[start][0][depth]
                end = start+1
                while end < stop and items[end][0][depth] == ch:
                    end += 1
                following.append((start, end, ch-first))
                start = end
        depth += 1
        current = following
    count = len(nodes)//2
    if count >= (1 << 27):
        raise ValueError("Too many prefixes for this index")
    nodes.extend((count, len(payload)))
    for block in (nodes, payload):
        if sys.byteorder != "little":
            block.byteswap()
        block.tofile(out)
    return count, len(payload)


def export(lexicon, destination, *, nine=False):
    fly = {s: syllable_to_flypy(s) for s in MANDARIN_SYLLABLES_413}
    blob = bytearray()
    groups = ([], [])
    if nine:
        from songyan_omni.keystrokes import TO_NINE
        digits = []
    opener = gzip.open if lexicon.suffix == ".gz" else open
    with opener(lexicon, "rt", encoding="utf-8") as source:
        for line in source:
            word, pronunciation, weight = line.rstrip().split("\t")[:3]
            score = float(weight)
            if len(word) > 2 and score < -14.5:
                continue
            syllables = pronunciation.split()
            if not word or len(syllables) != len(word) or any(s not in fly for s in syllables):
                continue
            codes = "".join(syllables), "".join(fly[s] for s in syllables)
            if any(not (k.isascii() and k.isalpha() and k.islower()) for k in codes):
                continue
            for group, code in zip(groups, codes, strict=True):
                group.append((code.encode(), len(blob)))
            if nine:
                digits.append((codes[0].translate(TO_NINE).encode(), len(blob)))
            raw = word.encode("utf-8")
            blob.extend(struct.pack("<fB", score, len(raw)))
            blob.extend(raw)
    destination.parent.mkdir(exist_ok=True, parents=True)
    temp = destination.with_suffix(".partial")
    with temp.open("wb") as out:
        out.write(bytes(128))
        full = write_trie(groups[0], out)
        groups[0].clear()
        double = write_trie(groups[1], out)
        groups[1].clear()
        numeric = write_trie(digits, out, ord("2")) if nine else (0, 0)
        out.write(blob)
        size = out.tell()
        out.seek(0)
        out.write(struct.pack("<4s9I", b"SYKL", 2 if nine else 1, size, *full, *double, len(blob), *numeric))
    temp.replace(destination)
    print("Entries", full[1], "prefixes", full[0], double[0], numeric[0], "bytes", size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lexicon", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nine", action="store_true", help="Include a numeric index over the same word records")
    args = parser.parse_args()
    export(args.lexicon, args.out, nine=args.nine)
