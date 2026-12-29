#!/usr/bin/env python3
"""Build an independent Chinese name inventory from structured, public CC0 Wikidata labels.

Usage: python scripts/index_public_spellings.py --tables DIR --lexicon pronunciations/v9_word_py.tsv.gz \
    --out /dev/shm/songyan/names
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from time import monotonic

from songyan_omni.context_words import lexicon

SOURCES = {"labels": "51005b1a1495beae6371838584ad73eaf170ebc9",
           "aliases": "6ac11164399601dc6cc24c39a65d03b90c4dccc7"}
LOCALES = ("zh", "zh-cn", "zh-hans", "zh-hant")
CANDIDATE = re.compile(r"[\u4e00-\u9fff·]{3,13}")
TITLE = re.compile(r"[\u4e00-\u9fff]{3,10}")


def normalize_table():
    from opencc import OpenCC

    converter = OpenCC("t2s")
    table = {ord("·"): None}
    for n in range(0x4e00, 0xa000):
        result = converter.convert(chr(n))
        if len(result) == 1 and ord(result) != n:
            table[n] = ord(result)
    return table


def build(args):
    import pyarrow.parquet as pq

    begin = monotonic()
    readings = lexicon(args.lexicon)
    classes = {k: chr(i+0xe000) for i, k in enumerate(sorted(set(readings.values())))}
    phonetic = {s: classes[value] for s, value in readings.items() if len(s) == 1}
    sound = str.maketrans(phonetic)
    normalized = normalize_table()
    names = Counter()
    counts = {}
    for kind in SOURCES:
        for lang in LOCALES:
            path = args.tables/f"{kind}-{lang}-part-0-of-1.parquet"
            data = pq.ParquetFile(path)
            # Independent language editions are weak evidence for the same name.
            # Repeated names within one edition should only get one vote.
            words = set()
            for batch in data.iter_batches(batch_size=65536, columns=["value"]):
                for value in batch.column(0).to_pylist():
                    if not value or not CANDIDATE.fullmatch(value):
                        continue
                    word = value.translate(normalized)
                    if TITLE.fullmatch(word) and all(c in phonetic for c in word):
                        words.add(word)
            weight = 2 if kind == "labels" else 1
            for word in words:
                names[word] += weight
            counts[path.name] = (data.metadata.num_rows, len(words))
            print("Name source", path.name, *counts[path.name], len(names), round(monotonic()-begin, 1), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    ordered = sorted(((word.translate(sound), word, v) for word, v in names.items()))
    with gzip.open(args.out/"index.tsv.gz", "wt", encoding="utf-8", compresslevel=2) as dst:
        for key, word, votes in ordered:
            dst.write(f"{key}\t{word}\t{votes}\n")
    with (args.out/"phones.json").open("w") as dst:
        json.dump(phonetic, dst)
    info = dict(sources={"https://huggingface.co/datasets/permutans/wikidata-"+k: v for k,v in SOURCES.items()},
                origin="https://www.wikidata.org/wiki/Wikidata:Licensing", license="CC0-1.0", counts=counts)
    (args.out/"source.json").write_text(json.dumps(info, indent=2))
    print("Name inventory", len(names), dict(Counter(map(len, names))),
          (args.out/"index.tsv.gz").stat().st_size, "seconds", round(monotonic()-begin, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("tables", "lexicon", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    build(p.parse_args())

