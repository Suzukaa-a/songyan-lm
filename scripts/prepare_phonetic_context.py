#!/usr/bin/env python3
"""Build a cloze corpus from isolated transcripts, without reading any test recordings.

Usage: PYTHONPATH=src python scripts/prepare_phonetic_context.py --training FILE.jsonl.gz \
    --validation FILE.jsonl --tokenizer FILE --lexicon FILE --labels FILE --out DIR
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np

from songyan_omni.acoustic_vocabulary import source_pieces, readout_rows
from songyan_omni.ctc_equivalence import spoken_word_starts
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, BOS_ID, EOS_ID

BUCKETS = ("cmn", "csw", "regional_cmn", "yue", "en")


def groups(tok, labels, lexicon):
    # Single readings make the set conservative. Multi-character words need not
    # appear in the dictionary for their spelling to compete.
    from songyan_omni.context_words import lexicon as readings
    pron = readings(lexicon)
    result = np.zeros(tok.vocab_size, dtype=np.uint16)
    for _, idx in readout_rows(tok, source_pieces(labels)):
        word = tok.id_to_bytes[idx].decode(errors="ignore")
        if re.fullmatch(r"[\u3400-\u9fff]", word):
            result[idx] = tok.pinyin_to_id.get(pron.get(word, ""), 0)
        elif re.fullmatch(" ?[a-z]+", word):
            # English stems and word-initial pieces have different continuation rules.
            result[idx] = 1 + int(word.startswith(" "))
    return result


def text_tokens(tok, text):
    s = spoken_word_starts(text.lower())
    return tok.encode(s)


def prepare(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    group = groups(tok, json.loads(args.labels.read_text()), args.lexicon)
    print("Available alternatives", len(np.unique(group))-1, int((group>2).sum()), int(((group>0)&(group<=2)).sum()))
    args.out.mkdir(parents=True, exist_ok=True)
    counts, sizes = Counter(), Counter()
    files = {name: (args.out/f"{name}.u16").open("wb") for name in (*BUCKETS, "validation")}
    try:
        def add(key, text):
            ids = text_tokens(tok, text)
            limit = args.length-2
            for begin in range(0,len(ids),limit):
                part = ids[begin:begin+limit]
                if len(part)<3:
                    continue
                row = np.zeros(args.length, dtype="<u2")
                row[:len(part)+2] = [BOS_ID, *part, EOS_ID]
                files[key].write(row.tobytes())
                counts[key] += 1
                sizes[key] += len(part)
        for row in map(json.loads, args.validation.open()):
            add("validation", row["text"])
        with gzip.open(args.training, "rt") as src:
            for i,(key,text) in enumerate(map(json.loads,src)):
                add(key, text)
                if i%100000==0:
                    print("Encoded",i,flush=True)
    finally:
        for f in files.values():
            f.close()
    np.save(args.out/"group.npy", group)
    (args.out/"info.json").write_text(json.dumps(dict(length=args.length, rows=counts, tokens=sizes)))
    print("Rows",counts,"tokens",sizes)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("training","validation","tokenizer","lexicon","labels","out"):
        p.add_argument("--"+field,required=True,type=Path)
    p.add_argument("--length",type=int,default=64)
    prepare(p.parse_args())
