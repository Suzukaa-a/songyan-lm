#!/usr/bin/env python3
"""Extend keyboard supervision with spoken Mandarin, literal English and mixed keystrokes.

Usage: PYTHONPATH=src python scripts/extend_unified_typing.py --typing typing_clean \
       --speech corpus_full_hy4 --english voice_public/transcript/en --golden ../golden_eval_v10 \
       --lexicons . --tokenizer tokenizer_v10.json --out typing_extended
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import random
import re
import shutil
import struct

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from songyan_omni.key_layouts import syllable_to_flypy
from prepare_common_voice import candidate, transcripts
from prepare_unified_speech import isolate
from prepare_unified_typing import corrupt, DROP
from songyan_omni.data_utils import VerifiedPhoneticViterbi
from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.tokenizer import EOS_ID, SongyanUnifiedTokenizer
from songyan_omni.unified_batches import keyboard_prompt, LAYOUT_TOKEN

PART = re.compile(r"[\u4e00-\u9fff]+|[a-zA-Z]+")
PHRASE = re.compile(r"[\u4e00-\u9fffa-zA-Z ]+")


def english_texts(directory, held):
    forbidden = set()
    for split in ("dev", "test"):
        for row in transcripts(directory / (split + ".tsv")):
            forbidden.add(row["path"])
            held.add(normalize_for_isolation(row["sentence"]))
    for row in transcripts(directory / "train.tsv"):
        if row["path"] in forbidden:
            continue
        text = candidate(row, "en")
        if not text or not 12 <= len(text) <= 160:
            continue
        key = normalize_for_isolation(text)
        if key in held:
            continue
        held.add(key)
        yield "en", text


def mixed_spans(text):
    for m in PHRASE.finditer(text):
        target = m[0].strip()
        if not 5 <= len(target) <= 38:
            continue
        units = PART.findall(target)
        if sum(len(p) for p in units if not p.isascii()) < 3:
            continue
        if any(p.isascii() and 2 <= len(p) <= 18 for p in units):
            yield target


def encode_keys(target, lex, fly_map, layout):
    # English words in both layouts come directly from the user's key sequence.
    keys = []
    for unit in PART.findall(target):
        if unit.isascii():
            keys.append(unit.lower())
        else:
            syllables = lex.convert(unit)
            if not syllables:
                return ""
            keys.extend(syllables if layout == "full_pinyin" else (fly_map[p] for p in syllables))
    return "".join(keys)


def extra_rows(opts):
    held = set()
    with (opts.typing/"full_typing.jsonl").open() as f:
        for row in map(json.loads, f):
            if row["group"] == "en":
                held.add(normalize_for_isolation(row["text"]))
            elif row["group"] == "csw":
                for target in mixed_spans(row["text"]):
                    yield "mix_keys", target
    with (opts.speech/"train.jsonl").open() as f:
        for row in map(json.loads, f):
            if row["lang"] != "cmn":
                continue
            if row["is_csw"]:
                for target in mixed_spans(row["text"]):
                    yield "mix_keys", target
            elif not re.search("[a-zA-Z0-9]", row["text"]):
                target = "".join(PART.findall(row["text"]))
                if 10 <= len(target) <= 42:
                    yield "long_keys", target
    yield from english_texts(opts.english, held)


def encode_pair(item):
    name, target = item
    digest = hashlib.sha256(normalize_for_isolation(target).encode()).digest()
    if int.from_bytes(digest[:4], "big") % 100 == 0 or DROP.search(target) or block.is_leaked(target)[0]:
        return
    if name == "en":
        ids = tok.encode(target, add_bos=True, add_eos=True)
        return digest[:16], name, 1, ids
    rng = random.Random(digest[:8])
    layout = rng.choice(list(LAYOUT_TOKEN))
    keys = encode_keys(target, phonetic, fly, layout)
    if not (keys.isascii() and keys.isalpha() and 6 <= len(keys) <= 160):
        return
    if rng.random() < .45:
        keys = corrupt(keys, rng)
        if len(keys) >= 30 and rng.random() < .35:
            keys = corrupt(keys, rng)
    prefix = keyboard_prompt(tok, layout, keys)
    return digest[:16], name, len(prefix), prefix + tok.encode(target) + [EOS_ID]


def extend(opts):
    global tok, block, phonetic, fly
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    block = isolate(opts.golden, opts.ime)
    for validation in [opts.speech / "val.jsonl", *opts.held_out]:
        for row in map(json.loads, validation.open()):
            block.add_sample(row["text"])
            if row["is_csw"]:
                for phrase in mixed_spans(row["text"]):
                    block.add_sample(phrase)
    phonetic = VerifiedPhoneticViterbi.from_tsv(opts.lexicons/"v9_word_py.tsv.gz", frozenset(tok.pinyin_to_id))
    fly = {s: syllable_to_flypy(s) for s in tok.pinyin_to_id}
    opts.out.mkdir(parents=True, exist_ok=False)
    for file in ("ids.u16", "index.u32"):
        shutil.copyfile(opts.typing/file, opts.out/file)
    info = json.loads((opts.typing/"typing.json").read_text())
    counts, tokens, seen = Counter(), Counter(), set()
    groups = info["groups"]
    gc.collect()
    gc.freeze()
    with (mp.get_context("fork").Pool(opts.workers) as pool,
          (opts.out/"ids.u16").open("ab") as ids,
          (opts.out/"index.u32").open("ab") as index):
        for result in pool.imap(encode_pair, extra_rows(opts), chunksize=256):
            if not result:
                continue
            digest, group, start, seq = result
            if digest in seen:
                continue
            seen.add(digest)
            gid = groups.setdefault(group, len(groups))
            index.write(struct.pack("<IIII", ids.tell() // 2, len(seq), start, gid))
            ids.write(np.asarray(seq, dtype="<u2").tobytes())
            counts[group] += 1
            tokens[group] += len(seq) - start
            if len(seen) % 100000 == 0:
                print("Additional training sequences", dict(counts), flush=True)
    info["counts"] = Counter(info["counts"]) + counts
    info["supervised_tokens"] = Counter(info["supervised_tokens"]) + tokens
    info["extension"] = dict(sequences=counts, supervised_tokens=tokens)
    (opts.out/"typing.json").write_text(json.dumps(info, indent=2))
    print("Extended keyboard", info["extension"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("typing", "speech", "english", "golden", "lexicons", "tokenizer", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--ime", type=Path, default=Path("eval"))
    parser.add_argument("--held-out", type=Path, nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=6)
    extend(parser.parse_args())
