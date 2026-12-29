#!/usr/bin/env python3
"""Make independent language, syllable, and unsegmented keystroke examples.

Usage: PYTHONPATH=src python scripts/prepare_unified_typing.py --raw DIR --speech DIR --golden DIR \
       --lexicons DIR --tokenizer FILE --out DIR
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path
import sys
import random
import re
import struct

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from songyan_omni.key_layouts import QWERTY_NEIGHBORS, syllable_to_flypy
from prepare_unified_speech import isolate
from songyan_lm.data import clean_text, _AD_SPAM_RE, _INSTRUCT_SLOP_RE, _SLANG_RE
from songyan_omni.data_utils import VerifiedPhoneticViterbi, is_wild_csw
from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.tokenizer import (
    EOS_ID, IME_HZ_ID, SongyanUnifiedTokenizer,
)

from songyan_omni.unified_batches import LAYOUT_TOKEN, keyboard_prompt

SPAN = re.compile(r"[\u4e00-\u9fff]{2,}")
DROP = re.compile(r"https?://|www\.|@\S+|\b\d{8,}\b|[<>{}|]|(.)\1{5,}|\ufffd|(?:[A-Za-z0-9_-]){24,}")
BREAK = re.compile(r"(?<=[。！？!?])|\n+")


def chunks(text, limit=126):
    buf = ""
    for part in BREAK.split(clean_text(text[:3000])):
        if len(buf) + len(part) > limit and buf:
            yield buf
            buf = ""
        while len(part) > limit:
            yield part[:limit]
            part = part[limit:]
        buf += part
    if buf:
        yield buf


def parquet(path, columns):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(1024, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def raw_examples(root, speech, combined, limit):
    import zstandard
    for line in (speech / "train.jsonl").open():
        row = json.loads(line)
        if row["lang"] != "cmn" or row["is_csw"]:
            yield "speech:" + row["source"], row["lang"], row["text"]
    if combined:
        for line in combined.open():
            row = json.loads(line)
            if row.get("source") in {"dianping", "zhihu_qa", "xhs_chasm"}:
                yield row["source"], "cmn", row["text"]
    for row in parquet(next(root.glob("CHASM*parquet")), ["title", "comments"]):
        for s in [row["title"], *row["comments"]]:
            if s:
                yield "xhs_chasm", "cmn", s
    for line in next(root.glob("bilibili*jsonl")).open():
        row = json.loads(line)
        for key in ("title", "desc", "dynamic"):
            if row.get(key):
                yield "bilibili", "cmn", str(row[key])
    for row in csv.DictReader(next(root.glob("dianping*csv")).open()):
        yield "dianping", "cmn", row["sentence"]
    with zstandard.open(next(root.glob("zhihu*zst")), "rt") as f:
        for line in itertools.islice(f, limit // 5):
            row = json.loads(line)
            yield "zhihu_qa", "cmn", row["question_title"]
            if row.get("content"):
                yield "zhihu_qa", "cmn", row["content"]
    for row in itertools.islice(parquet(next(root.glob("lccc*parquet")), ["dialog"]), limit):
        for turn in row["dialog"]:
            yield "lccc", "cmn", turn.replace(" ", "")
    for row in itertools.islice(parquet(next(root.glob("fineweb*parquet")), ["text"]), limit // 3):
        yield "fineweb_cmn", "cmn", row["text"]


def corrupt(keys, rng):
    i = rng.randrange(len(keys) - 1)
    kind = rng.choice(("sub", "sub", "swap", "drop", "add"))
    if kind == "swap":
        return keys[:i] + keys[i:i+2][::-1] + keys[i+2:]
    if kind == "drop":
        return keys[:i] + keys[i+1:]
    neighbor = rng.choice(QWERTY_NEIGHBORS[keys[i]])[0]
    return keys[:i] + neighbor + keys[i + (kind == "sub"):]


def make_examples(record):
    src, lang, text = record
    out = []
    for s in itertools.islice(chunks(text), 2):
        s = s.strip()
        if len(s) < 5 or DROP.search(s) or _AD_SPAM_RE.search(s) or _INSTRUCT_SLOP_RE.search(s):
            continue
        spans = list(SPAN.finditer(s))
        if lang != "en" and sum(len(m[0]) for m in spans) < max(3, len(s) * .32):
            continue
        norm = normalize_for_isolation(s)
        key = hashlib.sha256(norm.encode()).digest()
        if int.from_bytes(key[:4], "big") % 100 == 0 or block.is_leaked(s)[0]:
            continue
        lm = tok.encode(s, add_bos=True, add_eos=True)
        if len(lm) > 192:
            continue
        category = lang if lang != "cmn" else (
            "slang" if _SLANG_RE.search(s) else "csw" if is_wild_csw(s) else "cmn"
        )
        info = dict(source=src, lang=lang, text=s, group=category)
        examples = [(category, 1, lm)]
        if spans and lang in ("cmn", "yue"):
            rng = random.Random(key[:8])
            span = max(spans, key=lambda m: min(len(m[0]), 18) * rng.uniform(.55, 1.0))
            length = min(len(span[0]), rng.randint(4, 19))
            start = rng.randint(span.start(), span.end() - length)
            target = s[start:start+length]
            ctx = s[max(0, start-40):start] if rng.random() < .55 else ""
            syllables = phonetic[lang].convert(target)
            if syllables and not block.is_leaked(target)[0]:
                info.update(target=target, context=ctx, syllables=syllables)
                encode = tok.encode_ime_pinyin if lang == "cmn" else tok.encode_ime_jyutping
                ids = encode(ctx, syllables, target)
                examples.append(("py" if lang == "cmn" else "jp", ids.index(IME_HZ_ID) + 1, ids))
                if lang == "cmn":
                    layout = rng.choice(list(LAYOUT_TOKEN))
                    keys = "".join(syllables) if layout == "full_pinyin" else "".join(fly[sy] for sy in syllables)
                    if len(keys) > 3 and rng.random() < .40 and keys.isascii() and keys.isalpha():
                        keys = corrupt(keys, rng)
                    prompt = keyboard_prompt(tok, layout, keys)
                    examples.append((layout, len(prompt), prompt + tok.encode(target) + [EOS_ID]))
        out.append((key[:16], json.dumps(info, ensure_ascii=False), examples))
    return out


def main():
    global tok, block, phonetic, fly
    parser = argparse.ArgumentParser()
    for arg in ("raw", "speech", "golden", "lexicons", "tokenizer", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--combined", type=Path)
    parser.add_argument("--limit", type=int, default=800000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--ime", type=Path, default=Path("eval"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    block = isolate(args.golden, args.ime)
    for line in (args.speech / "val.jsonl").open():
        block.add_sample(json.loads(line)["text"])
    phonetic = {
        "cmn": VerifiedPhoneticViterbi.from_tsv(args.lexicons / "v9_word_py.tsv.gz", frozenset(tok.pinyin_to_id)),
        "yue": VerifiedPhoneticViterbi.from_tsv(args.lexicons / "jyutping_lexicon.tsv.gz", frozenset(tok.jyutping_to_id)),
    }
    fly = {s: syllable_to_flypy(s) for s in tok.pinyin_to_id}
    print("Pronunciations", {k: len(v.word_syls) for k, v in phonetic.items()}, flush=True)
    gc.collect()
    gc.freeze()
    docs = raw_examples(args.raw, args.speech, args.combined, args.limit)
    counts, tokens, groups, seen = Counter(), Counter(), {}, set()
    offset = 0
    with (mp.get_context("fork").Pool(args.workers) as pool,
          (args.out / "full_typing.jsonl").open("w") as text_out,
          (args.out / "ids.u16").open("wb") as seq,
          (args.out / "index.u32").open("wb") as index):
        for result in pool.imap(make_examples, docs, chunksize=192):
            for key, info, examples in result:
                if key in seen:
                    continue
                seen.add(key)
                print(info, file=text_out)
                for name, start, ids in examples:
                    gid = groups.setdefault(name, len(groups))
                    index.write(struct.pack("<IIII", offset, len(ids), start, gid))
                    seq.write(np.asarray(ids, dtype="<u2").tobytes())
                    counts[name] += 1
                    tokens[name] += len(ids) - start
                    offset += len(ids)
                if len(seen) % 200000 == 0:
                    print("Documents", len(seen), "supervised tokens", sum(tokens.values()), counts, flush=True)
    report = dict(documents=len(seen), counts=counts, supervised_tokens=tokens, groups=groups)
    (args.out / "typing.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
