#!/usr/bin/env python3
"""Test whether adapting a keyboard changes its first or first four candidates.

Usage: python scripts/check_keyboard_transfer.py sample --typing sharedText --keyboard pool \
            --out reservedKeys.json.gz
       python scripts/check_keyboard_transfer.py aligned --keys training.npz --out reservedKeys.json.gz
       python scripts/check_keyboard_transfer.py play --cases reservedKeys.json.gz \
            --library build/libsongyan_mobile.so --model mobile --index spelling.sykl --out ranks.npz

Use as a training diagnostic. This internal split holds out targets from continued
text adaptation, not from the original pretraining corpus.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import random
import re
from threading import local
from time import perf_counter

import numpy as np


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

def sample(args):
    from songyan_omni.tokenizer import IME_PY_ID, SongyanUnifiedTokenizer
    from train_shared_text import reserved

    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    phones = {v:k.replace("ü", "v") for k,v in tok.pinyin_to_id.items()}
    group = json.loads((args.typing/"typing.json").read_text())["groups"]["py"]
    table = np.memmap(args.typing/"index.u32", "<u4", "r").reshape(-1, 4)
    ids = np.memmap(args.typing/"ids.u16", "<u2", "r")
    table = table[table[:,3]==group]
    rows = np.flatnonzero(reserved(table, ids)).tolist()
    rng = random.Random(61438)
    rng.shuffle(rows)
    def pairs():
        for i in rows:
            a,n,start,_ = table[i].tolist()
            tokens = ids[a:a+n].tolist()
            ref = tok.decode(tokens[start:-1])
            words = tokens[tokens.index(IME_PY_ID)+1:start-1]
            if len(words)==len(ref) and all(k in phones for k in words):
                yield ref, [phones[k] for k in words]
    make_cases(args, rng, pairs(), ("full_pinyin", "flypy"))


def aligned(args):
    from train_keystrokes import Phrases
    from songyan_omni.keystrokes import LAYOUTS

    bank = Phrases(args.keys, "cpu")
    rows = bank.valid.tolist()
    rng = random.Random(61438)
    rng.shuffle(rows)
    def pairs():
        for start, size in rows:
            items = bank.tokens[start:start+size].tolist()
            yield ("".join(bank.chars[t-1] for _, t in items),
                   [bank.sounds[p-1].replace("ü", "v") for p, _ in items])
    make_cases(args, rng, pairs(), LAYOUTS)


def make_cases(args, rng, pairs, layouts):
    from songyan_omni.key_layouts import QWERTY_NEIGHBORS, syllable_to_flypy
    from songyan_omni.keystrokes import TO_NINE

    cases, seen = [], set()
    count = Counter()
    width = len(layouts)
    for ref, syllables in pairs:
        if ref in seen or not re.fullmatch("[一-鿿]{3,12}", ref):
            continue
        size = "short" if len(ref)<=5 else "long"
        if count[size] == width*args.per_cell:
            continue
        layout = layouts[count[size]%width]
        convert = syllable_to_flypy if layout == "flypy" else str
        raw = "".join(map(convert, syllables))
        if not (raw.isascii() and raw.isalpha() and len(raw)<=48):
            continue
        if layout == "nine":
            raw = raw.translate(TO_NINE)
        kind = ["neighbor", "swap", "omit", "extra"][count[size]//width%4]
        valid = [j for j in range(len(raw)) if kind!="swap" or
                 (j+1<len(raw) and raw[j]!=raw[j+1])]
        if not valid:
            continue
        j = rng.choice(valid)
        if kind=="swap":
            changed = raw[:j]+raw[j:j+2][::-1]+raw[j+2:]
        elif kind=="omit":
            changed = raw[:j]+raw[j+1:]
        else:
            if layout == "nine":
                row, col = divmod(int(raw[j])-1, 3)
                other = rng.choice([str(k) for k in range(2,10)
                                    if abs((k-1)//3-row)+abs((k-1)%3-col)==1])
            else:
                other = rng.choice(QWERTY_NEIGHBORS[raw[j]])[0]
            changed = raw[:j]+other+raw[j+int(kind=="neighbor"):]
        seen.add(ref)
        count[size] += 1
        cases.append([layout, size, raw, changed, kind, ref])
        if len(cases)==2*width*args.per_cell:
            break
    if len(cases)!=2*width*args.per_cell:
        raise ValueError(f"Insufficient held-out phonetic rows: {dict(count)}")
    with gzip.open(args.out, "wt") as f:
        json.dump(cases, f, ensure_ascii=False, separators=(",",":"))
    print("Reserved phrases", len(cases), "paired inputs", len(cases)*2,
          dict(Counter((row[0],row[1]) for row in cases)), flush=True)


def play(args):
    from eval_mobile_runtime import Session, Spelling

    with gzip.open(args.cases, "rt") as f:
        cases = json.load(f)
    if args.limit:
        cases = cases[:args.limit]
    cache = local()
    sessions = []
    def prepare():
        session = Session(args.library, args.model/"keyboard.sym", 512)
        if (args.model/"keyboard.syla").exists():
            session.attach_syllable_prior(args.model/"keyboard.syla")
        cache.pair = (session, Spelling(args.library, args.index))
        sessions.append(cache.pair)
    def replay(row):
        layout, size, clean, error, kind, target = row
        session, index = cache.pair
        result = []
        for keys in (clean,error):
            session.forward([1])
            choices = [word for word,_ in index.compose(session, layout, keys)]
            result.append(choices.index(target)+1 if target in choices else 0)
        return result
    start = perf_counter()
    ranks = []
    try:
        with ThreadPoolExecutor(args.workers, initializer=prepare) as pool:
            for value in pool.map(replay, cases):
                ranks.append(value)
                if len(ranks)%200==0:
                    print("Keys",len(ranks),len(cases),"seconds",round(perf_counter()-start,1),flush=True)
    finally:
        for model, index in sessions:
            index.close()
            model.close()
    ranks = np.asarray(ranks, dtype=np.int8)
    np.savez_compressed(args.out, ranks=ranks, layout=[r[0] for r in cases],
                        length=[r[1] for r in cases], typo=[r[4] for r in cases])
    print("Paired clean and altered", len(cases), "top1", (ranks==1).sum(0), "top4", (ranks>0).sum(0),
          "seconds", round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    tasks = p.add_subparsers(required=True)
    for fn, paths in [(sample, ("typing","keyboard","out")), (aligned, ("keys","out")),
                      (play, ("cases","library","index","model","out"))]:
        task = tasks.add_parser(fn.__name__)
        task.set_defaults(fn=fn)
        for key in paths:
            task.add_argument("--"+key, type=Path, required=True)
        if fn in (sample, aligned):
            task.add_argument("--per-cell", type=int, default=500)
        else:
            task.add_argument("--limit", type=int)
            task.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.fn(args)
