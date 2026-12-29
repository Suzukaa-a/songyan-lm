#!/usr/bin/env python3
"""Make keystrokes from text set aside before training, with labels kept separate from replay.

Usage: PYTHONPATH=src python scripts/prepare_ime_calibration.py --raw DIR --speech DIR --golden DIR \
       --typing DIR --tokenizer FILE --lexicon FILE --out DIR
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import random
import re
from collections import Counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from songyan_omni.key_layouts import syllable_to_flypy
from prepare_unified_speech import isolate
from prepare_unified_typing import chunks, corrupt, raw_examples
from songyan_omni.data_utils import VerifiedPhoneticViterbi
from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def examples(opts):
    rng = random.Random(85241)
    iso = isolate(opts.golden, Path("eval"))
    for line in (opts.speech / "val.jsonl").open():
        iso.add_sample(json.loads(line)["text"])
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    lex = VerifiedPhoneticViterbi.from_tsv(opts.lexicon, frozenset(tok.pinyin_to_id))
    fly = {s: syllable_to_flypy(s) for s in tok.pinyin_to_id}
    selected = {}
    for src, lang, text in raw_examples(opts.raw, opts.speech, None, 1200000):
        if lang != "cmn" or src not in {"xhs_chasm", "dianping", "zhihu_qa", "lccc", "bilibili"}:
            continue
        for s in chunks(text):
            norm = normalize_for_isolation(s)
            if int.from_bytes(hashlib.sha256(norm.encode()).digest()[:4], "big") % 100 != 0:
                continue
            spans = re.findall(r"[\u4e00-\u9fff]{3,}", s)
            if not spans or re.search(r"微信|邮箱|地址|我叫|密码|[0-9]{5}|[<>@]|电话|联系我|身份证", s) or iso.is_leaked(s)[0]:
                continue
            span = rng.choice(spans)
            size = min(len(span), rng.randint(4, 18))
            start = rng.randint(0, len(span)-size)
            phrase = span[start:start+size]
            if iso.is_leaked(phrase)[0] or phrase in selected:
                continue
            syllables = lex.convert(phrase)
            if syllables:
                selected[phrase] = syllables
                break
        if len(selected) >= opts.n*2:
            break
    print("Held-out phrases before exact exclusions", len(selected), flush=True)
    for line in (opts.typing/"full_typing.jsonl").open():
        d = json.loads(line)
        selected.pop(d["text"], None)
        selected.pop(d.get("target"), None)
    if len(selected) < opts.n:
        raise ValueError(f"Only {len(selected)} independent examples available")
    # All layouts and corruptions of one target stay on the same side of the split.
    for i, phrase in enumerate(rng.sample(list(selected), opts.n)):
        syllables = selected[phrase]
        layout = rng.choice(["full_pinyin", "flypy"])
        base = "".join(syllables if layout == "full_pinyin" else (fly[s] for s in syllables))
        noisy = corrupt(base, rng)
        if rng.random() < .12:
            noisy = corrupt(noisy, rng)
        for j, keys in enumerate((base, noisy)):
            yield dict(id=str(i*2+j), layout=layout, keys=keys), dict(
                id=str(i*2+j), ref=phrase, category="clean_guard" if keys == base else "corrupted",
                split="validation" if i%5 == 0 else "calibration")


def main():
    p = argparse.ArgumentParser()
    for k in ("raw", "speech", "golden", "typing", "tokenizer", "lexicon", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--n", type=int, default=1200)
    opts = p.parse_args()
    opts.out.mkdir(exist_ok=False, parents=True)
    counts = Counter()
    with (opts.out/"keys.jsonl").open("w") as keys, (opts.out/"answers.jsonl").open("w") as answers:
        for x, y in examples(opts):
            print(json.dumps(x), file=keys)
            print(json.dumps(y, ensure_ascii=False), file=answers)
            counts[(x["layout"], y["category"], y["split"])] += 1
    print(counts, flush=True)


if __name__ == "__main__":
    main()
