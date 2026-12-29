#!/usr/bin/env python3
"""Replay literal English surrounded by unsegmented full Pinyin or Flypy keys.

Usage: PYTHONPATH=src python scripts/eval_mixed_keys.py --validation val.jsonl --lib LIB \
       --keyboard keyboard.sym --lexicon v9_word_py.tsv.gz --out DIR
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

from build_typo_benchmark import syllable_to_flypy
from eval_mobile_runtime import Session
from extend_unified_typing import encode_keys, mixed_spans
from prepare_unified_typing import corrupt
from songyan_omni.data_utils import VerifiedPhoneticViterbi, tokenize_for_mer, _levenshtein
from songyan_omni.tokenizer import MANDARIN_SYLLABLES_413
from songyan_omni.unified_batches import LAYOUT_TOKEN


def inputs(path, lexicon):
    rng = random.Random(8842)
    fly = {s: syllable_to_flypy(s) for s in MANDARIN_SYLLABLES_413}
    lex = VerifiedPhoneticViterbi.from_tsv(lexicon, frozenset(fly))
    seen = set()
    for r in map(json.loads, path.open()):
        if r["lang"] != "cmn" or not r["is_csw"]:
            continue
        for target in mixed_spans(r["text"]):
            if target in seen:
                continue
            seen.add(target)
            for layout in LAYOUT_TOKEN:
                keys = encode_keys(target, lex, fly, layout)
                if not (keys.isalpha() and keys.isascii() and 6 <= len(keys) <= 160):
                    continue
                mistyped = corrupt(keys, rng)
                if mistyped == keys:
                    mistyped = keys[:-1]
                for name, raw in (("clean", keys), ("typo", mistyped)):
                    yield dict(member=r["member"], layout=layout, kind=name, keys=raw, ref=target)


def evaluate(opts):
    opts.out.mkdir(parents=True, exist_ok=True)
    rows = list(inputs(opts.validation, opts.lexicon))
    session = Session(opts.lib, opts.keyboard, 256)
    stats = defaultdict(Counter)
    try:
        for r in rows:
            session.begin_keys(r["layout"], r["keys"])
            ids, _ = session.generate_ids(64)
            r["hyp"] = session.decode(ids)
            expected = tokenize_for_mer(r["ref"])
            actual = tokenize_for_mer(r["hyp"])
            original = [w for w in expected if re.search("[a-z]", w)]
            predicted = [w for w in actual if re.search("[a-z]", w)]
            stats[r["layout"]+"_"+r["kind"]].update(
                n=1, exact=int(expected == actual), english_exact=int(original == predicted),
                units=len(expected), errors=_levenshtein(expected, actual), capped=int(len(ids) == 64))
    finally:
        session.close()
    for value in stats.values():
        value["micro_mer_pct"] = round(100*value["errors"]/value["units"], 3)
    (opts.out/"mixed_metrics.json").write_text(json.dumps(stats, indent=2))
    (opts.out/"mixed_predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    print({k: (v["n"], v["english_exact"], v["exact"], v["micro_mer_pct"]) for k, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("validation", "lib", "keyboard", "lexicon", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    evaluate(parser.parse_args())
