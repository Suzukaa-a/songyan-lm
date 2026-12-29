#!/usr/bin/env python3
"""Score exact, fuzzy and direct proposals without telling the decoder whether a typo occurred.

Usage: PYTHONPATH=src python scripts/eval_unified_correction.py --exact never.jsonl --fuzzy always.jsonl \
       --model FILE --tokenizer FILE --lexicon FILE --out DIR
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from build_typo_benchmark import QWERTY_NEIGHBORS, syllable_to_flypy
from eval_unified_typing import rank, type_keys, summary
from songyan_omni.data_utils import VerifiedPhoneticViterbi
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import keyboard_prompt

NEIGHBORS = {k: {c for c, _ in v} for k, v in QWERTY_NEIGHBORS.items()}


def key_distance(actual, canonical):
    if canonical == actual:
        return 0.
    prev = list(range(len(canonical)+1))
    older = None
    for i, a in enumerate(actual, 1):
        cur = [i]
        for j, b in enumerate(canonical, 1):
            change = 0. if a == b else 1. if b in NEIGHBORS.get(a, ()) else 1.65
            cost = min(prev[j]+1, cur[j-1]+1, prev[j-1]+change)
            if i >= 2 and j >= 2 and a == canonical[j-2] and b == actual[i-2]:
                cost = min(cost, older[j-2]+1.)
            cur.append(cost)
        older, prev = prev, cur
    return prev[-1]


def select(keys, proposals, *, use_direct):
    # A matched transcription gets a spelling prior. One neighboring key, insertion, omission
    # or swap costs roughly log(number of possible error sites * confusion set size).
    cost = math.log(5 * max(4, len(keys)))
    best, chosen = -math.inf, ""
    for p in proposals:
        if p["only_direct"] and not use_direct:
            continue
        units = (1+len(p["text"]))**.85
        value = (p["lm"] + .25*p["conditional"] - cost*p["distance"]) / units - .15*p["rank"]
        if value > best:
            best, chosen = value, p["text"]
    return chosen


def assemble(a, b):
    if not (a["keys"] == b["keys"] and a["layout"] == b["layout"] and a["id"] == b["id"]):
        raise ValueError("Mismatched keystroke records")
    return dict(a, exact=a["candidates"], fuzzy=b["candidates"],
                candidates=list(dict.fromkeys(a["candidates"] + b["candidates"])))


def add_proposals(row, lex, fly):
    choices = row["candidates"].copy()
    # A byte fallback may end in the middle of a UTF-8 character. Preserve the
    # failed prediction for scoring, but never rank replacement text as a new candidate.
    for s in (row["direct"], *row.get("beam", [])):
        if s and "\ufffd" not in s and s not in choices:
            choices.append(s)
    row["proposals"] = proposals = []
    for s in choices:
        syllables = lex.convert(s)
        raw = ""
        if syllables:
            raw = "".join(syllables if row["layout"] == "full_pinyin" else (fly[t] for t in syllables))
        distance = key_distance(row["keys"], raw) if raw else 3.
        ranks = [lst.index(s) for lst in (row["exact"], row["fuzzy"]) if s in lst]
        proposals.append(dict(text=s, distance=distance, rank=min(ranks, default=1), only_direct=not ranks))


def run(opts):
    import torch
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    if opts.aligned:
        from songyan_omni.aligned import AlignedModel
        load = AlignedModel.from_checkpoint
    else:
        load = MobileModel.from_checkpoint
    model = load(opts.model, tok).bfloat16().cuda().eval()
    with opts.exact.open() as a, opts.fuzzy.open() as b:
        rows = [assemble(json.loads(x), json.loads(y)) for x, y in zip(a, b, strict=True)]
    lex = VerifiedPhoneticViterbi.from_tsv(opts.lexicon, frozenset(tok.pinyin_to_id))
    fly = {s: syllable_to_flypy(s) for s in tok.pinyin_to_id}
    if opts.predictions:
        table = {r["id"]: r for group in json.loads(opts.predictions.read_text()).values()
                 for r in group if r.get("keys")}
        for row in rows:
            prior = table[row["id"]]
            if (row["layout"], row["keys"]) != (prior["layout"], prior["keys"]):
                raise ValueError("Direct outputs were generated for different keys")
            row["direct"] = prior["direct"]
    else:
        type_keys(model, tok, rows, opts.batch)
    if opts.beam > 1:
        from songyan_omni.beam import beam_search

        order = sorted(rows, key=lambda r: len(r["keys"]))
        for offset in range(0, len(order), opts.batch):
            batch = order[offset:offset+opts.batch]
            prompts = [keyboard_prompt(tok, r["layout"], r["keys"]) for r in batch]
            paths = beam_search(model, prompts, beam=opts.beam, max_new=48)
            for r, result in zip(batch, paths, strict=True):
                r["beam"] = [s for s, score in result]

    pairs = []
    for row in rows:
        add_proposals(row, lex, fly)
        prefix = keyboard_prompt(tok, row["layout"], row["keys"])
        for p in row["proposals"]:
            pairs.append((prefix, p["text"]))
    normalized, approx, _ = rank(model, tok, [("", s) for _, s in pairs], opts.batch)
    language = normalized if opts.normalize else approx
    posterior, _, _ = rank(model, tok, pairs, opts.batch, conditional=True)
    k = 0
    groups = defaultdict(list)
    for r in rows:
        for p in r["proposals"]:
            p.update(lm=language[k], conditional=posterior[k])
            k += 1
        for key in ["exact", "fuzzy"]:
            cs = r[key]
            scores = {p["text"]: p["lm"] for p in r["proposals"]}
            r[key+"_lm"] = max(cs, key=lambda x: scores[x]-.15*cs.index(x)) if cs else ""
        r["both"] = select(r["keys"], r["proposals"], use_direct=False)
        r["all"] = select(r["keys"], r["proposals"], use_direct=True)
    if opts.answers:
        with opts.answers.open() as f:
            for r, target in zip(rows, map(json.loads, f), strict=True):
                if r["id"] != target["id"]:
                    raise ValueError("Answer order differs from the calibration keys")
                r.update(target)
    for r in rows:
        subset = "clean" if r["category"] == "clean_guard" else "noisy"
        groups[subset].append(r)
        groups[r["layout"]+"_"+subset].append(r)
        if subset == "noisy":
            groups[r["category"]].append(r)
    report = {}
    for name, data in groups.items():
        report[name] = {k: summary(data, k) for k in ["exact_lm", "fuzzy_lm", "direct", "both", "all"]}
        report[name]["reachable"] = sum(any(p["text"] == r["ref"] for p in r["proposals"]) for r in data)
        print(name, len(data), {k: v["correct"] if isinstance(v, dict) else v for k, v in report[name].items()})
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out/"correction_metrics.json").write_text(json.dumps(report, indent=2))
    (opts.out/"correction_predictions.json").write_text(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("exact", "fuzzy", "model", "tokenizer", "lexicon", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--aligned", action="store_true")
    ap.add_argument("--normalize", action="store_true", help="Compute exact log probabilities of the language prior")
    args = ap.parse_args()
    run(args)
