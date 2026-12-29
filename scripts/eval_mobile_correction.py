#!/usr/bin/env python3
"""Replay raw keys and both librime proposal sets using native quantized inference.

Usage: PYTHONPATH=src python scripts/eval_mobile_correction.py --lib LIB --keyboard FILE --exact FILE --fuzzy FILE --lexicon FILE --out DIR
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

from build_typo_benchmark import syllable_to_flypy
from eval_mobile_runtime import Session, Spelling, ms
from eval_unified_correction import add_proposals, assemble, select
from eval_unified_typing import summary
from fit_ime_ranker import predict
from songyan_omni.data_utils import VerifiedPhoneticViterbi
from songyan_omni.tokenizer import MANDARIN_SYLLABLES_413


def add_readings(session, lex, fly):
    pronunciations = defaultdict(set)
    for word, (sounds, _) in lex.word_syls.items():
        for ch, sound in zip(word, sounds, strict=True):
            if "\u3400" <= ch <= "\u9fff":
                pronunciations[ch].add(sound)
    pairs = set()
    for ch, sounds in pronunciations.items():
        ids = session.encode(ch)
        if len(ids) == 1:
            pairs.update((ids[0], s) for s in sounds)
    session.add_readings("full_pinyin", pairs)
    session.add_readings("flypy", {(i, fly[s]) for i, s in pairs})


def supplement(row, spelling, prior, params=None):
    prior_choices = {p["text"]: p for p in row["proposals"]}
    row["initial"] = row["all"]
    for rank, (text, distance) in enumerate(spelling.search(row["layout"], row["keys"])):
        item = prior_choices.setdefault(text, dict(text=text, distance=distance, rank=rank, only_direct=True))
        item["spelling"] = rank
        item["distance"] = min(item["distance"], distance)
    # The first pass already used the conditional model for the existing proposals.
    missing = [p for p in prior_choices.values() if "lm" not in p]
    if missing:
        values = prior.rank(1, [p["text"] for p in missing], normalize=True)
        for p, value in zip(missing, values, strict=True):
            p["lm"] = value
    row["proposals"] = list(prior_choices.values())
    if params:
        row["all"] = predict(row, params)


def decode(session, row, lex, fly, params, prior_session, keystrokes, args, spelling=None):
    if args.spelling_only:
        start = perf_counter_ns()
        row.update(direct="", all="", invalid_utf8=0, invalid_direct=False)
        add_proposals(row, lex, fly)
        prior = prior_session or session
        if not prior_session:
            prior.forward([1])
        supplement(row, spelling, prior, params)
        return 0, perf_counter_ns()-start, False
    if prior_session:
        for i in range(1, len(row["keys"])):
            begin = perf_counter_ns()
            session.begin_keys(row["layout"], row["keys"][:i])
            keystrokes.append(perf_counter_ns()-begin)
    start = perf_counter_ns()
    prefix = session.begin_keys(row["layout"], row["keys"])
    phonetic = (row["layout"], row["keys"], args.phonetic_cost) if args.phonetic_cost else None
    paths = (session.keyboard_beam(args.beam, 48, args.margin, phonetic=phonetic)
             if args.beam > 1 or phonetic else [])

    if args.beam_only:
        ids, logp = paths[0]
    else:
        ids, logp = session.generate_ids(48, score=True)
    # A truncated byte fallback must not become three new bytes per replacement
    # character when re-encoded for ranking. Keep the failed case in the denominator.
    decoded = {}
    invalid = set()
    for path, _ in [*paths, (ids, logp)]:
        key = tuple(path)
        if len(path) == 48 or key in decoded:
            continue
        try:
            decoded[key] = session.decode(path, errors="strict")
        except UnicodeDecodeError:
            invalid.add(key)
            decoded[key] = ""
    capped = len(ids) == 48
    row["invalid_utf8"] = len(invalid)
    row["invalid_direct"] = tuple(ids) in invalid
    row["direct"] = decoded.get(tuple(ids), "")
    if paths:
        row["beam"] = [s for path, _ in paths if (s := decoded.get(tuple(path)))]
    direct = perf_counter_ns()
    add_proposals(row, lex, fly)
    props = row["proposals"]
    if len(props) > 1:
        texts = [p["text"] for p in props]
        # Generated tokens may re-encode differently when adjacent pieces merge.
        reuse = {}
        for path, value in [*paths, (ids, logp)]:
            text = decoded.get(tuple(path))
            if text and session.encode(text) == path:
                reuse[text] = value
        alternatives = [s for s in texts if s not in reuse]
        if alternatives:
            reuse.update(zip(alternatives, session.rank(prefix, alternatives, normalize=True, eos=True), strict=True))
        conditional = [reuse[s] for s in texts]
        prior = (prior_session or session).rank(1, texts, normalize=args.normalize)
        for p, a, b in zip(props, conditional, prior, strict=True):
            p.update(conditional=a, lm=b)
        row["all"] = (predict(row, params) if params and not spelling
                      else select(row["keys"], props, use_direct=True))
    else:
        row["all"] = props[0]["text"] if props else ""
    if spelling:
        supplement(row, spelling, prior_session or session, params)
    end = perf_counter_ns()
    return direct-start, end-start, capped


def evaluate(args):
    fly = {s: syllable_to_flypy(s) for s in MANDARIN_SYLLABLES_413}
    lex = VerifiedPhoneticViterbi.from_tsv(args.lexicon, frozenset(fly))
    params = json.loads(args.ranker.read_text()) if args.ranker else None
    rows, direct, total, capped = [], [], [], 0
    args.out.mkdir(parents=True, exist_ok=True)
    session = Session(args.lib, args.keyboard)
    keys = []
    spelling = Spelling(args.lib, args.spelling) if args.spelling else None
    prior = session.new_context(128) if args.incremental else None
    try:
        if args.phonetic_cost:
            add_readings(session, lex, fly)
        if prior:
            prior.forward([1])
        with args.exact.open() as a, args.fuzzy.open() as b:
            for x, y in zip(a, b, strict=True):
                r = assemble(json.loads(x), json.loads(y))
                t, elapsed, hit = decode(session, r, lex, fly, params, prior, keys, args, spelling)
                rows.append(r)
                direct.append(t)
                total.append(elapsed)
                capped += int(hit)
                if len(rows) % 200 == 0:
                    print(len(rows), ms(total), flush=True)
    finally:
        if spelling:
            spelling.close()
        if prior:
            prior.close()
        session.close()
    groups = defaultdict(list)
    if args.answers:
        with args.answers.open() as f:
            for r, label in zip(rows, map(json.loads, f), strict=True):
                if label["id"] != r["id"]:
                    raise ValueError("Mismatched keystroke answers")
                r.update(label)
    for row in rows:
        key = "clean" if row["category"] == "clean_guard" else "typo"
        groups[key].append(row)
        groups[row["layout"]+"_"+key].append(row)
    report = dict(normalize=args.normalize, capped=capped,
                  invalid_direct=sum(r["invalid_direct"] for r in rows),
                  invalid_cases=sum(r["invalid_utf8"] > 0 for r in rows),
                  prefix_step_ms=ms(keys), direct_ms=ms(direct), full_ms=ms(total))
    for name, group in groups.items():
        report[name] = {k: summary(group, k) for k in ("all", "direct")}
        report[name]["reachable"] = sum(any(p["text"] == r["ref"] for p in r["proposals"]) for r in group)
    print(report)
    (args.out/"correction_metrics.json").write_text(json.dumps(report, indent=2))
    (args.out/"correction_predictions.json").write_text(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("lib", "keyboard", "exact", "fuzzy", "lexicon", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--ranker", type=Path)
    ap.add_argument("--spelling", type=Path, help="Optional memory-mapped word readings for typo correction")
    ap.add_argument("--spelling-only", action="store_true",
                    help="Use engine and spelling candidates directly, without neural beam generation")
    ap.add_argument("--incremental", action="store_true")
    ap.add_argument("--normalize", action="store_true", help="Use normalized LM probabilities for proposal ranking.")
    ap.add_argument("--beam", type=int, default=1, choices=(1, 2, 3, 4))
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--margin", type=float, default=0.)
    ap.add_argument("--phonetic-cost", type=float, default=0.)
    ap.add_argument("--beam-only", action="store_true")
    opts = ap.parse_args()
    if opts.spelling_only and (not opts.spelling or opts.beam>1 or opts.phonetic_cost):
        ap.error("Select --spelling and omit neural beam options for --spelling-only")
    if opts.spelling and not opts.normalize:
        ap.error("Use --normalize to compare the scores of all spelling candidates")
    if opts.beam_only and opts.beam == 1 and not opts.phonetic_cost:
        ap.error("Select at least two paths for beam-only decoding")
    evaluate(opts)

