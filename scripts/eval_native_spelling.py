#!/usr/bin/env python3
"""Calibrate and replay the standalone keyboard with its mapped lexicon, without an audio encoder.

Usage: PYTHONPATH=src python scripts/eval_native_spelling.py --lib LIB --keyboard FILE --spelling FILE \
  --held calibration.json --test queries.jsonl --out DIR [--compose | --width 16]
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from eval_mobile_runtime import Session, Spelling, ms
from eval_unified_typing import summary
from fit_ime_ranker import fit, predict


def calibrate(rows, session, spelling, width, normalize):
    for row in rows:
        row.update(exact=[], fuzzy=[], beam=[], initial="", direct="", proposals=[])
        choices = spelling.search(row["layout"], row["keys"], width)
        if choices:
            lm = session.rank(1, [text for text, _ in choices], normalize=normalize)
            row["proposals"] = [dict(text=t, distance=d, rank=i, spelling=i, lm=score)
                                for i, ((t, d), score) in enumerate(zip(choices, lm, strict=True))]
    params = fit(rows, 3.)
    # On a dictionary-only list, every candidate has a spelling rank and
    # the dictionary intercept cancels. Both exact-spelling features coincide.
    model = dict(width=width, normalize=normalize, weights=dict(
        per_character=params["language"], total=params["language_sum"]/10.,
        edit=params["edit"], scaled_edit=params["per_key"], exact=params["spelling_match"]+params["pure"],
        log_rank=params["rank"], reciprocal_rank=params["sequence"], first=params["first_path"]))
    for row in rows:
        if not row["proposals"]:
            continue
        result = spelling.suggest(session, 1, row["layout"], row["keys"], model)
        if predict(row, params) != result[0][0]:
            raise ValueError("Native and reference rankings disagree during calibration")
    return model


def evaluate(rows, session, spelling, model, out):
    results, groups, elapsed = [], defaultdict(list), []
    for r in rows:
        # Independent examples begin new compositions. Measure incremental edits separately.
        session.forward([1])
        start = perf_counter_ns()
        if model is None:
            choices = spelling.compose(session, r["layout"], r["keys"])
        else:
            choices = spelling.suggest(session, 1, r["layout"], r["keys"], model)
        elapsed.append(perf_counter_ns()-start)
        # Do not copy a cached engine list into these predictions.
        record = {k:r[k] for k in ("id", "layout", "category", "keys", "ref")}
        record.update(all=choices[0][0] if choices else "", proposals=[dict(text=t,distance=d) for t,d in choices])
        results.append(record)
        group = "clean" if r["category"] == "clean_guard" else "typo"
        groups[group].append(record)
        groups[r["layout"]+"_"+group].append(record)
    report = dict(full_ms=ms(elapsed))
    for name, group in groups.items():
        reach = sum(any(p["text"] == r["ref"] for p in r["proposals"]) for r in group)
        report[name] = dict(all=summary(group, "all"), reachable=reach)
    out.mkdir(exist_ok=True, parents=True)
    (out/"correction_predictions.json").write_text(json.dumps(results, ensure_ascii=False))
    (out/"correction_metrics.json").write_text(json.dumps(report, indent=2))
    print(out, report["full_ms"], report["clean"], report["typo"], flush=True)


def main(args):
    torch.set_num_threads(1)
    session = Session(args.lib, args.keyboard)
    spelling = Spelling(args.lib, args.spelling)
    try:
        if args.compose:
            prior = args.keyboard.with_suffix(".syla")
            if prior.exists():
                session.attach_syllable_prior(prior)
        session.forward([1])
        held = json.loads(args.held.read_text())
        fit_rows = [row for row in held if row["split"] == "calibration"]
        validate = [row for row in held if row["split"] == "validation"]
        test = list(map(json.loads, args.test.read_text().splitlines()))
        seen = {row["ref"] for row in fit_rows}
        if any(row["ref"] in seen for row in validate+test):
            raise ValueError("Overlapping calibration and evaluation phrases")
        args.out.mkdir(exist_ok=True, parents=True)
        model = None
        if not args.compose:
            model = calibrate(fit_rows, session, spelling, args.width, not args.sparse)
            (args.out/"ranker.json").write_text(json.dumps(model, indent=2))
        evaluate(validate, session, spelling, model, args.out/"validation")
        evaluate(test, session, spelling, model, args.out)
    finally:
        spelling.close()
        session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("lib", "keyboard", "spelling", "held", "test", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--compose", action="store_true", help="Use the native four-path joint decoder.")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--sparse", action="store_true", help="Score only candidate tokens, omitting the vocabulary softmax")
    main(p.parse_args())
