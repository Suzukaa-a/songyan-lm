#!/usr/bin/env python3
"""Measure the additional error gap on long vs short utterances by the same person.

Usage: python scripts/measure_speaker_duration.py --data voxLong --name vpChoice \
    --model styleRouteM --native nativePaired --workers 6
Run once per recognizer after validate_parliament_speech.py, then use --compare vpChoice vpOfficial06.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from validate_fleurs import summarize
from validate_parliament_speech import examples


def match(long, short):
    """Match by speaker and reference word rate. Never consult model errors."""
    by_speaker = defaultdict(list)
    for i, row in enumerate(short):
        by_speaker[row["uid"]].append(i)
    available = set(range(len(short)))
    for i, row in sorted(enumerate(long), key=lambda pair: -pair[1]["samples"]):
        rate = row["count"]*16000/row["samples"]
        choices = [(abs(rate-short[j]["count"]*16000/short[j]["samples"]), j)
                   for j in by_speaker[row["uid"]] if j in available]
        if not choices:
            continue
        deviation, j = min(choices)
        if deviation <= .45:
            available.remove(j)
            yield i, j, deviation


def score(args):
    original = json.loads((args.data/(args.name+".json")).read_text())
    short, cases = [], []
    for utterance, speaker in examples(args.data, 5, 12):
        count = len(tokenize_for_mer(utterance[1], lang="en"))
        if count:
            short.append(dict(uid=speaker, samples=len(utterance[0]), count=count))
            cases.append(utterance)
    selected = sorted(match(original, short), key=lambda m: -short[m[1]]["samples"])
    items = [cases[j] for _, j, _ in selected]
    print("Matched clips", len(items), "from", len(short), "short, long", len(original), flush=True)
    if args.reference:
        import torch
        from validate_spontaneous_switches import reference
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        predictions = reference(args.reference, items, args.batch, official=True)
    else:
        from compare_acoustic_paths import native_texts
        _, predictions = native_texts(args, args.model.resolve(), items, review=args.review)
    output = []
    for (i, j, deviation), guess in zip(selected, predictions, strict=True):
        row = short[j]
        edits = distance(tokenize_for_mer(cases[j][1], lang="en"), tokenize_for_mer(guess, lang="en"))
        output.append(dict(uid=row["uid"], left=i, right=j, rate_gap=deviation, samples=original[i]["samples"],
                           long_mer=original[i]["mer"], short_mer=100*edits/row["count"]))
    (args.data/(args.name+"Matched.json")).write_text(json.dumps(output))
    print("Matched mean", args.name, summarize(output, "long_mer"), summarize(output, "short_mer"), flush=True)


def contrast(data, names):
    models = [json.loads((data/(name+"Matched.json")).read_text()) for name in names]
    results = []
    for left, right in zip(*models, strict=True):
        if any(left[key] != right[key] for key in ("uid", "left", "right", "samples", "rate_gap")):
            raise ValueError("Mismatched speech pairs")
        change = dict(uid=left["uid"], samples=left["samples"], deviation=left["rate_gap"])
        for group in ("short_mer", "long_mer"):
            change[group] = left[group]-right[group]
            change["a_"+group] = left[group]
            change["b_"+group] = right[group]
        change["growth"] = change["long_mer"]-change["short_mer"]
        results.append(change)
    for label, cond in (("15-22", lambda n: n < 22*16000), ("22-35", lambda n: n >= 22*16000),
                        ("15-35", lambda _: True)):
        rows = [r for r in results if cond(r["samples"])]
        if not rows:
            continue
        averages = {k: round(float(np.mean([r[k] for r in rows])), 3)
                    for k in ("deviation", "a_short_mer", "b_short_mer", "a_long_mer", "b_long_mer")}
        print("Matched rates", label, *names, averages, flush=True)
        for k in ("short_mer", "long_mer", "growth"):
            print("Matched contrast", label, *names, k, summarize(rows, k), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--compare", nargs=2)
    p.add_argument("--native", type=Path)
    p.add_argument("--name")
    p.add_argument("--review", choices=("adaptive", "extended"), default="adaptive")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--memory-fraction", type=float, default=.10)
    p.set_defaults(ctc_width=12, lm_weight=.1, lm_bonus=8., speech_lm=False, ctc_gap=2.)
    args = p.parse_args()
    if args.compare:
        contrast(args.data, args.compare)
    else:
        if not args.name or (args.model and not args.native):
            p.error("Specify the previous run name and the same model")
        score(args)
