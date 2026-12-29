#!/usr/bin/env python3
"""Measure what changes when a speaker's own uncut English and Mandarin utterances touch.

Usage: python scripts/audit_whole_switches.py --pool pool --acoustic sense_small \
    --data sourceDev --golden public_eval --base turnRouted/step_001400.pt \
    --router speechMode/step_000800.pt --shared wholeDepth/step_002500.pt
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np

from analyze_unified_csw import errors, profile
from eval_upper_expert import restore, load_evaluation_trunk
from songyan_omni.data_utils import tokenize_for_mer
from train_long_speech import load_detector
from validate_source_speech import conversation
from validate_upper_expert import validate


def join(a, b):
    return np.concatenate((a, np.zeros(1600, np.float32), b))


def pairs(items):
    by_voice = defaultdict(lambda: defaultdict(list))
    controls = []
    for i, ((_, text, _, group), speaker) in enumerate(items):
        tokens = tokenize_for_mer(text)
        langs, _, spans = profile(tokens)
        if group == "asc_mixed":
            controls.append((i, "phrase" if any(b-a >= 3 for a, b in spans) else "brief"))
        elif langs and len(set(langs)) == 1 and langs[0] in ("en", "zh"):
            by_voice[speaker][langs[0]].append(i)
    rng = random.Random(164)
    examples = [r for r, _ in items]
    merged = []
    for rows in by_voice.values():
        for ids in rows.values():
            rng.shuffle(ids)
        matched = list(zip(rows["zh"], rows["en"]))
        if len(matched) < 2:
            continue
        # The two mixed orders and the two within-language rotations have exactly
        # the same source waves, each once on the left and once on the right.
        for i, (zh, en) in enumerate(matched):
            prev_zh, prev_en = matched[i-1]
            for a, b in ((zh, en), (en, zh), (zh, prev_zh), (en, prev_en)):
                x, y = examples[a], examples[b]
                merged.append((a, b, len(examples)))
                examples.append((join(x[0], y[0]), x[1]+" "+y[1], "cmn", "joined"))
    return examples, controls, merged


def score(examples, controls, merged, predictions):
    truth = [tokenize_for_mer(row[1]) for row in examples]
    decoded = [tokenize_for_mer(pred[0]) for pred in predictions]
    groups = defaultdict(Counter)
    for i, kind in controls:
        groups[kind].update(errors(truth[i], decoded[i]))
    for a, b, idx in merged:
        first = "en" if truth[a][0].isascii() else "zh"
        last = "en" if truth[b][0].isascii() else "zh"
        name = first+"_first" if first != last else first+"_only"
        ref = truth[a] + truth[b]
        for key in [name, "different" if first != last else "same"]:
            groups[key+"_separate"].update(errors(ref, decoded[a] + decoded[b]))
            groups[key+"_joined"].update(errors(ref, decoded[idx]))
    for group, r in groups.items():
        if group in ("zh_only_separate", "en_only_separate"):
            continue
        def ratio(key, total):
            return round(100*r[key]/max(1, r[total]), 2)
        print(group, r["clips"], "micro", ratio("edits", "units"), "en", ratio("en_miss", "en"),
              "zh", ratio("zh_miss", "zh"), "en_del", ratio("en_deleted", "en"),
              "zh_del", ratio("zh_deleted", "zh"), "switch_exact", ratio("joined_correct", "transitions"),
              "spans", ratio("span_correct", "spans"), flush=True)


def run(args):
    draft, trunk = load_evaluation_trunk(args)
    router, experts = restore(args, draft)
    detector = load_detector(args.pool/"voice.pt")
    examples, controls, merged = pairs(list(conversation(args.data, args.golden)))
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    pred = []
    validate(draft, trunk, experts, router, detector, [examples[i] for i in order],
             predictions=pred, batch=18)
    draft.close()
    restored = dict(zip(order, pred, strict=True))
    score(examples, controls, merged, [restored[i] for i in range(len(examples))])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "data", "golden", "base", "router", "shared", "mixed", "english"):
        p.add_argument("--"+key, type=Path, required=key not in ("shared", "mixed", "english"))
    run(p.parse_args())
