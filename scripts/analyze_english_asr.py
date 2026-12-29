#!/usr/bin/env python3
"""Locate missing English spans in the acoustic spelling and the final transcript.

Usage: PYTHONPATH=src python scripts/analyze_english_asr.py --golden DIR --ctc DIR --predictions DIR --training FILE --out FILE
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from analyze_unified_csw import align, language
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips


def english_spelling(tokens):
    output = []
    spans = []
    for word in tokens:
        start = len(output)
        output.extend(c for c in word if "a" <= c <= "z")
        if start < len(output):
            spans.append((start, len(output)))
    return output, spans


def spelled_words(reference, units):
    # The CTC alphabet starts with blank, unknown, then the 26 lowercase letters.
    letters = [chr(97+x-2) for x in units if 2 <= x <= 27]
    ref, spans = english_spelling(reference)
    mapping, _, _ = align(ref, letters)
    for a, b in spans:
        yield all(mapping[i] is not None and ref[i] == letters[mapping[i]] for i in range(a, b)) \
              and mapping[b-1]-mapping[a] == b-a-1


def counts(train):
    seen, mixed = Counter(), Counter()
    if train:
        for r in map(json.loads, train.open()):
            words = re.findall("[a-z]+", r["text"].lower())
            seen.update(words)
            if r["is_csw"]:
                mixed.update(words)
    return seen, mixed


def report(args):
    seen, mixed = counts(args.training)
    def read(path):
        return {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, path.open())}
    phones = read(args.ctc/"ctc_predictions.jsonl")
    outputs = read(args.predictions/"predictions.jsonl")
    totals = defaultdict(lambda: defaultdict(Counter))
    for c in load_clips(args.golden):
        if c.split not in ("ascend_csw", "cs_dialogue_test", "contextasr_en", "ascend_en"):
            continue
        hyp = tokenize_for_mer(outputs[c.split, c.uid], lang=c.lang)
        ref = tokenize_for_mer(c.text, lang=c.lang)
        pos, inserted, _ = align(ref, hyp)
        block = totals[c.split]
        block["all"]["inserted"] += sum(language(hyp[j]) == "en" for _, j in inserted)
        indices = [i for i, w in enumerate(ref) if language(w) == "en"]
        for i, spelled in zip(indices, spelled_words(ref, phones[c.split, c.uid]), strict=True):
            word = ref[i]
            label = "deleted" if pos[i] is None else (
                "correct" if hyp[pos[i]] == word else "sub_" + language(hyp[pos[i]]))
            group = ["all"]
            if args.training:
                group.append("unseen" if not seen[word] else "only_monolingual" if not mixed[word] else
                             "mixed_1_to_4" if mixed[word] < 5 else "mixed_5_plus")
            for name in group:
                row = block[name]
                row["words"] += 1
                row[label] += 1
                row["spelled"] += int(spelled)
                row["spelled_and_correct"] += int(spelled and label == "correct")
    args.out.write_text(json.dumps(totals, indent=2))
    for split, block in totals.items():
        print(split, dict(block["all"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("golden", "ctc", "predictions", "out"):
        ap.add_argument("--"+key, required=True, type=Path)
    ap.add_argument("--training", type=Path)
    report(ap.parse_args())
