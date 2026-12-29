#!/usr/bin/env python3
"""Measure English vocabulary coverage after unprompted recognition has finished.

Usage: python scripts/audit_english_coverage.py --speech readArticles --golden public_eval \
    --extra connectedTraining/en.jsonl.gz --predictions goldStyleBoth

The diagnostic has no per-word output. The additional text is never an inference prompt.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from analyze_unified_csw import align, language
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips
from songyan_omni.word_inventory import WORD


def english(items):
    for r in items:
        for word in WORD.findall(r["text"].lower()):
            word = word.strip("'")
            if word:
                yield word


def audit(args):
    counts = Counter()
    for root in args.speech:
        with (root/"train.jsonl").open() as f:
            counts.update(english(map(json.loads, f)))
    with gzip.open(args.extra) as f:
        extra = Counter(english(map(json.loads, f)))
    print("Vocabulary totals", len(counts), sum(counts.values()), len(extra), len(extra.keys()-counts.keys()))
    clips = load_clips(args.golden)
    for folder in args.predictions:
        with (folder/"predictions.jsonl").open() as f:
            hyp = {(x["split"], x["id"]): x["hyp"] for x in map(json.loads, f)}
        summary = defaultdict(Counter)
        for c in clips:
            if c.split not in ("ascend_csw", "cs_dialogue_test", "contextasr_en"):
                continue
            ref = tokenize_for_mer(c.text, lang=c.lang)
            tokens = tokenize_for_mer(hyp[c.split, c.uid], lang=c.lang)
            pos, gaps, distance = align(ref, tokens)
            total = summary[c.split]
            total.update(clips=1, units=len(ref), edits=distance, insertions=len(gaps))
            for i, w in enumerate(ref):
                if language(w) != "en":
                    continue
                absent = counts[w] == 0
                rare = counts[w] < 5
                err = pos[i] is None or w != tokens[pos[i]]
                word_index = pos[i]
                if err and not rare:
                    if word_index is None:
                        total["common_deleted"] += 1
                    else:
                        other = tokens[word_index]
                        if language(other) != "en":
                            total["common_to_other"] += 1
                        elif counts[other] < 2:
                            total["common_to_unusual"] += 1
                        else:
                            total["common_to_seen"] += 1
                total.update(en=1, missing=absent, rare=rare, new=absent and extra[w]>0,
                             en_err=err, missing_err=err and absent, rare_err=err and rare,
                             new_err=err and absent and extra[w]>0, extra_err=err and extra[w]>0)
        for split, v in summary.items():
            print("English words", folder.name, split, dict(v))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--speech", nargs="+", type=Path, required=True)
    p.add_argument("--extra", type=Path, required=True)
    p.add_argument("--golden", type=Path, required=True)
    p.add_argument("--predictions", nargs="+", type=Path, required=True)
    audit(p.parse_args())
