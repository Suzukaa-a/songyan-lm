#!/usr/bin/env python3
"""Evaluate the native punctuation editor at transcript boundaries.

Usage: PYTHONPATH=src python scripts/eval_editor_punctuation.py --golden DIR \
    --library LIB --weights voice.sypost [--raw recognition.jsonl] --out scores.json

Without --raw, strip sentence punctuation from each reference and measure
recovery. A recording replay supplies one {"i": index, "hyp": text} per clip,
ordered by split and uid. Only aggregates are saved.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re

from analyze_unified_csw import align
from eval_native_golden import Editor
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.golden import load_clips

LABELLED = ("cs_dialogue_test", "contextasr_cmn", "contextasr_en")
MARKS = dict(zip("，。？！,.?!", "csqecsqe"))
BOUNDARY = re.compile(r"(?<![0-9])[.,]|[.,](?![0-9])|[，。？！?!]")


def boundaries(text):
    """Keep decimal points, thousands separators and dots inside identifiers."""
    for match in BOUNDARY.finditer(text):
        i = match.start()
        if match[0] == "." and 0 < i < len(text)-1:
            pair = text[i-1] + text[i+1]
            if pair.isascii() and pair.isalnum():
                continue
        yield i, MARKS[match[0]]


def unmark(text):
    parts = []
    start = 0
    for i, _ in boundaries(text):
        parts.append(text[start:i])
        # Removing an unspaced question mark must not join two English words.
        if 0 < i < len(text) - 1:
            pair = text[i-1] + text[i+1]
            if pair.isascii() and pair.isalnum():
                parts.append(" ")
        start = i + 1
    parts.append(text[start:])
    return "".join(parts)


def annotated(text, lang):
    units, marks = [], {}
    start = 0
    for i, mark in boundaries(text):
        units.extend(tokenize_for_mer(text[start:i], lang=lang))
        if units:
            marks[len(units)-1] = mark
        start = i + 1
    units.extend(tokenize_for_mer(text[start:], lang=lang))
    return units, marks


def counts(ref, hyp, lang):
    a, gold = annotated(ref, lang)
    b, pred = annotated(hyp, lang)
    pos, _, _ = align(a, b)
    # Terminal punctuation belongs to the utterance, even if the ASR missed
    # its last word. A substitution between two aligned words keeps the cut.
    mapped = {j: i for i, j in enumerate(pos)
              if j is not None and i < len(a)-1 and j < len(b)-1}
    if a and b:
        mapped[len(b)-1] = len(a)-1
    s = Counter(n=1)
    for i, label in gold.items():
        s["ref_"+label] += 1
        if label == "s" and i < len(a)-1:
            s["internal_stops"] += 1
    for j, label in pred.items():
        s["pred_"+label] += 1
        true = gold.get(mapped.get(j))
        if true == label:
            s["hit_"+label] += 1
        if label == "s" and j < len(b)-1:
            if true != "s":
                s["wrong_internal_stops"] += 1
                if not true:
                    s["unmarked_internal_stops"] += 1
            else:
                s["matched_internal_stops"] += 1
    return s


def summary(s):
    def prf(labels):
        tp, pp, rp = [sum(s[p + "_" + label] for label in labels)
                      for p in ("hit", "pred", "ref")]
        return dict(hits=tp, predicted=pp, reference=rp, precision=round(100*tp/max(1, pp), 3),
                    recall=round(100*tp/max(1, rp), 3), f1=round(200*tp/max(1, pp+rp), 3))

    return dict(clips=s["n"], all_marks=prf("csqe"), comma=prf("c"), stop=prf("s"),
                question=prf("q"), exclamation=prf("e"),
                wrong_internal_stops=s["wrong_internal_stops"],
                unmarked_internal_stops=s["unmarked_internal_stops"],
                matched_internal_stops=s["matched_internal_stops"],
                internal_stops=s["internal_stops"],
                altered_content=s["altered_content"],
                mer_before=round(100*s["raw_mer"]/s["n"], 4),
                mer_after=round(100*s["mer"]/s["n"], 4))


def evaluate(clips, raw, edit):
    result = defaultdict(Counter)
    for i, clip in enumerate(clips):
        if clip.split not in LABELLED:
            continue
        source = unmark(clip.text) if raw is None else raw[i]
        output = edit(source)
        row = counts(clip.text, output, clip.lang)
        row["raw_mer"] = compute_normalized_mer(clip.text, source, lang=clip.lang)
        row["mer"] = compute_normalized_mer(clip.text, output, lang=clip.lang)
        row["altered_content"] = int(unmark(source).strip() != unmark(output).strip())
        result[clip.split].update(row)
    return {k: summary(v) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("golden", "library", "weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    clips = sorted(load_clips(args.golden), key=lambda c: (c.split, c.uid))
    raw = None
    if args.raw:
        raw = {}
        with args.raw.open() as f:
            for row in map(json.loads, f):
                i = row["i"]
                if i in raw or not 0 <= i < len(clips):
                    raise ValueError("Duplicate or unknown recording index")
                raw[i] = row["hyp"]
    with closing(Editor(args.library, args.weights)) as editor:
        scores = evaluate(clips, raw, editor)
    args.out.write_text(json.dumps(dict(source="asr" if raw is not None else "reference",
                                        splits=scores), indent=2)+"\n")


if __name__ == "__main__":
    main()
