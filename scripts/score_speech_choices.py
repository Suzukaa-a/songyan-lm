#!/usr/bin/env python3
"""Bound the Han spelling errors repairable by a better ranking decision.

Usage: python scripts/score_speech_choices.py --labels car/labels.json.gz \
    --traces car/M_choices_original_*.json.gz
The labels are [samples, reference, language, ...] in audio order. The
diagnostic projects both sides onto Chinese characters. It is not mixed MER.
"""
from argparse import ArgumentParser
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re

import numpy as np

from songyan_omni.data_utils import tokenize_for_mer, _levenshtein


@lru_cache(maxsize=16000)
def han(text):
    return "".join(t for t in tokenize_for_mer(text, lang="cmn") if re.fullmatch(r"[\u3400-\u9fff]", t))


def least_edits(reference, blocks):
    """Levenshtein distance to a series of alternative strings, including epsilon.

    Merge paths only at block ends. Combining individually correct characters
    from two incompatible hypotheses in a single block overstates recall.
    """
    prev = list(range(len(reference)+1))
    for options in blocks:
        merged = None
        for option in set(options):
            values = prev
            for char in option:
                new = [values[0]+1]
                for j, ref in enumerate(reference):
                    new.append(min(values[j]+(ref != char), values[j+1]+1, new[j]+1))
                values = new
            merged = values if merged is None else list(map(min, merged, values))
        if merged is None:
            raise ValueError("Beam has no legal choice")
        prev = merged
    return prev[-1]


def regions(row):
    left, right = row["left"], row["right"]
    stop = 0
    for a, b, x, y, _ in row["edits"]:
        yield [han(left[stop:a])]
        yield [han(left[a:b]), han(right[x:y])]
        stop = b
    yield [han(left[stop:])]


def metrics(row, ref):
    target = han(ref)
    final = _levenshtein(target, han(row["text"]))
    def cost(key):
        return _levenshtein(target, han(row[key])) if key in row else np.nan
    def path_cost(pruned):
        if not row["beam"]:
            return np.nan
        blocks = ([han(word) for word, keep, _ in block if keep or not pruned] for block in row["beam"])
        return least_edits(target, blocks)

    raw, pruned = path_cost(False), path_cost(True)
    draft, reader = cost("draft"), cost("reader")
    span = least_edits(target, regions(row)) if row["edits"] else np.nan
    usable = np.nanmin([final, draft, span, pruned])
    # A reader transcript can be rejected by language or length rules.
    # Count that as an additional hypothetical route, separate from ranking.
    routed = np.nanmin([usable, reader])
    wider = np.nanmin([routed, raw])
    return [len(target), final, draft, reader, raw, pruned, span, usable, routed, wider]


def score(rows, refs):
    scores = np.full((len(refs), 10), np.nan)
    for row in rows:
        i = row["index"]
        samples, ref, language = refs[i][:3]
        if row["samples"] != samples or row["stop"] or np.isfinite(scores[i, 0]):
            raise ValueError(f"Changed, truncated or duplicated recording {i}")
        scores[i] = metrics(row, ref)
    return scores


def summarize(scores):
    z = scores[scores[:, 0] > 0]
    if len(z) == 0:
        return {"utterances": 0}
    n, final, draft, reader, raw, pruned, span, keep, routed, full = z.T
    def rate(values):
        return round(float(100*values.sum()/n.sum()), 3)
    return dict(utterances=len(z), units=int(n.sum()), errors=int(final.sum()),
                beam=int(np.isfinite(draft).sum()), reader=int(np.isfinite(reader).sum()),
                compare=int(np.isfinite(span).sum()), wrong=int((final>0).sum()),
                exact_reachable=int(((final>0)&(keep==0)).sum()),
                exact_with_reader=int(((final>0)&(routed==0)).sum()),
                exact_before_pruning=int(((final>0)&(full==0)).sum()),
                improved=int((keep<final).sum()), final=rate(final), best_retained=rate(keep),
                plus_reader=rate(routed), before_pruning=rate(full),
                ranking=int((final-keep).sum()), routing=int((keep-routed).sum()),
                pruning=int((routed-full).sum()), residual=int(full.sum()))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True, nargs="+")
    args = p.parse_args()
    with gzip.open(args.labels, "rt", encoding="utf-8") as f:
        refs = json.load(f)
    def records():
        for path in args.traces:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                yield from json.load(f)
    print(json.dumps(summarize(score(records(), refs))))
