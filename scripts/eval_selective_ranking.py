#!/usr/bin/env python3
"""Test whether a learned pairwise comparison helps only at script changes.

Usage: PYTHONPATH=src python scripts/eval_selective_ranking.py --model DIR --input DIR \
    --golden DIR --out DIR --voice FILE
"""
import argparse
from pathlib import Path
import json
from time import monotonic

import numpy as np
from eval_ctc_refinement import validation_clips, write_predictions
from fit_contrasts import Corpus
from songyan_omni.golden import load_clips


def decisions(corpus, model, threshold):
    import xgboost as xgb
    # The features use the first 8 columns for context, then the same 26
    # statistics for the alternative and its acoustic leader, respectively.
    x = corpus.rows
    start = corpus.starts
    learner = xgb.Booster(params={"nthread": 6})
    learner.load_model(str(model))
    raw = learner.predict(xgb.DMatrix(x, nthread=6), output_margin=True)
    baseline = x[:, 6] + .1*(x[:, 8+16] + 8.*x[:, 4])
    baseline -= baseline[start[corpus.group]]
    raw[start] = threshold
    indices = np.arange(len(raw))
    def winners(score):
        top = np.maximum.reduceat(score, start)
        return np.minimum.reduceat(np.where(score == top[corpus.group], indices, len(raw)), start)
    first = winners(baseline)
    second = winners(raw)
    # Make the decision once per block, never independently for every candidate.
    pairs = np.stack((first, second), 1)
    alt, original = x[pairs, 8:8+26], x[pairs, 34:34+26]
    han = (alt[:, :, 19]+original[:, :, 19]).sum(1)>0
    latin = (alt[:, :, 20]+original[:, :, 20]).sum(1)>0
    near_han = (x[pairs, 2:4] == 0).any((1,2))
    near_latin = (x[pairs, 2:4] == 1).any((1,2))
    crossing = (han & (latin | near_latin)) | (latin & near_han)
    yielding = dict(base=np.zeros_like(first, bool), verified=np.ones_like(first, bool),
                    mixed=crossing, english=latin, swap=latin & han)
    for policy, use in yielding.items():
        choices = np.where(use, second, first)-start
        parts = [row[k] for row, k in zip(corpus.parts, choices, strict=True)]
        yield policy, ["".join(parts[i:j]).strip() for i, j in zip([0]+corpus.ends[:-1], corpus.ends, strict=True)]


def run(args):
    settings = json.loads((args.model/"choices.json").read_text())
    began = monotonic()
    clips = load_clips(args.golden) if args.golden else validation_clips(args.validation)
    corpus = Corpus(args.input, clips)
    live = np.load(args.voice) >= .0001 if args.voice else np.ones(len(clips), bool)
    for name, texts in decisions(corpus, args.model/"distilled.json", settings["distilled"]["threshold"]):
        texts = [t if ok else "" for t,ok in zip(texts, live, strict=True)]
        write_predictions(args.out/name, clips, texts, [{}] * len(clips), monotonic()-began)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "input", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--golden", type=Path)
    data.add_argument("--validation", type=Path)
    p.add_argument("--voice", type=Path)
    run(p.parse_args())
