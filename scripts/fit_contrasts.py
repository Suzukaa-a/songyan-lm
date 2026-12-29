#!/usr/bin/env python3
"""Distil pairwise acoustic preferences without learning a new speech or typing model.

Usage: PYTHONPATH=src python scripts/fit_contrasts.py --train DIR --development DIR \
    --test DIR --validation CORPUS --golden DIR --out DIR
"""
import argparse
from pathlib import Path
import json
from time import monotonic

import numpy as np
from eval_ctc_blocks import error
from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.golden import load_clips


def training_rows(source):
    data = np.load(source/"scores.npz")
    sizes, rows = data["sizes"], data["rows"]
    starts = sizes.cumsum()-sizes
    first = np.repeat(starts, sizes)
    keep = (np.arange(len(rows)) != first)
    acoustic, teacher, cost = rows[:, :3].T
    # A tie changes neither the reference score nor the language preference.
    gain = cost[first] - cost
    y = .5+.5*np.sign(gain)
    teacher_odds = teacher + acoustic
    soft = 1./(1.+np.exp(-teacher_odds.clip(-20,20)/2.))
    trust = (teacher * gain >= 0) & (gain != 0)
    # Downweight groups with a long tail of implausible alternatives.
    weight = np.exp(acoustic*.22) * np.where(gain == 0, .06, np.abs(gain).clip(1, 2))
    weight /= np.repeat(np.add.reduceat(weight, starts), sizes).clip(1., None)
    return (rows[keep, 3:], y[keep], np.where(trust, .45*y+.55*soft, y)[keep],
            weight[keep].astype(np.float32))


class Corpus:
    def __init__(self, path, clips):
        data = np.load(path/"scores.npz")
        sizes = data["sizes"]
        self.rows = data["rows"][:, 3:]
        self.clips, self.parts, self.ends = clips, [], []
        with (path/"parts.jsonl").open() as f:
            for (key, uid, parts), clip in zip(map(json.loads, f), clips, strict=True):
                if (key, uid) != (clip.split, clip.uid):
                    raise ValueError("The feature file references another speech split.")
                self.parts.extend(parts)
                self.ends.append(len(self.parts))
        if list(map(len, self.parts)) != sizes.tolist():
            raise ValueError("The transcription spans and score rows disagree.")
        self.starts = sizes.cumsum() - sizes
        self.group = np.repeat(np.arange(len(sizes)), sizes)

    def decode(self, margins, threshold):
        # Never change an acoustic winner when the selected threshold is tied.
        values = margins.copy()
        values[self.starts] = threshold
        best = np.maximum.reduceat(values, self.starts)
        idx = np.where(values == best[self.group], np.arange(len(values)), len(values))
        picks = np.minimum.reduceat(idx, self.starts) - self.starts
        words = [parts[i] for parts, i in zip(self.parts, picks, strict=True)]
        begins = [0] + self.ends[:-1]
        return ["".join(words[a:b]).strip() for a, b in zip(begins, self.ends, strict=True)]

    def fit_threshold(self, margins):
        curve = []
        for v in (10., 1.5, 1., .75, .5, .25, 0., -.25):
            texts = self.decode(margins, v)
            mer = np.mean([error(c, text) for c, text in zip(self.clips, texts, strict=True)])
            curve.append((v, round(float(mer)*100, 5)))
        return min(curve, key=lambda v: v[1])[0], curve


def run(args):
    import xgboost as xgb
    start = monotonic()
    args.out.mkdir(exist_ok=True, parents=True)
    x, hard, kd, weights = training_rows(args.train)
    print("Pairs", x.shape, "real reference", (hard != .5).sum(), "trusted soft data", (hard != kd).sum())
    print("Learner", xgb.__version__, "CPU")
    params = dict(objective="binary:logistic", max_depth=5, learning_rate=.1, max_bin=64,
                  min_child_weight=20., subsample=.85, colsample_bytree=.85, reg_lambda=3.,
                  tree_method="hist", nthread=6, seed=3427)
    # Booster labels derive entirely from training references and an independent teacher.
    training = xgb.DMatrix(x, weight=weights, nthread=6)
    dev = Corpus(args.development, validation_clips(args.validation))
    calibration = xgb.DMatrix(dev.rows, nthread=6)
    selected = {}
    for name, y in (("reference", hard), ("distilled", kd)):
        training.set_label(y)
        reg = xgb.train(params, training, num_boost_round=160)
        score = reg.predict(calibration, output_margin=True)
        threshold, curve = dev.fit_threshold(score)
        reg.save_model(str(args.out/(name+".json")))
        selected[name] = dict(threshold=threshold, curve=curve)
        print(name, curve, flush=True)
    (args.out/"choices.json").write_text(json.dumps(selected, indent=2))
    test = Corpus(args.test, load_clips(args.golden))
    evaluation = xgb.DMatrix(test.rows, nthread=6)
    for name, selection in selected.items():
        reg = xgb.Booster(params={"nthread": 6})
        reg.load_model(str(args.out/(name+".json")))
        score = reg.predict(evaluation, output_margin=True)
        for tag, threshold in (("", selection["threshold"]), ("_equal", 0.)):
            texts = test.decode(score, threshold)
            write_predictions(args.out/(name+tag), test.clips, texts, [{}]*len(texts), monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "development", "test", "validation", "golden", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    run(p.parse_args())
