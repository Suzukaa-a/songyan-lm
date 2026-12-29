#!/usr/bin/env python3
"""Fit a local Mandarin spelling selector to paired hypotheses with reference edit counts.

Usage: python scripts/train_spelling_choice.py --data paired_train.npz --gate mobile/mandarin.syrg \
       --out selector/mandarin.syrg [--acoustics-only]
"""
from argparse import ArgumentParser
from pathlib import Path
import struct

import numpy as np


def training_rows(archive, take=None):
    """Assign every local comparison its parent recording's source and length."""
    ids = archive["ids"]
    if take is not None and not 0 < take <= len(ids):
        raise ValueError("The extraction has not reached the requested number of utterances")
    ordered = np.argsort(ids)
    ix = ordered[np.searchsorted(ids[ordered], archive["row"])]
    if not np.array_equal(ids[ix], archive["row"]):
        raise ValueError("An edit refers to an unknown recording")
    units, draft, _, changed = archive["cost"].astype(int).T
    gain = draft - changed
    keep = (units > 0) & (gain != 0)
    if take is not None:
        keep &= ix < take
    features = archive["x"]
    if features.shape[1] == 61:
        # The original diagnostic dump included offsets and four scores from
        # separate decoding passes. The device never needs those extra passes.
        state = archive["state"][ix]
        keep &= (state[:, 6] >= 3) & (state[:, 9] >= 2)
        features = features[:, np.r_[4:29, 33:61]]
    x = features[keep].astype(np.float64)
    weight = np.minimum(np.abs(gain[keep]), 4) / np.maximum(units[keep], 4)
    if not np.any(gain[keep] > 0) or not np.any(gain[keep] < 0):
        raise ValueError("Use training recordings with both helpful and harmful edits")
    return x, gain[keep] > 0, weight / weight.mean()


def fit(x, labels, weight, *, acoustics_only=False):
    from sklearn.linear_model import LogisticRegression

    center = x.mean(0)
    inverse = 1.0 / np.maximum(1e-4, x.std(0))
    z = ((x - center) * inverse).clip(-5, 5)
    if acoustics_only:
        z = z[:, :35]
    model = LogisticRegression(C=.06, max_iter=400, tol=1e-6).fit(z, labels, sample_weight=weight)
    slope = np.zeros(53)
    slope[:z.shape[1]] = model.coef_[0]
    return np.concatenate([model.intercept_, center, inverse, slope]).astype("<f4")


def fit_trees(x, labels, weight):
    """Pack two levels per tree, duplicating the leaves of shorter paths."""
    from sklearn.ensemble import GradientBoostingClassifier

    model = GradientBoostingClassifier(n_estimators=64, max_depth=2, min_samples_leaf=max(12, len(labels)//65),
                                       learning_rate=.075, random_state=1529)
    model.fit(x, labels, sample_weight=weight)
    prior = np.average(labels, weights=weight)
    data = bytearray()
    for estimator in model.estimators_[:, 0]:
        t = estimator.tree_
        nodes = [0]
        features, thresholds = [], []
        for i in range(3):
            k = nodes[i]
            if t.children_left[k] == -1:
                features.append(0)
                thresholds.append(0.)
                nodes.extend((k, k))
            else:
                features.append(t.feature[k])
                # The reference compares float32 inputs with a double threshold.
                # Rounding it upward would send the next input to the wrong side.
                limit = np.float32(t.threshold[k])
                if float(limit) > t.threshold[k]:
                    limit = np.nextafter(limit, np.float32(-np.inf))
                thresholds.append(limit)
                nodes.extend((t.children_left[k], t.children_right[k]))
        values = t.value[nodes[3:], 0, 0]*model.learning_rate
        data.extend(struct.pack("<3I7f", *features, *thresholds, *values))
    return np.log(prior/(1-prior)), data


def export_choice(gate, parameters, output, trees=None):
    data = bytearray(gate.read_bytes())
    if struct.unpack_from("<4sII", data) != (b"SYRG", 1, 10) or len(data) % 64:
        raise ValueError("Select the original M acoustic style gate")
    if parameters.shape != (160,) or not np.isfinite(parameters).all():
        raise ValueError("Invalid local spelling model")
    struct.pack_into("<I", data, 4, 3 if trees else 2)
    data.extend(parameters.astype("<f4", copy=False).tobytes())
    if trees:
        data.extend(trees)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, nargs="+")
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--take", type=int)
    parser.add_argument("--acoustics-only", action="store_true")
    parser.add_argument("--trees", action="store_true", help="Average linear and boosted tree log odds")
    args = parser.parse_args()
    samples = []
    for path in args.data:
        with np.load(path, allow_pickle=False) as records:
            samples.append(training_rows(records, args.take))
    x, y, weight = (np.concatenate(column) for column in zip(*samples))
    parameters = fit(x, y, weight, acoustics_only=args.acoustics_only)
    trees = None
    if args.trees:
        # Match the capacity of both selectors when measuring the value of
        # context. The first 35 columns are independent of the keyboard scores.
        prior, trees = fit_trees(x[:, :35] if args.acoustics_only else x, y, weight)
        # The device only uses the sign, so the sum gives the same decision as the mean.
        parameters[0] += prior
    export_choice(args.gate, parameters, args.out, trees)
    print("Comparisons", len(y), "prefer reading", int(y.sum()), "gate bytes", args.out.stat().st_size)


if __name__ == "__main__":
    main()
