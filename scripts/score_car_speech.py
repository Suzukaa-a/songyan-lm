#!/usr/bin/env python3
"""Compare two simultaneous microphones, with paired intervals by recording session.

Usage: python scripts/score_car_speech.py --root car --labels car/labels.json.gz \
    --keep car/strict.npy --systems Mobile Q06 Q17 Red
Add --additional-panel car2 car2/labels.json.gz car2/strict.npy to pool another split.
The root contains the NPZ results of eval_commute_audio.py. Known turn boundaries
make this a segmented recognition test. No speaker or seat is given to the model.
"""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np

from analyze_unified_csw import align
from score_dialogue_asr import paired_intervals
from songyan_omni.data_utils import tokenize_for_mer


def hypotheses(root, name, channel, sizes, keep):
    rows = {}
    branch = f"{name}_{channel}_"
    for path in sorted(root.glob(branch+"[0-9]*.npz")):
        with np.load(path, allow_pickle=False) as z:
            for i, length, text in zip(z["ids"], z["sizes"], z["words"], strict=True):
                if i < 0 or i >= len(sizes) or i in rows or sizes[i] != length:
                    raise ValueError(f"Unmatched or duplicate result in {path} at {i}")
                rows[int(i)] = str(text)
    missing = set(np.flatnonzero(keep)).difference(rows)
    if missing:
        raise ValueError(f"Missing {len(missing)} results for {name} {channel}")
    return [rows[i] for i in np.flatnonzero(keep)]


def errors(targets, words):
    values = []
    for ref, text in zip(targets, words, strict=True):
        hyp = tokenize_for_mer(text, lang="cmn")
        pairs, inserted, edits = align(ref, hyp)
        values.append([edits, pairs.count(None), len(inserted), not hyp])
    return np.asarray(values)


def paired_summary(systems, panel, results):
    sessions = np.asarray([row[3] for row in panel])
    overlap = np.asarray([row[5] for row in panel])
    sizes = np.asarray([row[0] for row in panel])
    targets = [tokenize_for_mer(row[1], lang="cmn") for row in panel]
    lengths = np.asarray(list(map(len, targets)))
    if not len(lengths) or lengths.min() < 1:
        raise ValueError("Use nonempty, annotated speech segments")
    tallies = np.asarray([[errors(targets, results[model, channel]) for model in systems]
                          for channel in ("original", "close")])
    subsets = {"all": lengths > 0, "alone": overlap == 0,
               "brief_alone": (overlap == 0) & (lengths < 4),
               "overlap": overlap > 0, "heavy_overlap": (overlap >= .3*sizes) & (lengths >= 4)}
    for group, mask in subsets.items():
        if not mask.any():
            continue
        lens, clusters = lengths[mask], sessions[mask]
        rates = 100*tallies[:, :, mask, 0]/lens
        for channel, r, y in zip(("far", "near"), rates, tallies, strict=True):
            edit, delete, insert, blank = y[:, mask].sum(1).T
            yield dict(group=group, channel=channel, rows=len(lens), sessions=len(set(clusters)),
                       systems=systems, mer=r.mean(1).round(3).tolist(),
                       token_mer=(100*edit/lens.sum()).round(3).tolist(),
                       substitutions=(edit-delete-insert).tolist(), deletions=delete.tolist(),
                       insertions=insert.tolist(), blank=blank.tolist(),
                       first_minus_others_95=paired_intervals(r, clusters),
                       token_first_minus_others_95=paired_intervals(r, clusters, weights=lens))


def read_panel(root, labels, keep, systems):
    with gzip.open(labels, "rt") as f:
        all_rows = json.load(f)
    sizes = np.asarray([r[0] for r in all_rows])
    selected = np.load(keep, allow_pickle=False)
    if selected.dtype != np.bool_ or selected.shape != sizes.shape:
        raise ValueError("Use a boolean selection matching the complete panel")
    panel = [all_rows[i] for i in np.flatnonzero(selected)]
    results = {(name, ch): hypotheses(root, name, ch, sizes, selected)
               for name in systems for ch in ("original", "close")}
    return panel, results


def combine_panels(panels, systems):
    pooled = []
    results = {(name, ch): [] for name in systems for ch in ("original", "close")}
    for number, (rows, values) in enumerate(panels):
        # Session numbering starts again at 001 in each recording split.
        pooled.extend([*r[:3], f"{number}.{r[3]}", *r[4:]] for r in rows)
        for key in results:
            results[key].extend(values[key])
    return paired_summary(systems, pooled, results)


def run(root, labels, keep, systems, additional_panel=()):
    panels = (read_panel(*paths, systems) for paths in [(root, labels, keep), *additional_panel])
    for row in combine_panels(panels, systems):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("root", "labels", "keep"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--systems", nargs="+", required=True)
    p.add_argument("--additional-panel", nargs=3, type=Path, action="append", default=[],
                   metavar=("ROOT", "LABELS", "KEEP"))
    run(**vars(p.parse_args()))
