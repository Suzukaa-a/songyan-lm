#!/usr/bin/env python3
"""Calibrate a shared candidate score using held-out complete keystrokes.

Usage: python scripts/fit_ime_ranker.py --held FILE --out DIR [--test FILE]
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


def features(row, p):
    text = p["text"]
    exact, fuzzy = row["exact"], row["fuzzy"]
    n, d = max(1, len(text)), p["distance"]
    out = {
        "language": p["lm"]/n,
        "language_sum": p["lm"]/10,
        # An incomplete proposal can omit dozens of keys. Its cost must grow with the omission.
        "edit": d,
        "per_key": d/math.sqrt(len(row["keys"])),
        "spelling_match": float(d == 0),
        "exact": float(text in exact),
        "fuzzy": float(text in fuzzy),
        "first_exact": float(exact[:1] == [text]),
        "first_fuzzy": float(fuzzy[:1] == [text]),
        "direct": float(text == row["direct"]),
        "rank": math.log1p(p["rank"]),
    }
    if "initial" in row:
        pos = p.get("spelling")
        out.update(dictionary=float(pos is not None), sequence=1./(pos+1) if pos is not None else 0.,
                   first_path=float(pos == 0), pure=float(pos is not None and d == 0),
                   beam=float(text in row.get("beam", ())), baseline=float(text == row["initial"]))
    else:
        out.update(conditional=p["conditional"]/n, conditional_sum=p["conditional"]/10)
    return out


def fit(train, clean_weight):
    # Unreachable targets have no positive class and contribute only to recall diagnostics.
    items = []
    for ex in train:
        options = [p["text"] for p in ex["proposals"]]
        if len(options) > 1 and ex["ref"] in options:
            items.append((ex, options.index(ex["ref"])))
    names = list(features(items[0][0], items[0][0]["proposals"][0]))
    width = max(len(ex["proposals"]) for ex, _ in items)
    x = torch.zeros((len(items), width, len(names)), dtype=torch.float64)
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    for i, (row, _) in enumerate(items):
        for j, p in enumerate(row["proposals"]):
            x[i, j] = torch.tensor(list(features(row, p).values()), dtype=x.dtype)
            mask[i, j] = False
    y = torch.tensor([index for _, index in items])
    weights = torch.tensor([clean_weight if row["category"] == "clean_guard" else 1. for row, _ in items])
    coeff = torch.zeros(len(names), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([coeff], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = (x @ coeff).masked_fill(mask, -torch.inf)
        loss = (F.cross_entropy(logits, y, reduction="none") * weights).sum() + coeff.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return dict(zip(names, coeff.detach().tolist(), strict=True))


def predict(row, params):
    def score(p):
        return sum(params[k] * v for k, v in features(row, p).items())

    return max(row["proposals"], key=score)["text"] if row["proposals"] else ""


def evaluate(rows, params):
    for row in rows:
        row["calibrated"] = predict(row, params)
    stats = {}
    for clean in (True, False):
        group = [r for r in rows if (r["category"] == "clean_guard") == clean]
        stats["clean" if clean else "typo"] = dict(
            n=len(group), prior=sum(r["all"] == r["ref"] for r in group),
            calibrated=sum(r["calibrated"] == r["ref"] for r in group),
            gained=sum(r["calibrated"] == r["ref"] != r["all"] for r in group),
            lost=sum(r["all"] == r["ref"] != r["calibrated"] for r in group),
            reachable=sum(any(p["text"] == r["ref"] for p in r["proposals"]) for r in group),
        )
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--held", required=True, type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clean-weight", type=float, default=3.)
    opts = p.parse_args()
    torch.set_num_threads(1)
    held = json.loads(opts.held.read_text())
    train, val = ([r for r in held if r["split"] == name] for name in ("calibration", "validation"))
    seen = {r["ref"] for r in train}
    if any(r["ref"] in seen for r in val):
        p.error("Overlapping calibration and validation phrases")
    params = fit(train, opts.clean_weight)
    report = {"calibration": evaluate(train, params), "validation": evaluate(val, params)}
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out/"ranker.json").write_text(json.dumps(params, indent=2))
    if opts.test:
        test = json.loads(opts.test.read_text())
        if any(r["ref"] in seen for r in test):
            p.error("Overlapping calibration and test phrases")
        report["test"] = evaluate(test, params)
        (opts.out/"ranked.json").write_text(json.dumps(test, ensure_ascii=False))
    (opts.out/"ranker_metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()

