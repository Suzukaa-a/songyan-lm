#!/usr/bin/env python3
"""Learn when a same-reading alternative beats the acoustic top choice.

Usage: python scripts/calibrate_reading_fusion.py --pool pool --lexicon FILE --reading FILE \
    --training DIR/anchorTraining.jsonl --out DIR/reading_odds.json --measure DIR/longCNDev.jsonl
Use --load instead of --training and --out to replay the fixed rule on other recordings.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from analyze_unified_csw import align
from audit_reading_fusion import long_chinese
from train_reading_choice import (Alphabet, ReadingChoice, compute_normalized_mer,
                                  read_keyboard, to_simplified, windows)


def labeled_slots(text, ref):
    """Assign published Han targets to ASR character offsets. Skip gaps and broken captions."""
    obs = [(m.start(), m.group()) for m in re.finditer("[一-鿿]", text)]
    target = re.findall("[一-鿿]", to_simplified(ref))
    if not obs or not target:
        return {}
    pos, _, dist = align([c for _, c in obs], target)
    if dist > max(2, len(target)*.22):
        return {}
    return {obs[i][0]: target[j] for i, j in enumerate(pos) if j is not None}


def features(cost, observed, candidate, phones, first, neighbours, length, weakness):
    gain = candidate-observed
    return (cost, min(cost, 1.5), gain, min(gain, 3.), candidate,
            min(candidate, -1.), phones, first, neighbours, math.log(length), weakness)


@torch.inference_mode()
def candidates(rows, model, alphabet, length):
    """All features use the decoded line, its competing characters and the frozen ranker."""
    parts = sorted(windows([r[2] for r in rows], alphabet, length), key=lambda item: len(item[2]))
    options = [[] for _ in rows]
    phones = alphabet.phone_ids.tolist()
    idx = alphabet.index.tolist()
    for i in range(0, len(parts), 128):
        chunk = parts[i:i+128]
        data = torch.nn.utils.rnn.pad_sequence([torch.tensor(x[2]) for x in chunk], batch_first=True)
        codes = data.to(model.index.device)
        probs = model(codes, codes).log_softmax(-1).cpu().numpy()
        partial = model(codes, torch.zeros_like(codes)).log_softmax(-1).cpu().numpy()
        for (n, start, run), full, pure in zip(chunk, probs, partial, strict=True):
            peaks = rows[n][-1]
            gaps = [min(peaks[start+j].values(), default=9.) for j in range(len(run))]
            for j, current in enumerate(run):
                pos = start+j
                original = float(full[j, idx[current]])
                if original > -.69:
                    continue
                neighbours = gaps[max(0,j-2):j]+gaps[j+1:j+3]
                for c, cost in peaks[pos].items():
                    other = alphabet.codes.get(c)
                    if not other or other == current or phones[current] != phones[other]:
                        continue
                    candidate = float(full[j, idx[other]])
                    if candidate <= original:
                        continue
                    phone_gain = float(pure[j, idx[other]]-pure[j, idx[current]])
                    values = features(cost, original, candidate, phone_gain, float(cost == gaps[j]),
                                      sum(neighbours)/len(neighbours), len(run), gaps[j])
                    options[n].append((pos, c, values))
    return options


def fit(rows, proposals):
    feats, labels = [], []
    sources = defaultdict(lambda: [0, 0])
    for (group, _, text, ref, *_), options in zip(rows, proposals, strict=True):
        if not group.startswith("train_"):
            raise ValueError("Calibration requires the training split")
        if not options:
            continue
        matched = labeled_slots(text, ref)
        for pos, other, vals in options:
            actual = matched.get(pos)
            if actual in (other, text[pos]):
                feats.append(vals)
                labels.append(int(actual == other))
                sources[group][labels[-1]] += 1
    print("Fusion labels", dict(sources), flush=True)
    if not labels or min(labels) == max(labels):
        raise ValueError("Missing labeled pairs")
    x = torch.tensor(feats, dtype=torch.float64)
    y = torch.tensor(labels, dtype=x.dtype)
    center = x.mean(0)
    scale = x.std(0).clamp_min(.05)
    z = (x-center)/scale
    coef = torch.zeros(x.size(1)+1, dtype=x.dtype, requires_grad=True)
    solver = torch.optim.LBFGS([coef], max_iter=80, line_search_fn="strong_wolfe")

    def objective():
        solver.zero_grad()
        logits = z @ coef[:-1]+coef[-1]
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="sum")+4.*coef[:-1].square().sum()
        loss.backward()
        return loss

    solver.step(objective)
    weights = coef[:-1].detach()/scale
    return dict(weights=weights.tolist(), bias=float(coef[-1].detach()-weights @ center))


def select(text, options, rule, limit=0.):
    chosen = {}
    for pos, char, vals in options:
        score = rule["bias"]+sum(w*x for w, x in zip(rule["weights"], vals, strict=True))
        if score > limit and (pos not in chosen or score > chosen[pos][0]):
            chosen[pos] = score, char
    out = list(text)
    for pos, (_, c) in chosen.items():
        out[pos] = c
    return "".join(out)


def assess(rows, proposals, rule, *, training=False):
    by_group = defaultdict(list)
    for (group, lang, text, ref, duration, gain, _), options in zip(rows, proposals, strict=True):
        act = long_chinese(text, duration, gain)
        hyp = select(text, options, rule) if act or training else text
        base = compute_normalized_mer(ref, text, lang=lang, yue_semantic_parity=False)
        value = base if text == hyp else compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False)
        by_group[group].append([100*base, 100*value])
        if act:
            by_group["eligible"].append([100*base, 100*value])
    for key, samples in by_group.items():
        array = np.asarray(samples)
        diff = array[:, 1]-array[:, 0]
        if np.any(diff) or key == "eligible":
            rng = np.random.default_rng(80949)
            means = rng.choice(diff, (3000, len(diff))).mean(1)
            print("Fusion calibrated", key, len(samples), array.mean(0).round(4).tolist(),
                  int((diff < 0).sum()), int((diff > 0).sum()),
                  np.quantile(means, [.025, .975]).round(4).tolist(), flush=True)


def run(args):
    alphabet = Alphabet.load(args.pool/"tokenizer.json", args.lexicon)
    embedding, _, _ = read_keyboard(args.pool/"keyboard.pt")
    ckpt = torch.load(args.reading, weights_only=True, map_location="cpu")
    model = ReadingChoice(embedding, alphabet, **ckpt["spec"]).cuda().eval()
    model.load_state_dict(ckpt["model"])
    length = json.loads((args.reading.parent/"config.json").read_text())["length"]

    def prepare(path):
        with path.open() as source:
            data = list(map(json.loads, source))
        return data, candidates(data, model, alphabet, length)

    if args.training:
        rows, proposals = prepare(args.training)
        order = list(range(len(rows)))
        random.Random(925115).shuffle(order)
        held = order[::5]
        remaining = sorted(set(order)-set(held))
        rule = fit([rows[j] for j in remaining], [proposals[j] for j in remaining])
        rule.update(reading_step=ckpt["step"], training_clips=len(remaining))
        print("Fusion coefficients", json.dumps(rule), flush=True)
        args.out.write_text(json.dumps(rule))
        assess([rows[j] for j in held], [proposals[j] for j in held], rule, training=True)
        del rows, proposals
    else:
        rule = json.loads(args.load.read_text())
        if rule["reading_step"] != ckpt["step"]:
            raise ValueError("Ranker differs from calibration")
    for path in args.measure:
        print("Fusion measure", path.name, flush=True)
        assess(*prepare(path), rule)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("pool", "lexicon", "reading"):
        parser.add_argument("--"+name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--training", type=Path)
    source.add_argument("--load", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--measure", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    if args.training and not args.out:
        parser.error("Specify an output for calibration")
    run(args)
