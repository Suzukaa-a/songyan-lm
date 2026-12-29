#!/usr/bin/env python3
"""Fit CTC rescoring on independent recordings and apply a fixed rule to Golden.

Usage: python scripts/eval_ctc_search.py --input DIR --validation CORPUS \
  --model KEYBOARD.pt --tokenizer FILE --out DIR
Replace --validation CORPUS with --golden GOLDEN --coefficients DIR/coefficients.json to evaluate.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from eval_ctc_refinement import validation_clips, write_predictions
from eval_unified_typing import rank
from songyan_omni.ctc_beam import prefix_beam, logadd
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def read_lattice(directory, clips):
    data = np.load(directory / "lattice.npz")
    ids, logits = data["ids"], data["scores"].astype(np.float32)
    offset = 0
    with (directory / "predictions.jsonl").open() as file:
        for clip, n, pred in zip(clips, data["sizes"], map(json.loads, file), strict=True):
            if (clip.split, clip.uid) != (pred["split"], pred["id"]):
                raise ValueError("The recordings and the acoustic lattice are in different orders")
            if pred.get("voice", 1.) < .5:
                yield []
            else:
                window = slice(offset, offset+n)
                frames = [(s[0], list(zip(i, s[1:], strict=True)))
                          for i, s in zip(ids[window].tolist(), logits[window].tolist(), strict=True)]
                yield frames
            offset += n


def hypotheses(directory, clips, tok, width):
    rows = []
    for frames in read_lattice(directory, clips):
        scores = {}
        for path, mass in prefix_beam(frames, width):
            text = tok.decode(path).strip()
            scores[text] = logadd(scores.get(text, -math.inf), mass)
        rows.append(scores)
    return rows


def choose(candidates, weight, bonus):
    return max(candidates, key=lambda h: h["acoustic"] + weight*(h["lm"] + bonus*h["length"]))


def calibrate(clips, rows):
    trials = [(0., 0.)]
    trials += [(w, b) for w in (.025, .05, .1, .2, .4, .8) for b in (0., 2., 4., 6., 8.)]

    def objective(params):
        by_split = defaultdict(list)
        for clip, row in zip(clips, rows, strict=True):
            by_split[clip.split].append(choose(row, *params)["mer"])
        return np.mean([np.mean(x) for x in by_split.values()])

    weight, bonus = min(trials, key=objective)
    return dict(weight=weight, bonus=bonus, validation_pct=100*objective((weight, bonus)),
                acoustic_pct=100*objective((0., 0.)), recordings=len(clips))


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    clips = validation_clips(args.validation) if args.validation else load_clips(args.golden)
    scores = hypotheses(args.input, clips, tok, args.width)
    print("Search", len(clips), "utterances", round(time.monotonic()-start, 2), flush=True)
    candidates = list(dict.fromkeys(text for row in scores for text in row if text))
    model = MobileModel.from_checkpoint(args.model, tok).to("cuda", dtype=torch.bfloat16).eval()
    values, _, _ = rank(model, tok, [("", x) for x in candidates], args.batch)
    lm = dict(zip(candidates, values, strict=True))
    lm[""] = 0.
    rows = []
    for clip, row in zip(clips, scores, strict=True):
        items = []
        for text, score in row.items():
            mer = (int(bool(text)) if clip.split.startswith("halluc_") else
                   compute_normalized_mer(clip.text, text, lang=clip.lang, yue_semantic_parity=False))
            items.append(dict(text=text, acoustic=score, lm=lm[text], length=len(tok.encode(text)), mer=mer))
        rows.append(items)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.validation:
        params = calibrate(clips, rows)
        params["width"] = args.width
        (args.out / "coefficients.json").write_text(json.dumps(params, indent=2))
    else:
        params = json.loads(args.coefficients.read_text())
        if params["width"] != args.width:
            raise ValueError("Use the same beam width as the calibration run")
    print(params, flush=True)
    with (args.out / "alternatives.jsonl").open("w") as file:
        for clip, row in zip(clips, rows, strict=True):
            print(json.dumps(dict(split=clip.split, id=clip.uid, items=row), ensure_ascii=False), file=file)
    for mode, select in (("beam", lambda r: choose(r, 0., 0.)),
                         ("rescored", lambda r: choose(r, params["weight"], params["bonus"])),
                         ("oracle", lambda r: min(r, key=lambda h: h["mer"]))):
        texts = [select(row)["text"] for row in rows]
        write_predictions(args.out / mode, clips, texts, [{}]*len(rows), time.monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("input", "model", "tokenizer", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--validation", type=Path)
    source.add_argument("--golden", type=Path)
    p.add_argument("--coefficients", type=Path)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    opts = p.parse_args()
    if bool(opts.golden) != bool(opts.coefficients):
        p.error("Provide fixed --coefficients only when evaluating --golden.")
    run(opts)
