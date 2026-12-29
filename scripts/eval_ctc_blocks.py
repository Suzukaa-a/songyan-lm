#!/usr/bin/env python3
"""Rerank a sparse CTC lattice in local windows and measure recoverable errors.

Usage: PYTHONPATH=src python scripts/eval_ctc_blocks.py --model FILE --tokenizer FILE \
    --input DIR --validation CORPUS --out DIR [--width 12 --min-frames 40]
Use --golden DIR --coefficients FILE to evaluate frozen validation settings.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from eval_ctc_refinement import validation_clips, write_predictions
from eval_ctc_search import read_lattice, choose
from eval_unified_typing import rank
from songyan_omni.ctc_beam import block_candidates, windows
from songyan_omni.ctc_ranking import PREFIX
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def transcript(blocks, weight, bonus):
    return "".join(choose(b, weight, bonus)["text"] for b in blocks).strip()


def error(clip, text):
    if clip.split.startswith("halluc_"):
        return int(bool(text))
    return compute_normalized_mer(clip.text, text, lang=clip.lang, yue_semantic_parity=False)


def recoverable(clip, blocks):
    """Reference-guided diagnostic only. A single forward sweep gives an attainable path,
    not the exact optimum across the Cartesian product of all block alternatives.
    """
    best = [choose(b, 0., 0.)["text"] for b in blocks]
    for i, block in enumerate(blocks):
        left, right = "".join(best[:i]), "".join(best[i+1:])
        best[i] = min((h["text"] for h in block), key=lambda t: error(clip, (left+t+right).strip()))
    return "".join(best).strip()


def calibrate(clips, rows):
    cached = {}

    def objective(pair):
        by_split = defaultdict(list)
        for i, (clip, blocks) in enumerate(zip(clips, rows, strict=True)):
            text = transcript(blocks, *pair)
            if (i, text) not in cached:
                cached[i, text] = error(clip, text)
            by_split[clip.split].append(cached[i, text])
        return np.mean([np.mean(x) for x in by_split.values()])

    trials = [(0., 0.)] + [(w, b) for w in (.025, .05, .1, .2, .4, .8) for b in (0., 2., 4., 6., 8.)]
    weight, bonus = min(trials, key=objective)
    return dict(weight=weight, bonus=bonus, validation_pct=100*objective((weight, bonus)),
                acoustic_pct=100*objective((0., 0.)), recordings=len(clips))


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    clips = validation_clips(args.validation) if args.validation else load_clips(args.golden)
    setup = dict(width=args.width, min_frames=args.min_frames, context=args.context, speech_lm=args.speech_lm)
    if args.max_gap:
        setup["max_gap"] = args.max_gap
    if args.language_strength:
        setup["language_strength"] = args.language_strength
    if args.golden:
        coefficients = json.loads(args.coefficients.read_text())
        # Earlier calibration files predate conditional transcription.
        coefficients["setup"].setdefault("speech_lm", False)
        if coefficients["setup"] != setup:
            raise ValueError("Search settings differ from calibration")
    groups = [list(windows(block_candidates(f, tok.decode, args.width, args.min_frames), args.context))
              for f in read_lattice(args.input, clips)]
    if args.max_gap:
        for row in groups:
            for block in row:
                cutoff = max(a for _, a, _ in block)-args.max_gap
                block[:] = [entry for entry in block if entry[1] >= cutoff]
    print("Blocks", dict(Counter(map(len, groups))), round(time.monotonic()-start, 1), flush=True)
    texts = list(dict.fromkeys(s for g in groups for b in g for _, _, s in b if s or args.speech_lm))
    model = MobileModel.from_checkpoint(args.model, tok).to("cuda", dtype=torch.bfloat16).eval()
    if args.disable_language_gate:
        count = sum(layer.moe.language_gate is not None for layer in model.net.layers)
        if not count:
            raise ValueError("This checkpoint has no language-conditioned router")
        for layer in model.net.layers:
            layer.moe.language_gate = None
        print("Disabled language adjustments in", count, "layers", flush=True)
    prefix = PREFIX if args.speech_lm else ""
    values, _, _ = rank(model, tok, [(prefix, s) for s in texts], args.batch, conditional=args.speech_lm,
                        language_strength=args.language_strength)
    scores = {s: (v, len(tok.encode(s))) for s, v in zip(texts, values, strict=True)}
    if not args.speech_lm:
        scores[""] = (0., 0)
    rows = [[[dict(text=part, acoustic=a, lm=scores[s][0], length=scores[s][1])
              for part, a, s in b] for b in g] for g in groups]
    args.out.mkdir(exist_ok=True, parents=True)
    if args.validation:
        coefficients = dict(calibrate(clips, rows), setup=setup)
        (args.out / "coefficients.json").write_text(json.dumps(coefficients, indent=2))
    print(coefficients, flush=True)
    for mode, select in (("beam", lambda _, r: transcript(r, 0., 0.)),
                         ("rescored", lambda _, r: transcript(r, coefficients["weight"], coefficients["bonus"])),
                         ("recoverable", recoverable)):
        texts = [select(c, r) for c, r in zip(clips, rows, strict=True)]
        write_predictions(args.out / mode, clips, texts, [{}]*len(rows), time.monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("input", "model", "tokenizer", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--validation", type=Path)
    source.add_argument("--golden", type=Path)
    p.add_argument("--coefficients", type=Path)
    p.add_argument("--speech-lm", action="store_true")
    p.add_argument("--disable-language-gate", action="store_true", help="Ablate only the MoE language preference")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--language-strength", type=float, default=0., help="Discount the script prior when scoring speech")
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--min-frames", type=int, default=40)
    p.add_argument("--context", type=int, default=18)
    p.add_argument("--max-gap", type=float, default=0., help="Skip paths this far below the best acoustic log mass")
    args = p.parse_args()
    if not 0. <= args.language_strength <= 1.:
        p.error("Language strength must be between zero and one")
    if args.min_frames < 1 or args.width < 1 or args.context < 0:
        p.error("Use positive block and beam sizes and a nonnegative context length")
    if not 0 <= args.max_gap < float("inf"):
        p.error("Use a finite nonnegative path gap")
    if args.golden and not args.coefficients:
        p.error("Golden evaluation needs calibrated coefficients")
    run(args)
