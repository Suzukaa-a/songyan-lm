#!/usr/bin/env python3
"""Measure the unprompted encoder with routed, averaged or interchanged speech experts.

Usage: python scripts/eval_routed_acoustic.py --pool pool --acoustic sense_small \
  --golden public_eval --checkpoint turnRouted/step_001400.pt --out verdict/turnRouted
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from time import monotonic

import torch

from analyze_unified_csw import analyze
from eval_ctc_refinement import write_predictions
from songyan_omni.golden import load_clips
from songyan_omni.routed_acoustic import SpeechExperts, acoustic_forward
from train_deliberation import load_models
from train_long_speech import detect, load_detector


@contextmanager
def routes(experts, mode):
    handles = []
    if mode in ("shared", "swap"):
        if not experts.spec["routed"]:
            raise ValueError("Cannot exchange routes on the dense control")

        def intervene(_gate, _states, scores):
            return scores.flip(-1) if mode == "swap" else scores * 0.

        handles = [b.gate.register_forward_hook(intervene) for b in experts.blocks]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def run(args):
    draft = load_models(args.pool, args.acoustic)
    detector = load_detector(args.pool/"voice.pt")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    experts = SpeechExperts(**state["spec"])
    experts.load_state_dict(state["model"])
    experts.eval().cuda()
    print("Step", state["step"], "spec", experts.spec, flush=True)
    clips = load_clips(args.golden)
    output = {}
    for mode in args.modes:
        start = monotonic()
        texts, diagnostics = [], []
        with routes(experts, mode), experts.attach(draft.speech.encoder) as predictions:
            for i in range(0, len(clips), args.batch):
                batch = clips[i:i+args.batch]
                predictions.clear()
                raw, sizes, hidden, queries = acoustic_forward(draft, [clip.load() for clip in batch])
                accept = detect(detector, hidden, queries, sizes) >= math.log(.0001/.9999)
                hyps = draft.speech.decode(raw, sizes)
                for valid, text in zip(accept.tolist(), hyps, strict=True):
                    diagnostics.append(dict(accepted=valid))
                    texts.append(text if valid else "")
        write_predictions(args.out/mode, clips, texts, diagnostics, monotonic()-start)
        output[mode] = {(c.split, c.uid): t for c, t in zip(clips, texts, strict=True)}
    draft.close()
    result = analyze(clips, output)
    (args.out/"switches.json").write_text(json.dumps(result, indent=2))
    for name, block in result.items():
        for mode in args.modes:
            row = block[mode]
            print(name, mode, {k: row[k] for k in ("mer", "span_exact", "switch_exact", "sentence_exact")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pool", "acoustic", "golden", "checkpoint", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=18)
    parser.add_argument("--modes", nargs="+", choices=("normal", "shared", "swap"), default=["normal"])
    run(parser.parse_args())
