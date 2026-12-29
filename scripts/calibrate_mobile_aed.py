#!/usr/bin/env python3
"""Fit mobile W4 encoder matrices using public training audio only.

Usage: python scripts/calibrate_mobile_aed.py --source FireRedASR2-AED \
    --train reviewAudio --out acoustic.pt --preflight
Run without --preflight to store the exact codes used for export and decoding.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from prepare_commute_audio import excerpts
from songyan_omni.aed_quant import fit_projection
from songyan_omni.cross_tokenizer import FireRedAcoustics


def examples(train, count):
    # Each observation comes from one original recording. Reserve the first
    # tenth of shuffled recordings for model selection across fitting runs.
    with gzip.open(train/"references.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    pcm = excerpts(train, "original")
    if len(rows) != len(pcm) or len(set(r[1] for r in rows)) != len(rows):
        raise ValueError("Expected one training segment per parent recording")
    reserved = len(rows)//10
    if count > len(rows)-reserved:
        raise ValueError("Not enough distinct training recordings")
    ids = list(range(reserved, reserved+count))
    print("Calibration", count, "languages", dict(Counter(rows[i][2] for i in ids)),
          "seconds", round(sum(len(pcm[i]) for i in ids)/16000, 2), flush=True)
    return pcm, sorted(ids, key=lambda i: len(pcm[i]))


def projections(model):
    for name, layer in model.named_modules():
        if not name.startswith("encoder."):
            continue
        if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv1d) and layer.kernel_size == (1,):
            if layer.weight.shape[1] % 32 == 0:
                yield name+".weight", layer


@torch.no_grad()
def moments(guide, layers, audio, ids, batch):
    grams = {}
    handles = []
    start = monotonic()

    def observer(name):
        def observe(layer, args):
            x = args[0].detach()
            if isinstance(layer, nn.Conv1d):
                x = x.transpose(1, 2)
            x = x.reshape(-1, x.shape[-1]).float()
            if name not in grams:
                grams[name] = x.T @ x
            else:
                grams[name].addmm_(x.T, x)
        return observe

    try:
        for name, layer in layers.items():
            handles.append(layer.register_forward_pre_hook(observer(name)))
        for start_row in range(0, len(ids), batch):
            indices = ids[start_row:start_row+batch]
            guide.encode([audio[i] for i in indices])
            if start_row % (batch*8) == 0:
                print("Observed", start_row+len(indices), "layers", len(grams),
                      "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                      "seconds", round(monotonic()-start, 2), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return grams


@torch.no_grad()
def calibrate(args):
    torch.set_num_threads(1)
    audio, ids = examples(args.train, min(args.count, 24) if args.preflight else args.count)
    guide = FireRedAcoustics(args.source, torch.device("cuda"))
    layers = dict(projections(guide.model))
    if args.preflight:
        # Exercise every distinct input dimension and both convolution and linear projections.
        seen = set()
        sample = {}
        for name, layer in layers.items():
            key = type(layer), layer.weight.shape[1]
            if key not in seen:
                sample[name] = layer
                seen.add(key)
        layers = sample
    print("Fitting", len(layers), "encoder matrices", "error feedback", not args.no_feedback, flush=True)
    grams = moments(guide, layers, audio, ids, args.batch)
    start = monotonic()
    packed, ratios = {}, {}
    for i, (key, layer) in enumerate(layers.items(), 1):
        gram = grams.pop(key)
        gram = (gram+gram.T)*.5
        gram.div_(gram.diagonal().mean().clamp_min(1e-9))
        raw = layer.weight.flatten(1).float()
        codes, scales, losses = fit_projection(raw, gram, feedback=not args.no_feedback, steps=args.refit_steps)
        if not torch.isfinite(losses).all():
            raise ValueError(f"Nonfinite weight error at {key}")
        ratios[key] = float(losses[1] / losses[0].clamp_min(1.e-12))
        packed[key] = codes.cpu(), scales.cpu()
        if i % 10 == 0 or i == len(layers) or args.preflight:
            print("Fitted", i, key, "ratio", round(ratios[key], 4), "mean",
                  round(np.mean(list(ratios.values())), 4), "seconds", round(monotonic()-start, 2), flush=True)
    if not args.preflight:
        out = args.out
        tmp = out.with_suffix(".partial")
        torch.save(dict(projections=packed, ratios=ratios, calibration_rows=ids,
                        feedback=not args.no_feedback, steps=args.refit_steps), tmp)
        tmp.replace(out)
        print("Saved", out, out.stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("source", "train", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--refit-steps", type=int, default=8)
    p.add_argument("--no-feedback", action="store_true")
    p.add_argument("--preflight", action="store_true")
    calibrate(p.parse_args())
