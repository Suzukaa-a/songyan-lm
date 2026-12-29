#!/usr/bin/env python3
"""Compare gated and uniform acoustic span scores on a fixed keyboard and speech lattice.

Usage: PYTHONPATH=src python scripts/eval_segment_ranker.py --keyboard DIR --acoustic DIR \
    --input LATTICE --heads MODEL.pt ... --validation CORPUS --out DIR
Use --golden DIR --coefficients FILE to reuse the same evidence scale.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from eval_ctc_blocks import error
from eval_ctc_refinement import validation_clips, write_predictions
from eval_ctc_search import read_lattice
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.golden import load_clips
from songyan_omni.mobile import MobileModel
from songyan_omni.segment_choices import spans
from songyan_omni.segment_ranker import SegmentRanker, collate, evidence
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def pick(blocks, name, scale):
    words = []
    for row in blocks:
        scores = row["base"] + scale*row[name]
        words.append(row["parts"][scores.argmax()])
    return "".join(words).strip()


def calibrate(clips, rows, name):
    def score(scale):
        groups = defaultdict(list)
        for c, record in zip(clips, rows, strict=True):
            groups[c.split].append(error(c, pick(record, name, scale)))
        return float(100*np.mean([np.mean(v) for v in groups.values()]))
    curve = [(scale, score(scale)) for scale in (0., .25, .5, 1., 1.5)]
    return dict(scale=min(curve, key=lambda pair: pair[1])[0], curve=curve)


def load_heads(paths, device):
    models = {}
    params = set()
    for path in paths:
        obj = torch.load(path, weights_only=True, map_location=device)
        net = SegmentRanker(**obj["spec"])
        net.load_state_dict(obj["model"])
        name = path.parent.name
        print("Scoring", name, obj["step"], net.spec, flush=True)
        models[name] = net.to(device).eval()
        params.add((obj["weight"], obj["bonus"]))
    if len(params) != 1:
        raise ValueError("Use one keyboard calibration at a time")
    return models, params.pop()


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    model = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt", tok).to(device, dtype=torch.bfloat16).eval()
    speech = SenseVoiceFeatures(args.acoustic, tok, device, itn=False)
    heads, keyboard = load_heads(args.heads, device)
    clips = validation_clips(args.validation) if args.validation else load_clips(args.golden)
    lattice = iter(read_lattice(args.input, clips))
    rows = []
    names = list(heads) + [k+"_flat" for k, v in heads.items() if v.spec["routing"]]
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        hidden, _, lengths, _ = speech.encode([c.load() for c in batch])
        acoustic = hidden.cpu().numpy()
        tasks = []
        for h, n in zip(acoustic, lengths, strict=True):
            frames = next(lattice)
            if len(frames) != n:
                raise ValueError("Lattice length differs from the speech encoder output")
            record = []
            for indices, options in spans(tok, frames):
                row = dict(parts=[part for part, _, _ in options])
                record.append(row)
                if len(options) == 1:
                    for key in ["base", *names]:
                        row[key] = np.zeros(1)
                else:
                    tasks.append((row, ("", h[indices], [q for _, _, q in options])))
            rows.append(record)
        for j in range(0, len(tasks), args.blocks):
            selected = tasks[j:j+args.blocks]
            data = collate([g for _, g in selected], device)
            observed = evidence(model, data, *keyboard)
            out = dict(base=observed["base"])
            for name, head in heads.items():
                out[name] = head(data, observed)[0]
                if head.spec["routing"]:
                    out[name+"_flat"] = head(data, observed, uniform=True)[0]
            values = torch.stack(list(out.values()), 0).cpu().numpy()
            pos = 0
            for row, (_, _, options) in selected:
                row.update(zip(out, values[:, pos:pos+len(options)], strict=True))
                pos += len(options)
        if i == 0 or len(rows) % (args.batch*20) == 0:
            print("Verified", len(rows), len(clips), round(time.monotonic()-start, 1),
                  round(torch.cuda.max_memory_allocated()/1.e9, 2), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.validation:
        coefficients = {k: calibrate(clips, rows, k) for k in names}
        (args.out/"coefficients.json").write_text(json.dumps(coefficients, indent=2))
    else:
        coefficients = json.loads(args.coefficients.read_text())
    plan = [("base", "base", 0.)]
    for name in names:
        scale = coefficients[name]["scale"]
        print("Scale", name, coefficients[name], flush=True)
        plan.append((name, name, scale))
        if scale != 1.:
            plan.append((name+"_unit", name, 1.))
    for output, name, scale in plan:
        texts = [pick(record, name, scale) for record in rows]
        write_predictions(args.out/output, clips, texts, [{}]*len(clips), time.monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("keyboard", "acoustic", "input", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--heads", nargs="+", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    for name in ("validation", "golden"):
        src.add_argument("--"+name, type=Path)
    p.add_argument("--coefficients", type=Path)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--blocks", type=int, default=16)
    args = p.parse_args()
    if args.golden and not args.coefficients:
        p.error("--golden needs validation coefficients")
    run(args)
