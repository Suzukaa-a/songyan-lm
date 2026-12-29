#!/usr/bin/env python3
"""Compare speech rejection without cutting or changing any test recording.

Usage: PYTHONPATH=src python scripts/eval_independent_voice.py --model VAD \
    --golden GOLD --validation DIR --out DIR --systems DIR ...
"""
import argparse
from pathlib import Path
import json
from time import monotonic

import numpy as np
import torch

from eval_ctc_refinement import validation_clips
from songyan_omni.golden import load_clips, score


@torch.inference_mode()
def run(args):
    from fireredvad import FireRedVad, FireRedVadConfig
    start = monotonic()
    detector = FireRedVad.from_pretrained(str(args.model), FireRedVadConfig(use_gpu=True))
    args.out.mkdir(exist_ok=True, parents=True)
    for key, clips in (("development", validation_clips(args.validation)), ("golden", load_clips(args.golden))):
        peaks, keep = [], []
        for i, c in enumerate(clips):
            samples = np.rint(c.load()*32768.).clip(-32768, 32767).astype(np.int16)
            result, p = detector.detect(samples)
            keep.append(bool(result["timestamps"]))
            peaks.append(float(p.max()))
            if not (i+1) % 400:
                print(key, i+1, round(monotonic()-start, 1), flush=True)
        np.savez(args.out/(key+".npz"), peaks=peaks, keep=keep)
        speaking = np.asarray([bool(c.text.strip()) for c in clips])
        decisions = dict(default=np.asarray(keep), weak=np.asarray(peaks) >= .1,
                         peak=np.asarray(peaks) >= .4)
        if key == "golden" and args.voice:
            internal = np.load(args.voice) >= .0001
            decisions.update(current=internal, combined=internal & decisions["weak"])
        for name, passed in decisions.items():
            rejected = speaking & ~passed
            print(key, name, "speech", speaking.sum(), "missed", rejected.sum(),
                  "accepted negatives", (~speaking & passed).sum())
        if key != "golden":
            continue
        records = {}
        for system in args.systems:
            with (system/"predictions.jsonl").open() as f:
                outputs = {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, f)}
            texts = [outputs[c.split, c.uid] for c in clips]
            for name, valid in decisions.items():
                selected = [t if v else "" for t,v in zip(texts, valid, strict=True)]
                stats = score(clips, selected)
                records[str(system)+" "+name] = stats
                mistakes = sum(v.get("nonempty", 0) for v in stats["splits"].values())
                print(system, name, round(stats["clean7_mer_pct"], 4), mistakes, flush=True)
        (args.out/"analysis.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "golden", "validation", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--voice", type=Path)
    p.add_argument("--systems", type=Path, nargs="+", required=True)
    run(p.parse_args())
