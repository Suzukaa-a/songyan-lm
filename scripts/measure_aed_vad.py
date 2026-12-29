#!/usr/bin/env python3
"""Measure speech coverage without exposing transcripts to the detector.

Usage: python scripts/measure_aed_vad.py --model FireRedVAD/VAD --panels development
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from prepare_commute_audio import CONDITIONS, excerpts


def panel_samples(panels):
    for name, conditions in (("ambient24", ("original", "opus12")),
                             ("street24", ("original", "metro5opus12", "road5opus12")),
                             ("car24", ("original", "close")),
                             ("street24", tuple(c for c in CONDITIONS if not c.endswith("5opus12")))):
        for condition in conditions:
            yield name, condition, excerpts(panels/name, condition)


def measure(detector, samples):
    out = np.zeros((len(samples), 5), dtype=np.float32)
    for i, audio in enumerate(samples):
        pcm = np.rint(audio*32768).clip(-32768, 32767).astype(np.int16)
        result, probabilities = detector.detect((pcm, 16000))
        out[i] = (len(audio), bool(result["timestamps"]), probabilities.max().item(),
                  probabilities.mean().item(), sum(b-a for a,b in result["timestamps"]))
    return out


@torch.inference_mode()
def run(args):
    from fireredasr2s.fireredvad.vad import FireRedVad, FireRedVadConfig
    torch.set_num_threads(1)
    detector = FireRedVad.from_pretrained(str(args.model), FireRedVadConfig(use_gpu=True))
    detector.vad_model.eval()
    args.out.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    for group, cond, clips in panel_samples(args.panels):
        data = measure(detector, clips)
        np.save(args.out/f"{group}_{cond}.npy", data)
        print("Detected", group, cond, "kept", int(data[:, 1].sum()), "of", len(data),
              "elapsed", round(monotonic()-start,1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("model", "panels", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    run(p.parse_args())

