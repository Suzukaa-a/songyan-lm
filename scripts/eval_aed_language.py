#!/usr/bin/env python3
"""Measure long English recognition and code-switch routing on unlabeled audio.

Usage: python scripts/eval_aed_language.py --source FireRedASR2-AED --calibration cal.pt \
    --vectors step_001000.pt --panels development --mode ctc --label NormWords
"""
from argparse import ArgumentParser
from time import monotonic
from pathlib import Path
import re

import numpy as np
import soundfile as sf
import torch

from fit_aed_english_route import long_form
from train_mobile_aed_qat import attach
from songyan_omni.aed_quant import quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    started = monotonic()

    def prepare(model):
        quantize_aed(model, calibration=args.calibration)
        restore_aed_vectors(model, args.vectors, args.calibration)

    if args.mode == "ctc":
        guide = AedGuide(args.source, torch.device("cuda"))
        prepare(guide.model)
        attach(guide, True)

        def predict(waves):
            return guide.transcribe_ctc(waves, None)
    else:
        from clean_and_distill_phase1 import _build_firered_transcribe_fn
        predict = _build_firered_transcribe_fn(str(args.source), args.batch, beam_size=3, prepare=prepare)

    for name, files in long_form(args.panels):
        if args.mode == "decoder" and name != "en":
            continue
        pool = []
        for i, path, n in files:
            if name == "dialogue" and n <= 35*16000:
                continue
            x, rate = sf.read(path, dtype="float32")
            if rate!=16000 or x.ndim!=1 or len(x)!=n:
                raise ValueError("Expected original mono speech")
            pool.extend((i, clip) for clip in np.array_split(x, (n+35*rate-1)//(35*rate)))
        indices, sizes, hypotheses = [], [], []
        pool.sort(key=lambda entry: len(entry[1]))
        for offset in range(0, len(pool), args.batch):
            ids, waves = zip(*pool[offset:offset+args.batch])
            indices.extend(ids)
            sizes.extend(map(len, waves))
            hypotheses.extend(predict(list(waves)))
            if offset % (10*args.batch) == 0:
                print("Decoded", name, len(hypotheses), len(pool), round(monotonic()-started,1), flush=True)
        latin = [len(re.findall("[A-Za-z]", h)) for h in hypotheses]
        han = [len(re.findall("[\u3400-\u9fff]", h)) for h in hypotheses]
        automatic = (np.asarray(latin)>=32) & (np.asarray(han)==0)
        np.savez_compressed(args.panels/f"{args.label}_{name}.npz",
                            ids=indices, lengths=sizes, text=hypotheses, alphabetic=latin, han=han)
        print("Scored", name, len(hypotheses), "English", int(automatic.sum()), "seconds",
              round(monotonic()-started,1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("source", "calibration", "vectors", "panels"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--mode", choices=("ctc", "decoder"), required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--label", required=True)
    run(p.parse_args())
