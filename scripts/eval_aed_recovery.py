#!/usr/bin/env python3
"""Measure free decoding after speech quantization on held recording parents.

Usage: python scripts/eval_aed_recovery.py --source FireRedASR2-AED --calibration cal.pt \
    --train reviewAudio --extension acousticMix --supplement briefSpeech --vectors step_003200.pt
"""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from eval_aed_windows import recognize
from prepare_commute_audio import excerpts
from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from train_mobile_aed_qat import Recordings


def panels(args):
    corpus = Recordings(args.train, args.extension, args.supplement)
    yield "held", [(corpus.pcm[i], *corpus.labels[i][2:]) for i in corpus.held]
    if args.supplement and (args.supplement/"validation").is_dir():
        path = args.supplement/"validation"
        with gzip.open(path/"references.jsonl.gz", "rt") as f:
            labels = list(map(json.loads, f))
        yield "replies", [(x, lang, text) for x, (_, _, lang, text) in
                          zip(excerpts(path, "original"), labels, strict=True)]


@torch.inference_mode()
def measure(args, checkpoint, data):
    start = monotonic()
    guide = AedGuide(args.source, torch.device("cuda"))
    quantize_aed(guide.model, calibration=args.calibration)
    restore_aed_vectors(guide.model, checkpoint, args.calibration)
    enable_aed_activation8(guide.model)
    for panel, rows in data:
        stats = defaultdict(list)
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i+args.batch]
            decoded = recognize(guide, [row[0] for row in batch], args.beam)
            for (_, lang, ref), (hyp, _) in zip(batch, decoded, strict=True):
                units = len(tokenize_for_mer(ref, lang=lang, yue_semantic_parity=False))
                mer = compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False)
                for key in ("all", lang):
                    stats[key].append((mer, units))
                if panel == "replies":
                    stats["1-3" if units <= 3 else "4-7"].append((mer, units))
        for key, values in stats.items():
            errors, units = np.asarray(values).T
            print(panel, checkpoint, key, len(values), "utt", round(100*errors.mean(), 4),
                  "token", round(100*np.average(errors, weights=units), 4),
                  "exact", int((errors == 0).sum()), "elapsed", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("source", "calibration", "train", "extension", "supplement"):
        p.add_argument("--"+name, type=Path, required=name in ("source", "calibration", "train"))
    p.add_argument("--vectors", type=Path, nargs="+", required=True)
    p.add_argument("--beam", type=int, choices=range(1, 5), default=3)
    p.add_argument("--batch", type=int, default=24)
    options = p.parse_args()
    torch.set_num_threads(1)
    data = [(k, sorted(rows, key=lambda x: len(x[0]))) for k, rows in panels(options)]
    for checkpoint in options.vectors:
        measure(options, checkpoint, data)
