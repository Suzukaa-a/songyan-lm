#!/usr/bin/env python3
"""Measure a Mandarin checkpoint and its token margins on unprompted development audio.

Usage: python scripts/eval_reader_precision.py --reader bilingualReader --experiment lectureTransfer \
    --data sourceDev --dev zhValidation --fleurs fleurs --golden public_eval --panel devNativeM.json \
    --out dev_predictions.npz --checkpoint ordinaryTune/step_002400.pt
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import random
import re
from time import monotonic

import numpy as np
import torch

from eval_mandarin_reader import network, panel
from eval_mandarin_routing import collect
from songyan_omni.train_utils import MelExtractor


class Margins:
    def __init__(self, net):
        self.net = net
        self.gaps = []
        self.live = []

    def __call__(self, step, logits, done):
        if step == 0:
            lang = logits.index_select(1, self.net.lang_rows)
            self.cmn = lang.float().softmax(dim=1)[:, 0]
        if step >= 2:
            top = logits.masked_fill(~self.net.text_rows, -torch.inf).topk(2, dim=-1).values
            self.gaps.append(top[:, 0].float() - top[:, 1].float())
            self.live.append(~done)

    def gap_history(self):
        if not self.gaps:
            return np.empty((len(self.cmn), 0), dtype=np.float32)
        gaps = torch.stack(self.gaps, 1).masked_fill(~torch.stack(self.live, 1), torch.nan)
        return gaps.cpu().numpy()

    def result(self):
        if not self.gaps:
            return torch.stack([self.cmn, *(torch.zeros_like(self.cmn) for _ in range(3))], 1)
        valid = torch.stack(self.live)
        n = valid.sum(0).clamp_min(1)
        gaps = torch.stack(self.gaps)
        return torch.stack([self.cmn, (gaps*valid).sum(0)/n, ((gaps<2.)&valid).sum(0)/n, n], 1)


def sample(cases, drafts, amount):
    valid = []
    rng = random.Random(7127)
    for group in dict.fromkeys(c[-1] for c in cases):
        group_ids = [i for i,c in enumerate(cases) if c[-1] == group]
        selected = rng.sample(group_ids, min(amount, len(group_ids))) if amount else group_ids
        for i in selected:
            text = drafts[i]
            han = sum("\u3400" <= ch <= "\u9fff" for ch in text)
            if not han or (han < 5 and (len(cases[i][0]) >= 15*16000 or re.search("[a-zA-Z]", text))):
                continue
            if not re.search("[佢喺嘅咗冇啲係唔嗰嘢咩嚟咁]", text):
                valid.append(i)
    return sorted(valid, key=lambda i: len(cases[i][0]))


@torch.inference_mode()
def decode(net, cases, batch, amount, drafts, *, short_seconds=None):
    mel = MelExtractor(torch.device("cuda"))
    if short_seconds is None:
        indices = sample(cases, drafts, amount)
    else:
        # A rejected first pass can itself be the short-utterance failure.
        indices = [i for i, case in enumerate(cases) if len(case[0]) < short_seconds*16000]
    print("Candidates", dict(Counter(cases[i][-1] for i in indices)), flush=True)
    start = monotonic()
    results = [""] * len(cases)
    confidence = np.zeros((len(cases), 4), np.float32)
    gaps = np.full((len(cases), 384), np.nan, np.float32)
    for offset in range(0, len(indices), batch):
        ids = indices[offset:offset+batch]
        waves = [cases[i][0] for i in ids]
        audio, lengths = net.features(waves, mel)
        x, mask = net.audio_inputs(audio, lengths, [""]*len(ids))
        margins = Margins(net)
        output = net.generate(x, mask, speech=True, max_new=384, observer=margins)
        for i, hyp in zip(ids, output, strict=True):
            results[i] = hyp
        confidence[ids] = margins.result().cpu().numpy()
        gaps[ids, :len(margins.gaps)] = margins.gap_history()
        if offset % (10*batch) == 0:
            print("Decoding", offset, len(indices), round(monotonic()-start, 1), flush=True)
    return results, confidence, np.sort(indices), gaps


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.22)
    cases, drafts, _ = panel(args)
    net = network(args.reader, args.checkpoint, activations=args.activations, unquantized=args.unquantized)
    output, confidence, indices, gaps = decode(net, cases, args.batch, args.amount, drafts,
                                                short_seconds=args.short_seconds)
    initial = [(len(w), k, s) for (w, _, _, k), s in zip(cases, drafts, strict=True)]
    rows = collect(cases, initial, output)
    keys = np.array([k for n, k, s in initial])
    np.savez_compressed(args.out, keys=keys, values=rows, confidence=confidence, indices=indices,
                        gaps=gaps, output=output)
    for key in dict.fromkeys(keys[indices]):
        ids = indices[keys[indices] == key]
        a, b, c = rows[ids, 5:].mean(0)
        lang, gap, weak, _ = np.median(confidence[ids], axis=0)
        print("Reader", key, len(ids), *(round(float(v), 4) for v in (a, b, c, lang, gap, weak)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("reader", "experiment", "data", "dev", "fleurs", "golden", "panel", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--activations", action="store_true")
    parser.add_argument("--unquantized", action="store_true", help="Measure the same projected vocabulary in BF16 before calibration")
    parser.add_argument("--limit", type=int, default=320)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--amount", type=int, default=0)
    subset.add_argument("--short-seconds", type=float,
                        help="Decode all development audio shorter than this, including non-Han and empty drafts")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.short_seconds is not None and args.short_seconds <= 0:
        parser.error("Supply a positive duration in seconds")
    if args.unquantized and (args.activations or args.checkpoint):
        parser.error("The BF16 reference uses the original projected weights without mobile adapters")
    run(args)

