#!/usr/bin/env python3
"""Measure which acoustic layers a mobile student can skip using training transcripts.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/profile_encoder_depth.py \
  --model FILE --tokenizer FILE --speech DIR --remove 6 --out FILE
"""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from songyan_omni.encoder_depth import EncoderDepth
from songyan_omni.mobile import MobileModel, speech_targets
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import SpeechStream


def collect(stream, tok, batches, device):
    result = []
    for _ in range(batches):
        waves, refs, _, ctx = stream.batch()
        result.append((waves, *speech_targets(tok, refs, ctx, device)))
    return result


@torch.no_grad()
def score(model, mel, batches, omitted):
    depth = EncoderDepth(model, omitted)
    depth.set_progress(1, 1)
    try:
        ce, count = 0., 0
        for waves, ids, ix, target in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory, _, _ = model.from_audio(waves, mel)
                result = model.net(ids, audio_memory=memory, return_logits=False)
                logits = model.logits(result["hidden"].flatten(0, 1).index_select(0, ix))
            ce += cross_entropy(logits, target, reduction="sum")
            count += len(target)
        return float(ce / count)
    finally:
        depth.close()


def main():
    ap = argparse.ArgumentParser()
    for key in ("model", "tokenizer", "speech", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--batches", type=int, default=12)
    ap.add_argument("--remove", type=int, default=6)
    ap.add_argument("--seed", type=int, default=963179)
    args = ap.parse_args()
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    stream = SpeechStream(args.speech, args.batch, seed=args.seed, workers=4, concat=0., silence=0.,
                          hotwords=0., dense_csw=.55,
                          speech_shares=dict(cmn=25, csw=25, en=25, regional_cmn=5, yue=20))
    try:
        fit = collect(stream, tok, args.batches, device)
        held = collect(stream, tok, args.batches, device)
        print("Calibration speech", dict(stream.counts), dict(stream.sources), flush=True)
    finally:
        stream.close()
    model = MobileModel.from_checkpoint(args.model, tok).eval().cuda()
    mel = MelExtractor(device)
    original = model.spec["indices"]
    protected = [original[i] for i in model.net.cfg.audio_fusion_layers]
    if not 0 < args.remove <= len(original)-len(protected):
        ap.error("Keep at least the fusion layers")
    choices = set(original) - set(protected)
    omit, rounds = [], []
    base = dict(fit=score(model, mel, fit, []), held=score(model, mel, held, []))
    print("Original", base, "taps", protected, flush=True)
    for _ in range(args.remove):
        losses = {i: score(model, mel, fit, [*omit, i]) for i in sorted(choices)}
        selected = min(losses, key=losses.get)
        choices.remove(selected)
        omit.append(selected)
        record = dict(layer=selected, fit=losses[selected], held=score(model, mel, held, omit), candidates=losses)
        rounds.append(record)
        print("Removed", omit, "fit", record["fit"], "held", record["held"], flush=True)
    report = dict(indices=original, taps=protected, baseline=base, removed=omit, rounds=rounds)
    args.out.write_text(json.dumps(report, indent=2))
    print("Peak MB", torch.cuda.max_memory_allocated()/1e6)


if __name__ == "__main__":
    main()

