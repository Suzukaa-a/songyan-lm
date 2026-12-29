#!/usr/bin/env python3
"""Estimate per-language changes to an encoder layer and select them on independent speech.

Usage: PYTHONPATH=src python scripts/calibrate_acoustic_prompt.py --acoustic DIR --speech DIR \
  --tokenizer FILE --probes probes.pt --depth 26 --out DIR
"""

import argparse
import json
from pathlib import Path

import torch

from eval_ctc_refinement import validation_clips
from songyan_omni.acoustic_prompt import block, statistics, DelayedPrompt
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream


@torch.inference_mode()
def main(args):
    corpus = SpeechStream(args.speech, args.batch, seed=423514, workers=4, silence=0., concat=0.,
                          hotwords=0., dense_csw=.4, limit_seconds=18.,
                          speech_shares=dict(cmn=25, csw=31, en=24, regional_cmn=5, yue=15))
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    probe = torch.load(args.probes, map_location="cuda", weights_only=True)[args.depth]
    layer = block(speech.encoder, args.depth)
    # Only the four query vectors and a time average are stored. No model transcript is a target.
    seen = []
    hook = layer.register_forward_hook(lambda _m, _x, out: seen.append(statistics(*out[:2])))
    try:
        for _ in range(args.batches):
            waves = corpus.batch()[0]
            for cue in speech.prompts:
                speech.query[0].copy_(cue)
                speech.encode(waves)
    finally:
        corpus.close()
        hook.remove()
    speech.query[0].copy_(speech.prompts[0])
    means = torch.stack([torch.cat(seen[i::4]).mean(0) for i in range(4)])
    shifts = means - means[:1]
    router = DelayedPrompt(args.depth, probe, shifts)
    clips = validation_clips(args.speech)
    costs = torch.zeros(4, 4)
    counts = torch.zeros(4)
    choices = []
    for cue in range(4):
        def force(module, inputs, output):
            changed, pick = router.transform(*output[:2], force=cue)
            choices.extend(pick.tolist())
            return (changed, *output[1:])

        choices.clear()
        hook = layer.register_forward_hook(force)
        texts = []
        for start in range(0, len(clips), args.batch):
            batch = clips[start:start+args.batch]
            h, _, lengths, _ = speech.encode([c.load() for c in batch])
            texts.extend(speech.decode(speech.logits(h), lengths))
        hook.remove()
        for clip, predicted, text in zip(clips, choices, texts, strict=True):
            if cue == 0:
                counts[predicted] += 1
            costs[predicted, cue] += compute_normalized_mer(
                clip.text, text, lang=clip.lang, yue_semantic_parity=False)
    assignment = costs.argmin(1)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(depth=args.depth, probe=probe.cpu(), shifts=shifts[assignment].cpu()), args.out/"prompt.pt")
    report = dict(depth=args.depth, means=means.square().mean(2).sqrt().tolist(),
                  delta=shifts.square().mean(2).sqrt().tolist(), labels=["auto", "zh", "en", "yue"],
                  predicted=counts.tolist(), per_group=(100*costs/counts[:, None].clamp_min(1.)).tolist(),
                  selection=assignment.tolist(), validation_pct=(100*costs.amin(1).sum()/counts.sum()).item(),
                  original_pct=(100*costs[:, 0].sum()/counts.sum()).item())
    (args.out/"calibration.json").write_text(json.dumps(report, indent=2))
    print("Layer", args.depth, report["selection"], report["original_pct"], report["validation_pct"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("speech", "acoustic", "tokenizer", "probes", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--depth", type=int, default=26)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--batches", type=int, default=20)
    main(p.parse_args())
