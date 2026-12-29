#!/usr/bin/env python3
"""Measure selective language retries on held-out speech, without using text to choose a route.

Usage: PYTHONPATH=src python scripts/eval_acoustic_routing.py --acoustic DIR \
    --tokenizer FILE --probes FILE --golden DIR --out DIR
"""
import argparse
from collections import Counter
from pathlib import Path
import time

import torch

from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.acoustic_prompt import block, statistics, dominant_language
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.golden import load_clips, load_switch_panel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


@torch.inference_mode()
def evaluate(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    probe = torch.load(args.probes, map_location="cuda", weights_only=True)[args.depth]
    if args.validation:
        clips = validation_clips(args.validation)
    else:
        clips = load_switch_panel(args.switch_panel) if args.switch_panel else load_clips(args.golden)
    automatic, routed, details = [], [], []
    first_time = retry_time = retried_seconds = 0.
    choices = Counter()
    for i in range(0, len(clips), args.batch):
        group = clips[i:i+args.batch]
        waves = [c.load() for c in group]
        observed = []
        handle = block(speech.encoder, args.depth).register_forward_hook(
            lambda _m, _x, out: observed.append(statistics(*out[:2])))
        try:
            torch.cuda.synchronize()
            start = time.monotonic()
            h, _, sizes, _ = speech.encode(waves)
        finally:
            handle.remove()
        texts = speech.decode(speech.logits(h), sizes)
        automatic.extend(texts)
        pick = dominant_language(observed[0], probe, args.margin)
        ids = pick.tolist()
        first_time += time.monotonic() - start
        keep = [j for j, lang in enumerate(ids) if lang]
        choices.update(ids)
        if keep:
            start = time.monotonic()
            changed, _, lengths, _ = speech.encode([waves[j] for j in keep], language_ids=pick[keep])
            alternatives = speech.decode(speech.logits(changed), lengths)
            retry_time += time.monotonic() - start
            for j, text in zip(keep, alternatives, strict=True):
                retried_seconds += group[j].seconds
                texts[j] = text
        routed.extend(texts)
        details.extend(dict(language=lang) for lang in ids)
    total = sum(c.seconds for c in clips)
    print("Selection", dict(choices), "speech fraction", round(retried_seconds/total, 4),
          "first", round(first_time, 3), "extra", round(retry_time, 3), flush=True)
    write_predictions(args.out / "auto", clips, automatic, details, first_time)
    write_predictions(args.out / "routed", clips, routed, details, first_time+retry_time)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("acoustic", "tokenizer", "probes", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    for name in ("validation", "golden", "switch-panel"):
        source.add_argument("--"+name, type=Path)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--depth", type=int, default=70)
    p.add_argument("--margin", type=float, default=.2)
    evaluate(p.parse_args())
