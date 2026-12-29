#!/usr/bin/env python3
"""Choose a second acoustic prompt using only the first pass's speech evidence.

Usage: PYTHONPATH=src python scripts/eval_review_policy.py --route FILE --acoustic DIR \
  --tokenizer FILE --input DIR --validation DIR --out DIR
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch

from eval_ctc_refinement import validation_clips, write_predictions
from eval_prompt_peaks import language_choices
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps, FrameRoute, reweight
from songyan_omni.golden import load_clips
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


@torch.inference_mode()
def run(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    payload = torch.load(args.route, map_location="cpu", weights_only=True)
    head = FrameRoute(**payload["spec"]["middle"])
    head.load_state_dict({k[7:]: v for k, v in payload["model"].items() if k.startswith("middle.")})
    head.cuda().eval()
    taps = AcousticTaps(speech.encoder, head.spec["depths"])
    clips = validation_clips(args.validation) if args.validation else load_clips(args.golden)
    def prior(key):
        with (args.input/key/"predictions.jsonl").open() as f:
            p = {(r["split"], r["id"]): r for r in map(json.loads, f)}
        return [p[c.split,c.uid] for c in clips]
    plain, biased = prior("offset"), prior("prompt")
    start = monotonic()
    active = [i for i, item in enumerate(plain) if item["views"] > 1]
    picks = [0]*len(clips)
    for j in range(0, len(active), 16):
        ids = active[j:j+16]
        h, _, sizes, _ = speech.encode([clips[i].load() for i in ids])
        route = head(taps.states, sizes)
        raw = reweight(speech.logits(h), speech.languages, route)
        labels = language_choices(raw, route, speech.languages, sizes)
        for i, choice in zip(ids, labels.tolist(), strict=True):
            picks[i] = choice
    taps.close()
    text = [b["hyp"] if pick == 1 else a["hyp"] for a,b,pick in zip(plain,biased,picks,strict=True)]
    print("Review decisions", Counter(picks), "by split", Counter(c.split for c,p in zip(clips,picks) if p == 1))
    write_predictions(args.out, clips, text, [dict(prompt=p) for p in picks], monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "acoustic", "route", "input", "out"):
        p.add_argument("--"+k, required=True, type=Path)
    s = p.add_mutually_exclusive_group(required=True)
    s.add_argument("--validation", type=Path)
    s.add_argument("--golden", type=Path)
    run(p.parse_args())
