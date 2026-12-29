#!/usr/bin/env python3
"""Free decoding of complete speech, with acoustic and keyboard contributions isolated.

Usage: python scripts/eval_prefix_ctc.py --pool pool --acoustic sense_small --golden public_eval \
  --checkpoint prefixM/step_000800.pt --out verdict/prefix800 --modes base sound joint
"""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
from time import monotonic

import torch

from eval_ctc_refinement import write_predictions
from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.frame_route import reweight
from songyan_omni.golden import load_clips, load_switch_panel
from songyan_omni.spoken_prefix import SpeechSequence, greedy_path
from train_deliberation import load_models
from train_long_speech import detect, load_detector


@torch.inference_mode()
def evaluate(args):
    draft = load_models(args.pool, args.acoustic)
    if args.checkpoint:
        ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        model = SpeechSequence(draft, ck["spec"]["rank"])
        if ck["spec"] != model.spec:
            raise ValueError("The saved keyboard, vocabulary or audio setup differs from inference")
        model.joiner.load_state_dict(ck["model"])
        print("Step", ck["step"], "Parameters", model.spec["trainable"], flush=True)
    else:
        model = SpeechSequence(draft, 128)
    model.joiner.eval()
    vad = load_detector(args.pool/"voice.pt")
    clips = load_clips(args.golden, per_split=args.per_split) if args.golden else load_switch_panel(args.panel)
    speech = model.s
    predictions = {m: [] for m in args.modes}
    times = Counter()
    passes = Counter()
    diagnostics = []
    begin = monotonic()
    for i in range(0, len(clips), args.batch):
        section = clips[i:i+args.batch]
        start = monotonic()
        raw, sizes, hidden, queries = model.audio([c.load() for c in section], sound=False)
        live = detect(vad, hidden, queries, sizes) >= math.log(.0001/.9999)
        keep = live.tolist()
        times["shared"] += monotonic() - start
        diagnostics.extend(dict(accepted=v) for v in keep)
        if any(m in ("sound", "joint") for m in args.modes):
            start = monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                corrected = raw + model.joiner.acoustic(draft.taps.states, hidden, speech.weight)
            torch.cuda.synchronize()
            times["acoustic"] += monotonic() - start
        for mode, texts in predictions.items():
            start = monotonic()
            frames = corrected if mode in ("sound","joint") else raw
            if mode in ("text", "joint"):
                path, n = greedy_path(frames, torch.as_tensor(sizes, device=raw.device), model.classes, model.history)
                passes[mode] = max(passes[mode], n)
            else:
                path = frames.argmax(-1)
            if not args.checkpoint and not torch.equal(raw.argmax(-1), path):
                raise RuntimeError("The neutral transducer changed at least one frame")
            for y, n, valid in zip(path.tolist(), sizes, keep, strict=True):
                ids = collapse_path(y[:n], speech.destination)
                texts.append(speech.tokenizer.decode(ids).strip() if valid else "")
            times[mode] += monotonic() - start
        if not i or i % (10*args.batch) == 0:
            print("Evaluated", len(diagnostics), "of", len(clips), "max passes", dict(passes),
                  "seconds", round(monotonic()-begin, 1), flush=True)
    draft.close()
    for mode,texts in predictions.items():
        elapsed = times["shared"] + times[mode]
        if mode in ("sound", "joint"):
            elapsed += times["acoustic"]
        write_predictions(args.out/mode, clips, texts, diagnostics, elapsed)
        result = json.loads((args.out/mode/"metrics.json").read_text())
        print(mode, {k: round(v.get("mer_pct",v.get("nonempty",0)),3) for k,v in result["splits"].items()},
              flush=True)
    print("Times", dict(times), "max passes", dict(passes), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("pool","acoustic","out"):
        p.add_argument("--"+name, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--golden", type=Path)
    group.add_argument("--panel", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--modes", nargs="+", choices=("base","text","sound","joint"), default=["joint"])
    p.add_argument("--batch", type=int, default=18)
    p.add_argument("--per-split", type=int, default=0)
    evaluate(p.parse_args())

