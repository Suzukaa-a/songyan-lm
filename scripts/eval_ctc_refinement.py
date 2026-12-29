#!/usr/bin/env python3
"""Evaluate frame-level correction and voice rejection separately on the same complete recordings.

Usage: PYTHONPATH=src python scripts/eval_ctc_refinement.py --model KEYBOARD.pt \
    --tokenizer FILE --acoustic DIR --golden DIR --out DIR [--refiner REFINER.pt]
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from songyan_omni.ctc_refinement import SenseVoiceFeatures, SpeechRefiner
from songyan_omni.ctc_choices import constrain
from songyan_omni.acoustic_prompt import DelayedPrompt
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.golden import load_clips, load_switch_panel, score
from songyan_omni.utterance import development_clips


def write_predictions(out, clips, texts, diagnostics, elapsed):
    out.mkdir(exist_ok=True, parents=True)
    with (out / "predictions.jsonl").open("w") as f:
        for clip, text, d in zip(clips, texts, diagnostics, strict=True):
            print(json.dumps(dict(split=clip.split, id=clip.uid, hyp=text, **d), ensure_ascii=False), file=f)
    report = score(clips, texts)
    report["seconds"] = elapsed
    report["rtf"] = elapsed / sum(c.seconds for c in clips)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(out, report.get("clean7_mer_pct"),
          sum(v.get("nonempty", 0) for v in report["splits"].values()), "nonempty", flush=True)


def validation_clips(root):
    if (root / "clips.jsonl").is_file():
        return load_switch_panel(root)
    return [c for c in development_clips(root, independent=True) if c.split.startswith("short_") and c.text.strip()]


def open_speech(directory, refiner_path, keyboard, tok, **options):
    if refiner_path:
        payload = torch.load(refiner_path, map_location="cpu", weights_only=True)
        options["itn"] = options.get("itn", True) and payload.get("itn", True)
        refiner = SpeechRefiner(**payload["spec"])
        refiner.load_state_dict(payload["model"], strict=True)
    else:
        refiner = SpeechRefiner(keyboard.net.cfg.d_model)
    speech = SenseVoiceFeatures(directory, tok, torch.device("cuda"), **options)
    return speech, refiner.eval().cuda()


def recognize(speech, refiner, keyboard, waves, check_neutral=False, intervention=None):
    frames, queries, lengths, choice = speech.encode(waves, refiner.prompt)
    raw = speech.logits(frames)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        corrected, voice, _, _ = refiner(keyboard, frames, queries, lengths, speech.ids, raw,
                                          intervention=intervention)
    baseline = speech.decode(raw, lengths) if check_neutral else None
    values = speech.logits(corrected)
    if refiner.spec["shortlist"]:
        values = constrain(raw, values)
    del raw
    texts = speech.decode(values, lengths)
    if baseline is not None and texts != baseline:
        raise RuntimeError("The initial residual changed the acoustic output")
    probs = choice.softmax(-1).tolist() if choice is not None else [None]*len(waves)
    return values, lengths, texts, voice.float().sigmoid().tolist(), probs


@torch.inference_mode()
def evaluate(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    keyboard = MobileModel.from_checkpoint(args.model, tok).eval().cuda()
    speech, refiner = open_speech(args.acoustic, args.refiner, keyboard, tok,
                                   language=args.language, itn=not args.no_itn)
    if args.mandarin_prior:
        speech.query[0].lerp_(speech.prompts[1], args.mandarin_prior)
    if args.delayed:
        gate = DelayedPrompt.load(args.delayed, speech.device).eval()
        gate.attach(speech.encoder)
    if args.validation:
        clips = validation_clips(args.validation)
    else:
        clips = load_switch_panel(args.switch_panel) if args.switch_panel else load_clips(args.golden)
    sparse = []
    start = time.monotonic()
    diagnostics, predictions = [], defaultdict(list)
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        waves = [clip.load() for clip in batch]
        if args.pad_ms:
            waves = [np.pad(w, 16*args.pad_ms) for w in waves]
        values, lengths, texts, probabilities, prompts = recognize(
            speech, refiner, keyboard, waves, not args.refiner, args.intervention)
        if args.lattice:
            top, rows = values[:, :, 1:].topk(args.lattice, dim=-1)
            ids = speech.ids[rows+1]
            # Subtract a per-frame offset before rounding for compact storage.
            relative = torch.cat((values[:, :, :1], top), -1) - top[:, :, :1]
            for k, n in enumerate(lengths):
                sparse.append((ids[k, :n].cpu().numpy().astype(np.uint16),
                               relative[k, :n].half().cpu().numpy()))
        del values
        for text, prob, mix in zip(texts, probabilities, prompts, strict=True):
            diagnostics.append({"voice": prob} if args.refiner else {})
            if mix is not None:
                diagnostics[-1]["prompt"] = mix
            predictions["raw"].append(text)
            if args.refiner:
                predictions["vad"].append(text if prob >= .5 else "")
        if i % (10*args.batch) == 0:
            print(i+len(batch), "of", len(clips), round(time.monotonic()-start, 2), flush=True)
    for name, texts in predictions.items():
        out = args.out if name == "vad" or not args.refiner else args.out.with_name(args.out.name + "_raw")
        write_predictions(out, clips, texts, diagnostics, time.monotonic()-start)
    if sparse:
        np.savez(args.out / "lattice.npz", sizes=[len(x) for x, _ in sparse],
                 ids=np.concatenate([x for x, _ in sparse]), scores=np.concatenate([s for _, s in sparse]))
    print("Peak GB", torch.cuda.max_memory_allocated()/1.e9)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "tokenizer", "acoustic", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--golden", type=Path)
    group.add_argument("--validation", type=Path)
    p.add_argument("--lattice", type=int, default=0, help="Store this many nonblank alternatives per frame.")
    group.add_argument("--switch-panel", type=Path)
    p.add_argument("--refiner", type=Path)
    p.add_argument("--delayed", type=Path)
    p.add_argument("--mandarin-prior", type=float, default=0.)
    p.add_argument("--pad-ms", type=int, default=0)
    p.add_argument("--language", choices=["auto", "zh", "en", "yue"], default="auto")
    p.add_argument("--no-itn", action="store_true")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--intervention", choices=["swap", "uniform"])
    evaluate(p.parse_args())
