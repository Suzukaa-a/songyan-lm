#!/usr/bin/env python3
"""Score the same short speech hypotheses on two or more frame offsets.

Usage: PYTHONPATH=src python scripts/eval_frame_offsets.py --keyboard DIR --route FILE \
  --acoustic DIR --validation DIR --out DIR
For full evaluation supply --golden DIR --baseline DIR --voice FILE.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from eval_ctc_refinement import validation_clips, write_predictions
from eval_unified_typing import rank
from songyan_omni.ctc_beam import prefix_beam, path_likelihoods
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps, FrameRoute, reweight
from songyan_omni.golden import load_clips
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def alternatives(x, sizes, width):
    scores, labels = x[:, :, 1:].topk(8, dim=-1)
    values = torch.cat((x[:, :, :1], scores), dim=2) - scores[:, :, :1]
    for n, ids, row in zip(sizes, (labels+1).tolist(), values.tolist(), strict=True):
        # A confident separator has only the blank. Keep its frame so runs do not merge.
        frames = [(s[0], [] if s[0] > 8. else [(k, v) for k, v in zip(w, s[1:]) if v >= -8.])
                  for w, s in zip(ids[:n], row[:n], strict=True)]
        paths = prefix_beam(frames, width)
        # Approximate the local normalizer with exactly the rows retained on device.
        z = sum(max(0., s[0])+math.log(sum(math.exp(w-max(0.,s[0])) for w in s)) for s in row[:n])
        yield [p for p, _ in paths], (z-paths[0][1])/max(1,len(paths[0][0]))


def round_acoustic_weights(speech, recipe, calibration=None):
    """Estimate weight error alone. Native kernels additionally round activations."""
    def apply(w, bits):
        rows = w.float().view(-1, 32 if bits == 4 else w.size(1))
        bound = (1 << (bits-1))-1
        peak = rows.abs().amax(-1, keepdim=True)
        scale = torch.where(peak > (1e-6 if bits == 4 else 1e-8), peak/bound, 1.)
        q = torch.round(rows/scale).clamp(-bound, bound)
        if bits == 4:
            scale = scale.half().float()
        w.copy_((q*scale).view_as(w))
    calibrated = recipe.startswith("gptq")
    if calibrated:
        from songyan_omni.acoustic_quant import calibrate_encoder
        calibrate_encoder(speech, calibration, int(recipe[-1]))
    sizes = Counter()
    for name, module in speech.encoder.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        # The first layer receives 560 features and cannot use groups of 32.
        groupable = module.in_features % 32 == 0
        four = recipe == "all4" or (recipe == "ff4" and "feed_forward" in name)
        bits = 4 if groupable and four else 8
        if recipe in ("all5", "all6", "ff6") and (recipe != "ff6" or "feed_forward" in name):
            bits = int(recipe[-1])
        if calibrated:
            bits = int(recipe[-1])
        else:
            apply(module.weight, bits)
        sizes[bits] += module.weight.numel()
    apply(speech.weight, 8)
    sizes[8] += speech.weight.numel()
    print("Acoustic matrix elements", dict(sizes))


@torch.inference_mode()
def run(args):
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    keyboard = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt", tok).to("cuda", torch.bfloat16).eval()
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    if args.simulate_weights:
        round_acoustic_weights(speech, args.simulate_weights, args.calibration)
    payload = torch.load(args.route, weights_only=True, map_location="cpu")
    head = FrameRoute(**payload["spec"]["middle"])
    head.load_state_dict({k[7:]: v for k, v in payload["model"].items() if k.startswith("middle.")})
    head.cuda().eval()
    taps = AcousticTaps(speech.encoder, head.spec["depths"])
    if args.golden:
        clips = load_clips(args.golden)
        voice = np.load(args.voice) >= .0001
        prior = {(r["split"], r["id"]):r["hyp"] for r in map(json.loads, (args.baseline/"predictions.jsonl").open())}
        baseline = [prior[c.split,c.uid] if v else "" for c,v in zip(clips, voice, strict=True)]
    else:
        clips = validation_clips(args.validation)
        voice = np.ones(len(clips), bool)
        baseline = [""]*len(clips)
    # A different amount of surrounding quiet also shifts the six-frame sampling grid.
    views = [(0, 0.), (args.offset_ms, 0.), (args.prompt_ms, .5)]
    rules = {"first":(0,), "shifted":(1,), "prompted":(2,),
             "offset":(0,1), "prompt":(0,2), "three":(0,1,2)}
    results = {k:baseline.copy() for k in rules}
    details = [{"views":0} for c in clips]
    indices = [i for i, c in enumerate(clips) if voice[i] and (not args.golden or c.seconds <= args.max_seconds)]
    start = monotonic()
    seconds = sum(clips[i].seconds for i in indices)
    print("Covered", len(indices), Counter(clips[i].split for i in indices),
          "audio seconds", round(seconds), "of", round(sum(c.seconds for c in clips)))
    for first in range(0, len(indices), args.batch):
        ids = indices[first:first+args.batch]
        waves = [clips[i].load() for i in ids]
        pools = [dict() for _ in ids]
        storage = []
        confidence = []
        for k, (pad, bias) in enumerate(views):
            speech.query[0] = torch.lerp(speech.prompts[0], speech.prompts[1], bias)
            padded = [np.pad(w, pad*16) for w in waves] if pad else waves
            h, _, lengths, _ = speech.encode(padded)
            raw = reweight(speech.logits(h), speech.languages, head(taps.states, lengths))
            storage.append((raw, lengths))
            for pool, (options, cost) in zip(pools, alternatives(raw, lengths, args.width), strict=True):
                if k == 0:
                    confidence.append(cost)
                for p in options:
                    pool[p] = pool.get(p, 0) | (1 << k)
        owners, paths, seen = zip(*((j,p,mask) for j,g in enumerate(pools) for p,mask in g.items()))
        likelihood = torch.stack([path_likelihoods(x, lengths, owners, paths)
                                  for x, lengths in storage], 1).cpu().numpy()
        texts = [tok.decode([speech.destination[t] for t in p]).strip() for p in paths]
        unique = list(dict.fromkeys(s for s in texts if s))
        prior = {"":0.}
        if unique:
            scores, _, _ = rank(keyboard, tok, [("",s) for s in unique], 64)
            prior.update((s, v+args.lm_bonus*len(tok.encode(s))) for s,v in zip(unique,scores,strict=True))
        language = args.lm_weight*np.asarray([prior[s] for s in texts])
        begin = 0
        for index, group, cost in zip(ids, pools, confidence, strict=True):
            end = begin+len(group)
            info = dict(views=len(views), choices=len(group), seconds=clips[index].seconds, acoustic_cost=cost)
            for name, columns in rules.items():
                lp = likelihood[begin:end][:, columns].mean(1) + language[begin:end]
                provided = np.asarray(seen[begin:end]) & sum(1 << k for k in columns)
                lp[provided==0] = -np.inf
                winner = begin + int(lp.argmax())
                results[name][index] = texts[winner]
                if len(columns) == 1:
                    # Alternative segmentations of the same string are not a competing transcript.
                    runner = max((score for j, score in enumerate(lp)
                                  if texts[begin+j] != texts[winner]), default=-np.inf)
                    info[name+"_margin"] = min(50., float(lp.max()-runner))
                    info[name+"_cost"] = float(-likelihood[winner, columns[0]])/max(1, len(paths[winner]))
                    info[name+"_tokens"] = len(paths[winner])
            details[index] = info
            begin = end
        storage.clear()
        if first%(args.batch*16)==0:
            print("Scored", first+len(ids), round(monotonic()-start, 2), flush=True)
    taps.close()
    for name, texts in results.items():
        write_predictions(args.out/name, clips, texts, details, monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("keyboard", "route", "acoustic", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    family = p.add_mutually_exclusive_group(required=True)
    for k in ("golden", "validation"):
        family.add_argument("--"+k, type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--voice", type=Path)
    p.add_argument("--simulate-weights", choices=("all8", "ff4", "all4", "all5", "all6", "ff6", "gptq6", "gptq5"))
    p.add_argument("--calibration", type=Path, help="Training corpus for GPTQ calibration")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--offset-ms", type=int, default=150)
    p.add_argument("--prompt-ms", type=int, default=240)
    p.add_argument("--max-seconds", type=float, default=8.)
    p.add_argument("--lm-weight", type=float, default=.1)
    p.add_argument("--lm-bonus", type=float, default=8.)
    args = p.parse_args()
    if args.golden and not (args.voice and args.baseline):
        p.error("Supply the reference decoder's speech mask and predictions.")
    if args.simulate_weights and args.simulate_weights.startswith("gptq") and not args.calibration:
        p.error("GPTQ needs --calibration with training examples")
    run(args)
