#!/usr/bin/env python3
"""Compare keyboard checkpoints on identical CTC options from development speech.

Usage: PYTHONPATH=ctcBuild:src python scripts/validate_shared_ranking.py --pool pool \
  --cache devOptions.jsonl --build --speech readSpeech --acoustic sense_small \
  --base turnRouted/step_001400.pt --shared sharedDepth/step_002500.pt --data sourceDev \
  --golden public_eval --narration spokenR4
Then run with --pool pool --cache devOptions.jsonl --updates run/step_001500.pt
The Golden directory is only used for the overlap check in conversation().
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from time import monotonic
import json
import math

import numpy as np
import torch

from eval_unified_typing import rank
from eval_upper_expert import load_evaluation_trunk
from prepare_ctc_ranking import mobile_blocks
from songyan_omni.ctc_beam import windows
from songyan_omni.ctc_choices import distance
from songyan_omni.ctc_ranking import PREFIX, merge_keyboard
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.mobile import MobileModel
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from train_long_speech import detect, heldout, load_detector
from validate_shared_speech import narration
from validate_source_speech import conversation, readings


def clip_options(tok, seq, scores):
    from ctc_training_search import segments

    blocks = list(mobile_blocks(segments(seq, scores, 12, 40), tok.decode))
    for group in windows(blocks, 18):
        group.sort(key=lambda p: -p[1])
        best = group[0][1]
        yield [(part, score-best, words) for part, score, words in group if score >= best-8.]


@torch.inference_mode()
def build(args):
    draft, trunk = load_evaluation_trunk(args)
    detector = load_detector(args.pool/"voice.pt")
    examples = [(w, t, lang, "cal_"+group) for w, t, lang, group in heldout(args.speech, 220)
                if group in ("csw", "cmn", "yue", "regional_cmn", "en")]
    examples.extend(r for r, _ in conversation(args.data, args.golden))
    examples.extend(r for r, _ in readings(args.data, 80))
    examples.extend(narration(args.narration))
    examples.sort(key=lambda x: len(x[0]))
    print("Development", Counter(r[3] for r in examples), flush=True)
    start = monotonic()
    tmp = args.cache.with_suffix(".part")
    with trunk.attach(draft.speech.encoder) as routes, tmp.open("w") as f:
        for i in range(0, len(examples), 24):
            batch = examples[i:i+24]
            routes.clear()
            z, lengths, h, q = acoustic_forward(draft, [ex[0] for ex in batch])
            voice = detect(detector, h, q, lengths) >= math.log(.0001/.9999)
            top, loc = z[..., 1:].topk(8, dim=-1)
            grid = draft.speech.ids[loc+1].cpu().numpy().astype(np.uint16)
            scores = (torch.cat((z[..., :1], top), -1)-top[..., :1]).float().cpu().numpy()
            del z
            for (_, ref, lang, name), keep, seq, values, n in zip(
                    batch, voice.tolist(), grid, scores, lengths, strict=True):
                blocks = list(clip_options(draft.speech.tokenizer, seq[:n], values[:n])) if keep else []
                print(json.dumps([name, lang, ref, blocks], ensure_ascii=False), file=f)
            if not i % 480:
                print("Prepared", i+len(batch), round(monotonic()-start, 1), flush=True)
    draft.close()
    tmp.replace(args.cache)


def decode(blocks, language_scores, weight, bonus, gap):
    def score(path):
        logp, size = language_scores[path[2]]
        return path[1] + weight*(logp + bonus*size)

    return "".join(max((p for p in row if p[1] >= -gap), key=score)[0]
                   if weight and len(row) > 1 else row[0][0] for row in blocks)


def results(data, scores, tests):
    errors = [defaultdict(list) for _ in tests]
    for group, lang, ref, blocks in data:
        target = tokenize_for_mer(ref, lang=lang)
        cache = {}
        for trial, stats in zip(tests, errors, strict=True):
            hypothesis = decode(blocks, scores, *trial)
            if hypothesis not in cache:
                units = tokenize_for_mer(hypothesis, lang=lang)
                cache[hypothesis] = 100*distance(target, units)/max(1, len(target))
            stats[group].append(cache[hypothesis])
    return [{k: round(float(np.mean(v)), 4) for k, v in d.items()} for d in errors]


@torch.inference_mode()
def scores_for(args, update, options):
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    model = MobileModel.from_checkpoint(args.pool/"keyboard.pt", tok)
    if update:
        state = torch.load(update, weights_only=True, map_location="cpu")
        checkpoint = dict(spec=model.spec, model=model.state_dict())
        merge_keyboard(checkpoint, state)
        model.load_state_dict(checkpoint["model"])
    model.cuda().bfloat16().eval()
    conditioned = not args.plain
    context = PREFIX if conditioned else ""
    values = {}
    start = monotonic()
    for i in range(0, len(options), 8192):
        block = options[i:i+8192]
        texts = [(context, text) for text in block if text or conditioned]
        if texts:
            score, _, _ = rank(model, tok, texts, args.batch, conditional=conditioned)
            for (_, text), prob in zip(texts, score, strict=True):
                values[text] = (prob, len(tok.encode(text))+int(conditioned))
        if not conditioned:
            values[""] = (0., 0)
        if not i % 32768:
            print("Scored", i+len(block), "of", len(options), round(monotonic()-start, 1), flush=True)
    return values


def run(args):
    with args.cache.open() as f:
        data = list(map(json.loads, f))
    calibration = [ex for ex in data if ex[0].startswith("cal_")]
    controls = [ex for ex in data if not ex[0].startswith("cal_")]
    options = list(dict.fromkeys(p[2] for ex in data for row in ex[-1] if len(row) > 1 for p in row))
    acoustic = (0., 0., 0.)
    print("Beam", results(controls, {}, [acoustic])[0], flush=True)
    trials = [acoustic, *product((.05, .1, .2, .35), (3., 5.5, 8.), (2., 5., 8.))]
    for update in args.updates or [None]:
        scores = scores_for(args, update, options)
        fit = results(calibration, scores, trials)
        best = min(range(len(fit)), key=lambda n: sum(fit[n].values()))
        print("Calibrated", update, trials[best], fit[best], flush=True)
        defaults = (.1, 8., 2.) if args.plain else (.2, 5.5, 8.)
        fixed, chosen = results(controls, scores, [defaults, trials[best]])
        print("Fixed", update, defaults, fixed, flush=True)
        print("Transfer", update, trials[best], chosen, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--build", action="store_true")
    p.add_argument("--plain", action="store_true")
    p.add_argument("--batch", type=int, default=112)
    p.add_argument("--updates", type=Path, nargs="+")
    for name in ("speech", "acoustic", "base", "shared", "data", "golden", "narration"):
        p.add_argument("--"+name, type=Path)
    args = p.parse_args()
    if args.build:
        if not all((args.speech, args.acoustic, args.base, args.data, args.golden, args.narration)):
            p.error("Provide the acoustic model, training pool and held-out speech for --build")
        build(args)
    run(args)
