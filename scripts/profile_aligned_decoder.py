#!/usr/bin/env python3
"""Select decoder layers by the cost of skipping each one on labelled training batches.

Usage: PYTHONPATH=src python scripts/profile_aligned_decoder.py --model FILE --tokenizer FILE \
  --typing DIR --typing-tokenizer FILE --speech DIR --out DIR --remove 4
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from songyan_omni.aligned import AlignedModel, speech_answer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import SpeechStream, TypingStream


def calibration(model, opts, speech):
    device = model.embed.weight.device
    tok = model.tok
    mel = MelExtractor(device)
    recode = (SongyanUnifiedTokenizer.load(opts.typing_tokenizer), tok) if opts.typing_tokenizer else None
    typing = TypingStream(opts.typing, seed=opts.seed, retokenize=recode, token_limit=3072)
    audio, text = [], []
    for _ in range(opts.batches):
        waves, refs, languages, contexts = speech.batch()
        answers = [speech_answer(tok, lang, s) for lang, s in zip(languages, refs, strict=True)]
        features, lengths = model.features(waves, mel)
        x, ix, y = model.audio_inputs(features, lengths, contexts, answers)
        audio.append((x, ix, y, y))
        x, ix, y = typing.batch(opts.batch*3, device)
        text.append((model.embed(x), ix, y, None))
    print("Acoustic samples", dict(speech.counts), "keyboard", dict(typing.counts), flush=True)
    return audio, text


def observed_loss(model, examples):
    totals = torch.zeros(2, device=model.embed.weight.device)
    for x, ix, y, speech_labels in examples:
        logits = model.supervised(x, ix, speech_labels=speech_labels).float()
        totals[0] += F.cross_entropy(logits, y, reduction="sum")
        totals[1] += (logits.argmax(1) == y).sum()
    count = sum(y.numel() for _, _, y, _ in examples)
    loss, acc = (totals / count).tolist()
    return {"n": count, "ce": loss, "accuracy": acc}


def evaluate_layers(model, layers, keep, audio, text):
    model.decoder.layers = nn.ModuleList([layers[i] for i in keep])
    return dict(speech=observed_loss(model, audio), typing=observed_loss(model, text))


def select(model, audio, text, opts):
    layers = model.decoder.layers
    keep = list(range(len(layers)))
    start = monotonic()
    base = evaluate_layers(model, layers, keep, audio, text)
    print("Unpruned", base, flush=True)
    history = []
    try:
        for _ in range(opts.remove):
            candidates = []
            for j in keep:
                subset = [k for k in keep if k != j]
                values = evaluate_layers(model, layers, subset, audio, text)
                # Normalize by each task's original CE so that a harder alphabet
                # or a larger number of typing tokens does not drown out speech.
                excess = {k: values[k]["ce"]/base[k]["ce"] - 1 for k in ("speech", "typing")}
                objective = .7 * excess["speech"] + .3 * excess["typing"]
                candidates.append(dict(dropped=j, excess=excess, objective=objective, **values))
            best = min(candidates, key=lambda x: x["objective"])
            keep.remove(best["dropped"])
            history.append(dict(retained=keep.copy(), candidates=candidates, selected=best))
            (opts.out/"layers.json").write_text(json.dumps(dict(base=base, rounds=history), indent=2))
            print("Kept", len(keep), "elapsed", round(monotonic()-start, 2), "drop", best["dropped"],
                  "speech", round(best["speech"]["ce"], 4), "typing", round(best["typing"]["ce"], 4), flush=True)
    finally:
        model.decoder.layers = layers


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    for name in ("model", "tokenizer", "typing", "speech", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--typing-tokenizer", type=Path)
    ap.add_argument("--remove", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--seed", type=int, default=649077)
    opts = ap.parse_args()
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    opts.out.mkdir(exist_ok=False, parents=True)
    speech = SpeechStream(opts.speech, opts.batch, seed=opts.seed, hotwords=0., workers=4, dense_csw=.65,
                          speech_shares=dict(cmn=27, csw=25, en=25, regional_cmn=8, yue=15))
    try:
        model = AlignedModel.from_checkpoint(opts.model, tok).eval().bfloat16().cuda()
        audio, text = calibration(model, opts, speech)
    finally:
        speech.close()
    select(model, audio, text, opts)


if __name__ == "__main__":
    main()
