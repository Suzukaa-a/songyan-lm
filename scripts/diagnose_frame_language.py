#!/usr/bin/env python3
"""Estimate how many errors a perfect script switch or CTC timing decision could repair.

Diagnostic only. The reference is used to locate boundaries and speech spikes.
Usage: PYTHONPATH=src python scripts/diagnose_frame_language.py --acoustic DIR --tokenizer FILE --golden DIR --out DIR
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import torch

from eval_ctc_refinement import write_predictions
from songyan_omni.acoustic_alignment import pronunciation_posterior
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.golden import load_clips
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def nearest_language(post, labels):
    # Extend each switch up to the midpoint between confident reference frames.
    weights = torch.stack([post @ (labels == k).float().unsqueeze(-1) for k in [0, 1]], -1).squeeze(-2)
    active = weights.sum(-1) > .2
    t = torch.arange(post.shape[1], device=post.device).expand_as(active)
    left = torch.where(active, t, -2*t.shape[1]).cummax(1).values
    right = torch.where(active, t, 3*t.shape[1]).flip(1).cummin(1).values.flip(1)
    closest = torch.where(t-left <= right-t, left, right).clamp(0, t.shape[1]-1)
    return torch.where(active.any(1, keepdim=True), weights.argmax(-1).gather(1, closest), -1)


def intervene(logits, sizes, speech, references):
    values = logits.detach()
    labels, use = speech.targets(references, sizes)
    eligible = torch.zeros_like(values[:, :, 0], dtype=torch.bool)
    script = torch.full_like(eligible, -1, dtype=torch.long)
    if use and any(labels):
        post, gather, _ = pronunciation_posterior(values[use], [sizes[i] for i in use], labels)
        script[use] = nearest_language(post, speech.languages[gather])
        eligible[use] = post[:, :, 1:].sum(-1) >= .5
    text = values[:, :, 1:].argmax(-1)+1
    adjust = (script >= 0) & (speech.languages[text] >= 0) & (script != speech.languages[text])
    forced = text.clone()
    for k in [0, 1]:
        idx = (speech.languages == k).nonzero().flatten()
        mask = adjust & (script == k)
        forced[mask] = idx[values[mask].index_select(1, idx).argmax(-1)]
    output = values.argmax(-1)
    timing = torch.where(script < 0, output != 0, eligible)
    return dict(raw=output, script=torch.where(output != 0, forced, 0),
                timing=torch.where(timing, text, 0), both=torch.where(timing, forced, 0)), use


def run(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    clips = load_clips(args.golden)
    results = defaultdict(list)
    eligible = Counter()
    start = monotonic()
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        with torch.no_grad():
            hidden, _, sizes, _ = speech.encode([c.load() for c in batch])
            logits = speech.logits(hidden)
        ids, use = intervene(logits, sizes, speech, [c.text for c in batch])
        eligible.update(batch[j].split for j in use if batch[j].text)
        for name, matrix in ids.items():
            results[name].extend(tok.decode(collapse_path(p[:n], speech.destination)).strip()
                                 for p, n in zip(matrix.tolist(), sizes, strict=True))
        if not i % (args.batch * 16):
            print("Aligned", i, dict(eligible))
    print("Reference coverage", eligible)
    for name, texts in results.items():
        write_predictions(args.out/name, clips, texts, [dict(oracle=name != "raw")]*len(clips), monotonic()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("acoustic", "tokenizer", "golden", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=24)
    run(parser.parse_args())
