#!/usr/bin/env python3
"""Extract paired LM and acoustic features. Train only on annotated training spans.

Usage: PYTHONPATH=src python scripts/prepare_contrasts.py --pairs DIR \
  --keyboard DIR --acoustic DIR --out DIR --preflight
Use --input DIR --validation CORPUS or --input DIR --golden DIR for unseen audio.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import time

import numpy as np
import torch

from eval_ctc_refinement import validation_clips
from eval_ctc_search import read_lattice
from songyan_omni.contrast_features import features, orthography
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.golden import load_clips
from songyan_omni.language_routing import token_languages
from songyan_omni.mobile import MobileModel
from songyan_omni.segment_choices import spans
from songyan_omni.segment_ranker import collate, SegmentStream
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from train_aligned import shares


def sample(args):
    stream = SegmentStream(args.pairs)
    order = np.random.default_rng(2418).permutation(len(stream.rows))
    if args.preflight:
        order = order[:32*args.batch]
    try:
        for ix in order:
            yield stream.read(ix)
    finally:
        stream.close()


def unseen(args, speech, tok):
    clips = validation_clips(args.validation) if args.validation else load_clips(args.golden)
    lattices = read_lattice(args.input, clips)
    with (args.out/"parts.jsonl").open("w") as dst:
        for start in range(0, len(clips), 12):
            group = clips[start:start+12]
            hidden, _, lengths, _ = speech.encode([c.load() for c in group])
            for clip, h, n in zip(group, hidden.cpu().numpy(), lengths, strict=True):
                frames = next(lattices)
                if len(frames) != n:
                    raise ValueError("The lattice and the recording have different lengths")
                parts = []
                for indices, choices in spans(tok, frames):
                    parts.append([s for s, _, _ in choices])
                    yield "unseen", h[indices], [q for _, _, q in choices]
                print(json.dumps([clip.split, clip.uid, parts], ensure_ascii=False), file=dst)


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    payload = torch.load(args.keyboard/"keyboard.pt", weights_only=True, map_location="cpu")
    print("Loaded", payload["step"], payload["spec"])
    del payload
    device = torch.device("cuda")
    model = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt", tok).to(device, dtype=torch.bfloat16).eval()
    speech = SenseVoiceFeatures(args.acoustic, tok, device, itn=False)
    print("Frozen SenseVoiceSmall", 1+len(speech.encoder.encoders)+len(speech.encoder.tp_encoders),
          "full attention, LoRA off, speech_text_ffn_dim 0", list(speech.weight.shape))
    script, words = token_languages(tok, device), orthography(tok, device)
    feed = sample(args) if args.pairs else unseen(args, speech, tok)
    counts = Counter()
    start = time.monotonic()
    buffer, records, sizes = [], [], []
    for item in feed:
        buffer.append(item)
        if len(buffer) < args.batch:
            continue
        data = collate(buffer, device)
        scores = features(model, data, script, words, speech.logits, speech.languages)
        records.append(torch.cat((data["info"], scores), 1).cpu().numpy())
        sizes.extend(len(g[2]) for g in buffer)
        counts.update(g[0] for g in buffer)
        buffer.clear()
        if len(records) == 1 or len(records) % 100 == 0:
            print("Step", len(records), "groups", len(sizes), "elapsed", round(time.monotonic()-start, 2))
    if buffer:
        data = collate(buffer, device)
        scores = features(model, data, script, words, speech.logits, speech.languages)
        records.append(torch.cat((data["info"], scores), 1).cpu().numpy())
        sizes.extend(len(g[2]) for g in buffer)
        counts.update(g[0] for g in buffer)
    x = np.concatenate(records)
    print("Groups", len(sizes), "shape", x.shape, "peak_gb", round(torch.cuda.max_memory_allocated()/1e9, 3),
          "seconds", round(time.monotonic()-start, 2), "finite", np.isfinite(x).all())
    if args.pairs:
        print("Speech shares", shares(counts))
    if not args.preflight:
        np.savez(args.out/"scores.npz", sizes=np.asarray(sizes), rows=x)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("keyboard", "acoustic", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    data = p.add_mutually_exclusive_group(required=True)
    for key in ("pairs", "validation", "golden"):
        data.add_argument("--"+key, type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--input", type=Path)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if not args.pairs and not args.input:
        p.error("Choose the matching speech lattice with --input")
    run(args)
