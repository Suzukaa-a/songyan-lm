#!/usr/bin/env python3
"""Mine competing transcripts from the clean training split for sequence discrimination.

Usage: PYTHONPATH=src python scripts/prepare_speech_competitors.py --model FILE \
    --tokenizer FILE --speech DIR --out FILE
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

import torch

from songyan_omni.beam import CachedBeam
from songyan_omni.data_utils import tokenize_for_mer, _levenshtein
from songyan_omni.mobile import MobileModel, speech_prompt
from songyan_omni.speech_decode import speech_limits
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import bucket, read_record


def training_sample(root, size, seed):
    """Reservoir sample by language. Only original labels can be positive targets."""
    shares = {"cmn": .18, "csw": .32, "regional_cmn": .04, "en": .30, "yue": .16}
    pools, seen = defaultdict(list), Counter()
    rng = random.Random(seed)
    with (root/"train.jsonl").open() as src:
        for r in map(json.loads, src):
            if r["is_synth"] or not 2 <= r["duration"] <= 12:
                continue
            if r.get("text_review", "keep") not in ("keep", "format"):
                continue
            key = bucket(r)
            limit = round(shares[key]*size)
            pool = pools[key]
            seen[key] += 1
            if len(pool) < limit:
                pool.append(r)
            else:
                j = rng.randrange(seen[key])
                if j < limit:
                    pool[j] = r
    print("Eligible", seen, "sample", {k: len(v) for k, v in pools.items()}, flush=True)
    picked = [r for group in pools.values() for r in group]
    rng.shuffle(picked)
    return picked


def competitors(record, beam):
    """Do not use a hypothesis as a new target, or punish equivalent transcription styles."""
    lang = record["lang"]
    ref = tokenize_for_mer(record["text"], lang=lang)
    if len(ref) < 3:
        return []
    seen = {tuple(ref)}
    negatives = []
    for text, _, _ in beam:
        hyp = tuple(tokenize_for_mer(text, lang=lang))
        if not hyp or hyp in seen:
            continue
        seen.add(hyp)
        edits = _levenshtein(ref, hyp)
        # Avoid unrelated completions and unreliable audio/transcript pairs.
        if edits <= max(2, .40*len(ref)):
            negatives.append((text, edits/len(ref)))
    return negatives


@torch.inference_mode()
def mine(args):
    rows = training_sample(args.speech, args.size, args.seed)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    device = torch.device("cuda")
    model = MobileModel.from_checkpoint(args.model, tok).bfloat16().cuda().eval()
    mel = MelExtractor(device)
    engine = CachedBeam(model, args.batch, 4, max_new=192, max_audio=176)
    prompt = speech_prompt(tok, "")
    kept, alternatives = Counter(), Counter()
    start = time.monotonic()
    with args.out.open("x") as out, ThreadPoolExecutor(4) as pool:
        for i in range(0, len(rows), args.batch):
            recs = rows[i:i+args.batch]
            waves = list(pool.map(lambda r: read_record(args.speech, r), recs))
            memory, _, _ = model.from_audio(waves, mel)
            groups = engine.search([prompt]*len(recs), memory, limits=speech_limits(waves))
            for r, paths in zip(recs, groups, strict=True):
                candidates = competitors(r, paths)
                if candidates:
                    kept[bucket(r)] += 1
                    alternatives[len(candidates)] += 1
                    print(json.dumps(dict(record=r, negatives=candidates), ensure_ascii=False), file=out)
            done = i+len(recs)
            if done % (args.batch*25) == 0 or done == len(rows):
                out.flush()
                print(done, dict(kept), dict(alternatives), "elapsed", round(time.monotonic()-start, 1),
                      "peak GB", round(torch.cuda.max_memory_allocated()/1.e9, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "tokenizer", "speech", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=19200)
    p.add_argument("--seed", type=int, default=5709)
    mine(p.parse_args())
