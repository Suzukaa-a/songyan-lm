#!/usr/bin/env python3
"""Compare reference-constrained frame positions with known audio joins on held-out recordings.

Usage: PYTHONPATH=src python scripts/check_speech_alignment.py --model FILE --tokenizer FILE \
       --speech corpus_fixed --lexicons . --out FILE
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from songyan_omni.acoustic_alignment import AlignmentGuide
from songyan_omni.mobile import MobileModel, speech_prompt, speech_targets
from songyan_omni.pronunciation import Pronunciation
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import read_record


def examples(root, tok):
    pools = defaultdict(list)
    for row in map(json.loads, (root/"independent.jsonl").open()):
        if row["duration"] < 10.5:
            pools[row["val_bucket"]].append(row)
    rng = random.Random(591)
    for rows in pools.values():
        rng.shuffle(rows)
    prefix = len(speech_prompt(tok, ""))-1
    for lang in ("cmn", "yue"):
        for i, (a, b, c) in enumerate(zip(pools[lang][::2], pools["en"], pools[lang][1::2])):
            items = (a, b, c) if i % 2 else (b, a, c)
            wave, text, sections = [], "", {}
            for r in items:
                if wave:
                    wave.append(np.zeros(4000, np.float32))
                    text += "，"
                first = prefix + len(tok.encode(text))
                text += r["text"]
                begin = sum(map(len, wave))
                wave.append(read_record(root, r))
                for j in range(first, prefix+len(tok.encode(text))):
                    sections[j] = (r["lang"], begin / 16000, sum(map(len, wave)) / 16000)
            yield np.concatenate(wave), text, lang, sections


@torch.no_grad()
def check(args):
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    phones = Pronunciation(tok, args.lexicons)
    rows = torch.tensor(phones.rows, device=device)
    model = MobileModel.from_checkpoint(args.model, tok).bfloat16().cuda().eval()
    mel = MelExtractor(device)
    data = sorted(examples(args.speech, tok), key=lambda x: len(x[0]))
    stats = defaultdict(Counter)
    alignment = []
    covered = 0
    for i in range(0, len(data), 8):
        group = data[i:i+8]
        waves, texts, langs, sections = zip(*group)
        contexts = [""] * len(group)
        memory, lengths, ctc = model.from_audio(waves, mel, ctc_rows=rows)
        guide = AlignmentGuide.prepare(phones, ctc, lengths, texts, langs, contexts)
        if guide is None:
            continue
        covered += len(set(guide.row.tolist()))
        ids, _, _ = speech_targets(tok, texts, contexts, device)
        model.net(ids, audio_memory=guide.attach(memory), return_logits=False)
        alignment.append(guide.loss().item())
        positions = (guide.left + guide.right) / 2
        for n, col, center in zip(guide.row.tolist(), guide.col.tolist(), positions.tolist(), strict=True):
            lang, left, right = sections[n][col]
            # The 100-frame convolution block outputs 13 states; account for its stride reset.
            seconds = (center//13) + (center % 13 + .5)*.08
            drift = max(0., left-seconds, seconds-right)
            stats[lang].update(tokens=1, outside=int(drift > 0), over_250ms=int(drift>.25),
                               over_1s=int(drift>1.), drift=drift)
    result = dict(recordings=len(data), covered=covered, groups=stats,
                  mean_alignment_loss=sum(alignment)/len(alignment))
    print(json.dumps(result))
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("model", "tokenizer", "speech", "lexicons", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    check(parser.parse_args())
