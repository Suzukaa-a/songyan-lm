#!/usr/bin/env python3
"""Locate English phrases in verified training recordings without replacing any words.

Usage: PYTHONPATH=src python scripts/prepare_switch_phrases.py --speech DIR --aligner DIR --out FILE
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import random
import re

import numpy as np
import torch

from songyan_omni.unified_batches import read_record


WORDS = re.compile("[a-zA-Z]+(?:'[a-zA-Z]+)*")


def collapse(frame_ids, blank, alphabet):
    tokens = []
    for label, run in groupby(enumerate(frame_ids), key=lambda x: x[1]):
        first = next(run)[0]
        if label != blank:
            tokens.append((alphabet[label], first))
    return tokens


def pause(wave, low, high, threshold):
    # Word peaks can occur during vowels. A usable boundary must also have a quiet interval.
    if low + 960 > high:
        return None
    block = wave[low:high]
    energy = np.square(block[:len(block)//160*160].reshape(-1, 160)).mean(-1)
    smoothed = np.convolve(energy, np.full(5, .2), "valid")
    pos = int(smoothed.argmin())
    return low + (pos+2)*160 if smoothed[pos] < threshold else None


def candidates(wave, text, tokens, stride):
    raw = list(WORDS.finditer(text))
    expected = "|".join(m[0].upper() for m in raw)
    if not raw or "".join(s for s, _ in tokens).strip("|") != expected:
        return
    blocks = [list(items) for space, items in groupby(tokens, key=lambda p: p[0] == "|") if not space]
    threshold = .055 * float(wave.var())
    bounds = [0]
    for prev, following in zip(blocks, blocks[1:]):
        lower = (prev[-1][1]+1)*stride
        upper = following[0][1]*stride
        bounds.append(pause(wave, lower, upper, threshold))
    bounds.append(len(wave))
    for start, a in enumerate(bounds[:-1]):
        if a is None:
            continue
        for end in range(start+1, min(len(bounds), start+5)):
            b = bounds[end]
            if b is None or not 6400 <= b-a <= 69000:
                continue
            phrase = text[raw[start].start():raw[end-1].end()]
            if len(phrase) < 4 or re.search(r"[^a-zA-Z' -]", phrase):
                continue
            yield a, b, phrase


class EnglishCTC:
    def __init__(self, directory):
        from transformers import Wav2Vec2ForCTC

        self.model = Wav2Vec2ForCTC.from_pretrained(directory, local_files_only=True).cuda().eval()
        cfg = self.model.config
        self.blank = cfg.pad_token_id
        self.stride = int(np.prod(cfg.conv_stride))
        self.letters = {i: s for s, i in json.loads((directory/"vocab.json").read_text()).items()}

    @torch.inference_mode()
    def infer(self, waves):
        sizes = np.array(list(map(len, waves)))
        inputs = np.zeros((len(waves), int(sizes.max())), dtype=np.float32)
        for w, row in zip(waves, inputs, strict=True):
            row[:len(w)] = (w-w.mean()) / np.sqrt(w.var()+1.e-7)
        cfg = self.model.config
        for stride, k in zip(cfg.conv_stride, cfg.conv_kernel, strict=True):
            sizes = (sizes-k)//stride+1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = self.model(input_values=torch.from_numpy(inputs).cuda()).logits.argmax(-1).tolist()
        return [collapse(row[:n], self.blank, self.letters) for row, n in zip(ids, sizes, strict=True)]


def make(opts):
    aligner = EnglishCTC(opts.aligner)
    rows = []
    for r in map(json.loads, (opts.speech/"train.jsonl").open()):
        if r["lang"] == "en" and r["source"] == "fsicoli/common_voice_22_0:en" and \
                not re.search("[^a-zA-Z ,.'!?-]", r["text"]) and 1.2 <= r["duration"] <= 12:
            rows.append(r)
    rng = random.Random(601)
    rng.shuffle(rows)
    rows = rows[:opts.limit or len(rows)]
    print("Candidate recordings", len(rows))
    stats = Counter()
    seen, vocabulary = set(), Counter()
    with ThreadPoolExecutor(6) as pool, opts.out.open("x") as out:
        for offset in range(0, len(rows), opts.batch*10):
            batch = sorted(rows[offset:offset+opts.batch*10], key=lambda r: r["duration"])
            cuts = []
            for i in range(0, len(batch), opts.batch):
                records = batch[i:i+opts.batch]
                waves = list(pool.map(lambda r: read_record(opts.speech, r), records))
                for r, w, units in zip(records, waves, aligner.infer(waves), strict=True):
                    options = list(candidates(w, r["text"], units, aligner.stride))
                    stats["checked"] += 1
                    stats["with_cuts"] += bool(options)
                    for a, b, phrase in options:
                        if phrase.lower() not in seen:
                            cuts.append((r["member"], a, b, phrase, w[a:b]))
            cuts.sort(key=lambda r: len(r[-1]))
            for i in range(0, len(cuts), opts.batch):
                items = cuts[i:i+opts.batch]
                hyps = aligner.infer([w for _, _, _, _, w in items])
                for (member, start, end, phrase, _), units in zip(items, hyps, strict=True):
                    ref = "|".join(t.upper() for t in WORDS.findall(phrase))
                    if phrase.lower() in seen or "".join(s for s, _ in units).strip("|") != ref:
                        continue
                    seen.add(phrase.lower())
                    vocabulary.update(WORDS.findall(phrase.lower()))
                    stats["phrases"] += 1
                    stats["standalone"] += len(WORDS.findall(phrase)) == 1
                    stats["frames"] += end-start
                    print(json.dumps(dict(member=member, start=start, end=end, text=phrase)), file=out)
            if offset % (opts.batch*100) == 0 or offset+len(batch) == len(rows):
                out.flush()
                print(dict(stats), "vocabulary", len(vocabulary), "hours", round(stats["frames"]/57_600_000, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("speech", "aligner", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    make(ap.parse_args())
