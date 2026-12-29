#!/usr/bin/env python3
"""Cut single-speaker switches and matching English turns from transcribed conversations.

Usage: python scripts/mine_dialogue_turns.py --input speechSG --teacher experts/FireRed2 \
    --out dialogueTurns --batch 20
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import soundfile as sf
import torch

from fetch_conversation_training import CREDIT
from mine_spoken_switches import quality, render, word_offsets
from songyan_omni.acoustic_alignment import align_frames
from songyan_omni.aed_transfer import AedGuide, aed_labels, END
from songyan_omni.cross_tokenizer import canonical
from songyan_omni.data_utils import tokenize_for_mer

SPEAKER = re.compile(r"<\s*Speaker\s*\d+\s*>\s*:?", re.I)
BOUNDARY = re.compile(r"[?!,.;。，！？；]+")
UNSUPPORTED = re.compile(r"[\u0b80-\u0bff\u0e00-\u0e7f\u0600-\u06ff]|@|https?://|\b\d{4,}\b")
FILLER = re.compile(r"^(?:lah|lor|leh|wah|eh|ah|uh|hm+|um+|huh|err?|oh|sia|hor|meh|orh|mah|mm+)$")


def parse_dialogue(text):
    # Square brackets often contain *audible* discourse particles. Do not shift the
    # alignment of later words by deleting these before forced alignment.
    if not SPEAKER.search(text) or UNSUPPORTED.search(text):
        return [], [], set()
    tokens, turns, edges = [], [], set()
    for part in SPEAKER.split(text):
        start = len(tokens)
        for phrase in BOUNDARY.split(part):
            tokens.extend(tokenize_for_mer(phrase))
            edges.add(len(tokens))
        if start < len(tokens):
            turns.append((start, len(tokens)))
    return tokens, turns, edges


def examples(folder, counts, limit):
    import pyarrow.parquet as pq

    if json.loads((folder / "source.json").read_text()) != CREDIT:
        raise ValueError("Unexpected source of dialogue audio")
    files = sorted(folder.glob("train-*.parquet"))
    if len(files) != 162:
        raise ValueError("Incomplete Mandarin-English conversational training partition")
    if limit:
        files = files[::max(1, len(files)//limit)][:limit]
    for path in files:
        shard = int(path.stem.split("-")[1])
        for row, src in enumerate(pq.read_table(path, columns=["context", "answer"]).to_pylist()):
            counts["input"] += 1
            tokens, turns, edges = parse_dialogue(src["answer"])
            # Restrict even the English controls to recordings with Mandarin speakers.
            if not any(re.search("[一-鿿]", w) for w in tokens):
                continue
            if not any(re.search("[a-z]", w) for w in tokens):
                continue
            wave = decode(src)
            if len(wave) > 35 * 16000:
                counts["long"] += 1
                continue
            counts["mixed_recordings"] += 1
            yield (shard, row, tokens, turns, edges, wave)


def decode(src):
    wave, rate = sf.read(io.BytesIO(src["context"]["bytes"]), dtype="float32")
    if rate != 16000 or wave.ndim != 1:
        raise ValueError("Expected 16 kHz mono dialogue")
    return wave


def candidate_spans(tokens, turns, edges, cuts):
    """Find complete intra-speaker phrases, keeping adjacent English-only controls."""
    switches, controls = [], []
    for left, right in turns:
        for a in range(left, right):
            if a not in cuts:
                continue
            for b in range(a+3, min(a+28, right)+1):
                if b not in cuts:
                    continue
                t0, q0 = cuts[a]
                t1, q1 = cuts[b]
                if not 18000 <= t1-t0 <= 176000:
                    continue
                segment = tokens[a:b]
                en = sum(bool(re.search("[a-z]", w)) for w in segment)
                zh = sum(bool(re.search("[一-鿿]", w)) for w in segment)
                full = int(a == left) + int(b == right)
                punctuation = int(a in edges) + int(b in edges)
                if en+zh != len(segment) or not en or not any(
                        re.search("[a-z]", w) and not FILLER.match(w) for w in segment):
                    continue
                rank = 1.5 * full + .7 * punctuation - 3 * (q0+q1)
                if en and zh:
                    markers = [j for j in range(a+1, b)
                               if tokens[j].isascii() != tokens[j-1].isascii()]
                    rank += .5 * min(3, len(markers)) + .2 * min(4, zh, en)
                    switches.append((rank, a, b, markers))
                elif (full == 2 or punctuation == 2) and en >= 4:
                    controls.append((rank, a, b))
    for short in (True, False):
        used = set()
        for _, a, b, markers in sorted(switches, reverse=True):
            if (b-a <= 10) != short or not used.isdisjoint(markers):
                continue
            yield "csw", a, b
            used.update(markers)
    occupied = set()
    for _, a, b in sorted(controls, reverse=True):
        if not occupied.isdisjoint(range(a, b)):
            continue
        yield "en", a, b
        occupied.update(range(a, b))
        if len(occupied) >= 16:
            break


def gaps(wave, offsets, centers):
    energy = np.square(wave[:len(wave)//80*80]).reshape(-1, 80).mean(-1)
    quiet = np.convolve(energy, np.full(7, 1./7), mode="valid")
    level = max(float(np.quantile(energy, .75)), 1e-8)
    cuts = {0: (0, 0.), len(offsets)-1: (len(wave), 0.)}
    for i, j in enumerate(offsets[1:-1], 1):
        lo = max(0, int((centers[j-1]+240)//80))
        hi = min(len(quiet), int((centers[j]-240)//80)-5)
        if lo >= hi:
            continue
        pos = lo + int(quiet[lo:hi].argmin())
        ratio = float(quiet[pos])/level
        if ratio < .25:
            cuts[i] = ((pos+3)*80, ratio)
    return cuts


@torch.no_grad()
def aligned_pauses(model, waves, transcripts, counts):
    memory, lens, _ = model.encode(waves)
    _, labels = aed_labels(model.tokenizer, [" ".join(tokens) for tokens in transcripts], "cpu")
    ids = [[t for t in row if t > END] for row in labels.tolist()]
    lengths = lens.tolist()
    keep = [i for i, y in enumerate(ids) if y and len(y)+sum(a == b for a,b in zip(y, y[1:])) <= lengths[i]]
    if not keep:
        return
    scores = model.model.ctc.ctc_lo(memory[keep])
    alignment = align_frames(scores, [lengths[i] for i in keep], [ids[i] for i in keep]).cpu().numpy()
    words = model.tokenizer.dict.id2word
    for i, trace in zip(keep, alignment, strict=True):
        wave, tokens = waves[i], transcripts[i]
        offsets = word_offsets(tokens, [canonical(words[t]) for t in ids[i]])
        if not offsets:
            counts["unmapped"] += 1
            continue
        centers = (trace[:len(ids[i])] + .5) * len(wave)/lengths[i]
        yield i, gaps(wave, offsets, centers)


def propose(model, batch, counts):
    waves = [r[-1] for r in batch]
    for i, cuts in aligned_pauses(model, waves, [r[2] for r in batch], counts):
        shard, row, tokens, turns, edges, wave = batch[i]
        for group, a, b in candidate_spans(tokens, turns, edges, cuts):
            lo, hi = cuts[a][0], cuts[b][0]
            yield wave[lo:hi], dict(shard=shard, row=row, group=group, start=lo, end=hi,
                                    text=render(tokens[a:b]), units=b-a, speaker_turn=True)


def batches(source, size):
    from itertools import islice
    records = iter(source)
    while batch := tuple(islice(records, size)):
        yield batch


def run(args):
    model = AedGuide(args.teacher, torch.device("cuda"))
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "proposed.jsonl.gz"
    counts, queue, start = Counter(), [], monotonic()

    def score(n):
        pending = queue[:n]
        del queue[:n]
        for r in quality(model, pending):
            counts["proposed_" + r["group"]] += 1
            if r["nll"] <= 1.35 and r["accuracy"] >= .57 and r["edge"] <= 7 and r["eos"] <= 3.0:
                counts["kept_" + r["group"]] += 1
                counts["seconds_" + r["group"]] += (r["end"]-r["start"])/16000
                print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=dest)

    with gzip.open(path.with_suffix(".partial"), "wt", compresslevel=3) as dest:
        for i, batch in enumerate(batches(examples(args.input, counts, args.shards), args.batch)):
            queue.extend(propose(model, batch, counts))
            while len(queue) >= 48:
                score(48)
            if i % 15 == 0:
                print("Dialogue", dict(counts), round(monotonic()-start, 1), flush=True)
        if queue:
            score(len(queue))
    path.with_suffix(".partial").replace(path)
    print("Finished", dict(counts), path.stat().st_size, round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for opt in ("input", "teacher", "out"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--shards", type=int, default=0)
    run(parser.parse_args())
