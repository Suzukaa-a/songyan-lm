#!/usr/bin/env python3
"""Locate whole bilingual turns in approved training audio and check the cut edges with FireRed.

Usage: python scripts/mine_spoken_switches.py --speech readSpeech --teacher experts/FireRed2 \
    --out shortTurns --batch 48
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from songyan_omni.acoustic_alignment import align_frames
from songyan_omni.aed_transfer import AedGuide, aed_labels, END
from songyan_omni.cross_tokenizer import canonical
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import read_record


def word_offsets(tokens, atoms):
    # The AED may need several pieces for a word. Never cut between them.
    if not tokens or "".join(map(canonical, tokens)) != "".join(atoms):
        return
    starts, consumed = {}, 0
    for i, piece in enumerate(atoms):
        starts.setdefault(consumed, i)
        consumed += len(piece)
    starts[consumed] = len(atoms)
    n, offsets = 0, [0]
    for token in tokens:
        n += len(canonical(token))
        if n not in starts or starts[n] <= offsets[-1]:
            return
        offsets.append(starts[n])
    return offsets


def quiet_cuts(wave, tokens, offsets, peaks):
    english = np.array([bool(re.search("[a-z]", w)) for w in tokens])
    # Intervals are proposed from soft CTC centers, then snapped to a quiet 25 ms gap.
    # A small transition dip is acceptable here because each crop is re-encoded independently.
    energy = np.square(wave[:len(wave)//80*80]).reshape(-1, 80).mean(-1)
    gaps = np.convolve(energy, np.full(5, .2), mode="valid")
    floor = np.quantile(energy, .70)
    cuts = {0: (0, 0.), len(tokens): (len(wave), 0.)}
    for i, j in enumerate(offsets[1:-1], 1):
        if english[i-1] and english[i]:
            continue
        # Leave both word centers inside their respective clips.
        lo = max(0, int((peaks[j-1]+240)//80))
        hi = min(len(gaps), int((peaks[j]-240)//80)-3)
        if lo >= hi:
            continue
        split = lo + int(gaps[lo:hi].argmin())
        ratio = gaps[split] / max(floor, 1e-9)
        if ratio <= .28:
            cuts[i] = ((split+2)*80, float(ratio))

    return cuts


ONSET_WORDS = frozenset("嗯呃哎诶额欸哦噢唉喔啊")


def paired_onsets(wave, tokens, offsets, peaks):
    """Return two starts and one ending in the same recording, on either side of one word."""
    cuts = quiet_cuts(wave, tokens, offsets, peaks)
    for i, token in enumerate(tokens[:-3]):
        if token not in ONSET_WORDS or tokens[i+1] in ONSET_WORDS:
            continue
        if i not in cuts or i+1 not in cuts:
            continue
        lo, left = cuts[i]
        middle, right = cuts[i+1]
        if max(left, right) > .15 or not 1600 <= middle-lo <= 19200:
            continue
        # A forced alignment can assign a missing word to background silence.
        peak = peaks[offsets[i]]
        if not lo+400 <= peak <= middle-400:
            continue
        onset = wave[lo:middle]
        if np.square(onset).mean() < .025*np.square(wave).mean():
            continue
        choices = []
        for end in range(i+4, min(i+16, len(tokens))+1):
            if end not in cuts:
                continue
            hi, gap = cuts[end]
            if hi-middle < 11200 or hi-lo > 128000:
                continue
            mixed = any(re.search("[a-z]", t) for t in tokens[i+1:end])
            # Prefer an English span and a complete phrase over an internal dip.
            rank = (mixed, end == len(tokens), gap <= .04, -abs(end-i-9), -gap)
            choices.append((rank, end, hi))
        if choices:
            _, end, hi = max(choices)
            yield i, end, lo, middle, hi


def turns(wave, tokens, offsets, peaks):
    cuts = quiet_cuts(wave, tokens, offsets, peaks)
    english = np.array([bool(re.search("[a-z]", w)) for w in tokens])
    chinese = np.array([bool(re.search("[\u3400-\u9fff]", w)) for w in tokens])
    choices = []
    for a, (start, l) in cuts.items():
        for b in range(a+3, min(a+24, len(tokens))+1):
            if b not in cuts:
                continue
            end, r = cuts[b]
            if not 12800 <= end-start <= 144000:
                continue
            en, zh = int(english[a:b].sum()), int(chinese[a:b].sum())
            if not (en and zh and en+zh == b-a and .1 <= en/(b-a) <= .7):
                continue
            spans = [j for j in range(a, b) if english[j] and (not j or not english[j-1])]
            if not spans:
                continue
            quality = min(3, en)*.3 + min(2, len(spans))*.25 - 2*(l+r) - abs(en/(b-a)-.23)
            choices.append((quality, a, b, start, end, spans))
    # One short and, where possible, one longer context per English phrase.
    selected = []
    for short in (True, False):
        covered = set()
        for _, a, b, start, end, spans in sorted(choices, reverse=True):
            if ((b-a) <= 10) != short or not covered.isdisjoint(spans):
                continue
            selected.append((a, b, start, end))
            covered.update(spans)
    return selected


def render(tokens):
    return re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", " ".join(tokens))


def records(root):
    with (root / "train.jsonl").open() as lines:
        for row_id, row in enumerate(map(json.loads, lines)):
            if row["group"] != "csw" or row["lang"] != "cmn" or row.get("is_synth"):
                continue
            if is_blacklisted_source(row["source"]) or uses_qwen_asr_transcript(row):
                raise ValueError("Unexpected source in approved training index")
            yield row_id, row


@torch.no_grad()
def aligned_recordings(model, batch, waves, counts):
    memory, lengths, _ = model.encode(waves)
    lens = lengths.tolist()
    normalized = [tokenize_for_mer(r["text"]) for _, r in batch]
    _, labels = aed_labels(model.tokenizer, [" ".join(row) for row in normalized], "cpu")
    seq = [[t for t in y if t > END] for y in labels.tolist()]
    eligible = [i for i, y in enumerate(seq) if y and len(y)+sum(a == b for a,b in zip(y, y[1:])) <= lens[i]]
    if not eligible:
        return
    raw = model.model.ctc.ctc_lo(memory[eligible])
    centers = align_frames(raw, [lens[i] for i in eligible], [seq[i] for i in eligible]).cpu().numpy()
    words = model.tokenizer.dict.id2word
    for i, center in zip(eligible, centers, strict=True):
        atoms = [canonical(words[t]) for t in seq[i]]
        tokens = normalized[i]
        offsets = word_offsets(tokens, atoms)
        if not offsets:
            counts["unmapped"] += 1
            continue
        samples = waves[i]
        timing = (center[:len(seq[i])]+.5)*len(samples)/lens[i]
        yield (*batch[i], samples, tokens, offsets, timing)


def propose(model, batch, waves, counts):
    for line, source, samples, tokens, offsets, timing in aligned_recordings(model, batch, waves, counts):
        for a, b, start, end in turns(samples, tokens, offsets, timing):
            yield samples[start:end], dict(line=line, member=source["member"], start=start, end=end,
                                           text=render(tokens[a:b]), units=b-a)


@torch.no_grad()
def quality(model, crops):
    memory, lengths, mask = model.encode([w for w, _ in crops])
    x, y = aed_labels(model.tokenizer, [r["text"] for _, r in crops], memory.device)
    logits = model.predict(memory, mask, x)
    log_probs = logits.float().log_softmax(-1)
    target = log_probs.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    best = logits.argmax(-1)
    valid = y > END
    lengths = valid.sum(1)
    row = torch.arange(len(crops), device=y.device)
    # Test both cut boundaries, including whether speech continues after the requested end.
    edge = torch.stack([target[:, 0], target[row, lengths-1], target[row, lengths]], -1)
    nll = -(target * valid).sum(1)/lengths.clamp_min(1)
    hit = ((best == y) & valid).sum(1)/lengths.clamp_min(1)
    metrics = torch.stack([nll, hit, -edge.amin(-1), -target[row, lengths]], -1)
    for (_, crop), (loss, acc, worst, eos) in zip(crops, metrics.tolist(), strict=True):
        yield dict(crop, nll=round(loss, 3), accuracy=round(acc, 3),
                   edge=round(worst, 3), eos=round(eos, 3))


def mine(args):
    model = AedGuide(args.teacher, torch.device("cuda"))
    source = sorted(records(args.speech), key=lambda r: r[1]["duration"])
    if args.limit:
        source = [source[i*len(source)//args.limit] for i in range(args.limit)]
    start = monotonic()
    args.out.mkdir(parents=True)
    counts = Counter()
    queue = []
    with gzip.open(args.out/"crops.jsonl.gz", "wt", compresslevel=3) as dest, ThreadPoolExecutor(5) as workers:
        for i in range(0, len(source), args.batch):
            batch = source[i:i+args.batch]
            waves = list(workers.map(lambda r: read_record(args.speech, r[1]), batch))
            queue.extend(propose(model, batch, waves, counts))
            counts["sentences"] += len(batch)
            last = i+len(batch) == len(source)
            while len(queue) >= args.batch or last and queue:
                for row in quality(model, queue[:args.batch]):
                    counts["proposed"] += 1
                    if row["nll"] <= .95 and row["accuracy"] >= .68 and row["edge"] <= 6.5 and row["eos"] <= 3.0:
                        counts["kept"] += 1
                        counts["short"] += int(row["units"] <= 10)
                        counts["samples"] += row["end"]-row["start"]
                        print(json.dumps(row, ensure_ascii=False), file=dest)
                del queue[:args.batch]
            if last or i % (args.batch*20) == 0:
                print("Training audio", dict(counts), "of", len(source), "seconds", round(monotonic()-start, 1), flush=True)
    print("Training metadata bytes", (args.out/"crops.jsonl.gz").stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("speech", "teacher", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--limit", type=int, default=0)
    mine(parser.parse_args())
