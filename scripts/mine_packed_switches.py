#!/usr/bin/env python3
"""Find bilingual turns in additional Mandarin YODAS training shards.

Usage: python scripts/mine_packed_switches.py --selection packed/additional.json \
    --eligible eligible.jsonl.gz --reference FireRedASR2-AED --out turns.jsonl.gz
The selection is a subset of one training archive. Keep the original words
and check every new excerpt for overlap before building the training panel.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import torch

from mine_spoken_switches import aligned_recordings, paired_onsets, propose, quality, render
from select_verified_switches import classify
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.data_utils import caption_units
from speech_training_audio import packed_records, read_record, selected_ids


# A few Cantonese clips in older speech archives also carry a cmn language tag.
SOURCES = {"TTS-AGI/emilia-yodas:ZH", "yodas31_zh_real_csw", "yodas2_zh000_real_csw", "emilia_yodas_real_csw"}


def recording_key(row):
    """Group neighbouring subtitles when the source exposes a recording ID."""
    key = str(row["id"])
    if key.startswith(("y2_csw:", "y31_csw:", "y31_zh:")):
        return key.split(":")[-2]
    # Alternate speech pools use different prefixes for the same source video.
    source = re.fullmatch(r"(?:ey_csw|ey_zh|emilia_cmn):ZH_(.+)_W\d+", key)
    if source:
        return source[1]
    source = re.fullmatch(r"y2_\d+_(.+)_\d+_\d+", key)
    if source:
        return source[1]
    return row["source"] + "\t" + key


def candidates(selection, eligible, exclude):
    allowed = selected_ids(eligible)
    held = set()
    if exclude:
        with gzip.open(exclude, "rt") as stream:
            held.update(recording_key(row) for _, _, row in map(json.loads, stream))
    rows = []
    for root, row in packed_records(selection.parent, json.loads(selection.read_text())):
        if (row["source"], row["id"]) not in allowed or recording_key(row) in held:
            continue
        if (row["source"] not in SOURCES or row["lang"] != "cmn" or not .8 <= row["duration"] <= 24 or
                row.get("review") in ("rejected", "filtered_batch") or
                re.search(r"[<>\[\]{}]", row["text"]) or not classify(row["text"])):
            continue
        rows.append((root, row))
    return sorted(rows, key=lambda item: item[1]["duration"])


def spans(model, rows, start, waves, stats):
    batch = [(start+j, rows[start+j][1]) for j in range(len(waves))]
    for (i, record), pcm in zip(batch, waves, strict=True):
        if len(pcm) <= 9*16000:
            yield pcm, dict(line=i, text=record["text"], start=0, end=len(pcm),
                            units=len(caption_units(record["text"])[0]))
    for pcm, crop in propose(model, batch, waves, stats):
        row = rows[crop["line"]][1]
        # Token normalization across punctuation can merge neighbouring acronyms.
        parent = " " + " ".join(caption_units(row["text"])[0]) + " "
        words = " " + " ".join(caption_units(crop["text"])[0]) + " "
        if words in parent and classify(crop["text"]):
            yield pcm, crop


def onset_pairs(model, rows, start, waves, stats):
    """Match each prefix to the same suffix in an approved source recording."""
    batch = [(start+j, rows[start+j][1]) for j in range(len(waves))]
    for i, row, wave, tokens, offsets, timing in aligned_recordings(model, batch, waves, stats):
        base = row.get("turn", row.get("span", (0,)))[0]
        parent = " " + " ".join(caption_units(row["text"])[0]) + " "
        for a, b, first, second, end in paired_onsets(wave, tokens, offsets, timing):
            texts = [render(tokens[j:b]) for j in (a, a+1)]
            if any(" " + " ".join(caption_units(t)[0]) + " " not in parent for t in texts):
                continue
            pair = []
            for left, text in zip((first, second), texts, strict=True):
                item = dict(source=row["source"], id=row["id"], turn=[base+left,base+end], text=text)
                pair.append((wave[left:end], item))
            yield pair


def recording_batches(rows, limit, seconds):
    """The longest recording sets the padded width of a sorted batch."""
    start = 0
    for i, (_, row) in enumerate(rows):
        if i > start and (i - start >= limit or (seconds and row["duration"] * (i - start + 1) > seconds)):
            yield start, rows[start:i]
            start = i
    if start < len(rows):
        yield start, rows[start:]


def mine(args):
    torch.set_num_threads(1)
    rows = candidates(args.selection, args.eligible, args.exclude)
    print("Training recordings", len(rows), Counter(r["source"] for _, r in rows), flush=True)
    if args.inspect:
        return
    if args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    model = AedGuide(args.reference, torch.device("cuda"))
    stats = Counter()
    queue = []
    start = monotonic()
    temp = args.out.with_suffix(".partial")
    with gzip.open(temp, "wt") as dest, ThreadPoolExecutor(3) as pool:
        for number, (offset, batch) in enumerate(recording_batches(rows, args.batch, args.batch_seconds)):
            waves = list(pool.map(lambda p: read_record(*p), batch))
            queue.extend(spans(model, rows, offset, waves, stats))
            last = offset+len(batch) == len(rows)
            while len(queue) >= args.batch or (last and queue):
                for crop in quality(model, queue[:args.batch]):
                    stats["proposed"] += 1
                    if (crop["nll"] > .95 or crop["accuracy"] < .68 or
                            crop["edge"] > 6.5 or crop["eos"] > 3.):
                        continue
                    _, row = rows[crop.pop("line")]
                    base = row.get("turn", row.get("span", [0]))[0]
                    bounds = [base + crop.pop("start"), base + crop.pop("end")]
                    crop.pop("member", None)
                    item = dict(crop, source=row["source"], id=row["id"], turn=bounds)
                    dest.write(json.dumps(item, ensure_ascii=False)+"\n")
                    stats["aligned"] += 1
                del queue[:args.batch]
            if last or number % 20 == 0:
                print("Aligned", offset+len(batch), dict(stats), round(monotonic()-start, 1), flush=True)
    temp.replace(args.out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for flag in ("selection", "eligible", "reference", "out"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--exclude", type=Path, help="Reserved source recordings from the training archive")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--batch-seconds", type=float, default=0, help="Padded recording seconds per alignment batch")
    p.add_argument("--gpu-memory-fraction", type=float, help="Limit the CUDA allocator on a shared GPU")
    p.add_argument("--inspect", action="store_true")
    opts = p.parse_args()
    if opts.batch < 1 or not 0 <= opts.batch_seconds < float("inf"):
        p.error("Use a positive batch size and a nonnegative duration limit")
    if opts.gpu_memory_fraction is not None and not 0 < opts.gpu_memory_fraction <= 1:
        p.error("GPU memory fraction must be in (0, 1]")
    mine(opts)
