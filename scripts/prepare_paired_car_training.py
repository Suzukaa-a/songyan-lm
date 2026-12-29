#!/usr/bin/env python3
"""Prepare two simultaneous microphones from the AISHELL-5 training split.

Usage: python scripts/prepare_paired_car_training.py --raw raw --out pairs
       python scripts/prepare_paired_car_training.py --raw raw --out pairs --eligible allowed.npy
       python scripts/prepare_paired_car_training.py --raw raw --out gaps --background
Use a directory containing only train/<session> files named <session>_<channel>.<ext>.
Screen proposed.jsonl.gz for evaluation overlap before supplying row numbers.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from prepare_car_speech import channel, paired_turns
from songyan_omni.data_utils import tokenize_for_mer
from validate_meeting_duration import turns


def between_turns(intervals, samples=32000, margin=4000):
    # Exclude the unannotated intro and outro. Every labelled event, including
    # a cough or an unintelligible utterance on a different seat, ends a gap.
    stop = intervals[0][1]
    for left, right, *_ in intervals[1:]:
        yield from range(stop+margin, left-margin-samples+1, samples)
        stop = max(stop, right)


def background(directory, out):
    spans = []
    with sf.SoundFile(out/"background.flac", mode="x", samplerate=16000, channels=1,
                      subtype="PCM_16") as samples:
        for grid in sorted(directory.glob("*_DX01C01.TextGrid")):
            session = grid.name.split("_")[0]
            far = channel(grid)
            for start in between_turns(turns(grid)):
                samples.write(far[start:start+32000])
                spans.append([session, start])
    if not spans:
        raise ValueError("No two-second gaps between annotated turns")
    data = dict(split="train", source="AISHELL-5", url="https://www.openslr.org/159/",
                license="CC BY-SA 4.0", license_url="https://creativecommons.org/licenses/by-sa/4.0/",
                channel="DX01C01", samples=32000, spans=spans,
                changes="Non-overlapping two-second gaps at least 250 ms from transcribed events.")
    (out/"training.json").write_text(json.dumps(data)+"\n")
    print("Interior gaps", len(spans), "sessions", len({r[0] for r in spans}),
          "seconds", 2*len(spans), flush=True)


def choices(directory):
    skipped = Counter()
    for grid in sorted(directory.glob("*_DX01C01.TextGrid")):
        session = grid.name.split("_")[0]
        for item, far, near in paired_turns(directory, session, skipped):
            length, text, _, _, speaker, overlap, start = item
            # Both microphones must have one unambiguous target. Restrict to
            # the shorter mobile window and leave natural pauses intact.
            if length > 160000 or overlap > min(1280, length//20):
                skipped["length_or_overlap"] += 1
                continue
            if not 1 <= len(tokenize_for_mer(text, lang="cmn")) <= 64:
                skipped["text"] += 1
                continue
            if min(np.mean(near**2), np.mean(far**2)) < 1.e-9:
                skipped["missing_signal"] += 1
                continue
            row = dict(session=session, speaker=speaker, start=start, samples=length,
                       overlap=overlap, text=text)
            yield row, near, far
    print("Excluded", dict(skipped), flush=True)


def propose(directory, output):
    counts = Counter()
    with gzip.open(output, "wt") as out:
        for row, _, _ in choices(directory):
            out.write(json.dumps(row, ensure_ascii=False)+"\n")
            counts[row["session"]] += 1
    if not counts:
        raise ValueError("No aligned training turns")
    print("Proposed", sum(counts.values()), "sessions", len(counts), flush=True)


def prepare(directory, out, eligible):
    indices = np.load(eligible, allow_pickle=False)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
            or indices[0] < 0 or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("Expected increasing training row numbers")
    with gzip.open(out/"proposed.jsonl.gz", "rt") as f:
        proposed = list(map(json.loads, f))
    if indices[-1] >= len(proposed):
        raise ValueError("Training row outside the proposal file")
    keep = set(indices.tolist())
    sizes = []
    sessions = Counter()
    with sf.SoundFile(out/"paired.flac", mode="x", samplerate=16000, channels=2,
                      subtype="PCM_16") as signals, gzip.open(out/"references.jsonl.gz", "xt") as refs:
        for i, (row, near, far) in enumerate(choices(directory)):
            if i not in keep:
                continue
            if proposed[i] != row:
                raise ValueError("Source turn changed since screening")
            key = "aishell5:train:{session}:{speaker}:{start}".format(**row)
            refs.write(json.dumps([i, key, "cmn", row["text"]], ensure_ascii=False)+"\n")
            signals.write(np.stack((near, far), axis=1))
            sizes.append(len(near))
            sessions[row["session"]] += 1
    if len(sizes) != len(indices):
        raise ValueError("Missing supervised turns")
    np.save(out/"sizes.npy", np.array(sizes, dtype=np.int32))
    data = dict(split="train", source="AISHELL-5", url="https://www.openslr.org/159/",
                license="CC BY-SA 4.0", license_url="https://creativecommons.org/licenses/by-sa/4.0/",
                channels=["headset", "DX01C01"], records=len(sizes), sessions=len(sessions),
                changes="Aligned excerpts, short utterances with limited overlap, original transcripts")
    (out/"training.json").write_text(json.dumps(data, indent=2)+"\n")
    print("Paired", len(sizes), "sessions", len(sessions), "hours per channel",
          round(sum(sizes)/57600000, 3), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eligible", type=Path)
    mode.add_argument("--background", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.background:
        background(args.raw, args.out)
    elif args.eligible:
        prepare(args.raw, args.out, args.eligible)
    else:
        propose(args.raw, args.out/"proposed.jsonl.gz")
