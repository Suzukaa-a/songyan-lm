#!/usr/bin/env python3
"""Pair simultaneous distant and close channels in AISHELL-5, without dereverberation.

Usage: python scripts/prepare_car_speech.py --archive Dev.tar.gz --root car
       python scripts/eval_commute_audio.py --root car --conditions original close ...
Use human timestamps for the two-channel diagnostic only. The distant microphone
is always DX01C01, including when another seat would have a clearer signal.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import soundfile as sf

from songyan_omni.data_utils import tokenize_for_mer
from validate_meeting_duration import turns


def read_channels(archive, root):
    # Read only the fixed microphone and the headsets. Never extract archive paths.
    directory = root/"raw"
    directory.mkdir(parents=True, exist_ok=True)
    sessions = set()
    with tarfile.open(archive, "r|gz") as source:
        for entry in source:
            match = re.fullmatch(r"(?:Dev|Eval\d+)/(\d+)/(DA\d\d|DX01C01)\.(TextGrid|wav)", entry.name)
            if not entry.isfile() or not match:
                continue
            session, channel, ext = match.groups()
            sessions.add(session)
            path = directory/f"{session}_{channel}.{ext}"
            path.write_bytes(source.extractfile(entry).read())
    if not sessions:
        raise ValueError("Missing AISHELL-5 recordings")
    return sorted(sessions)


def names(grid):
    tiers = re.split(r'item\s*\[\d+\]:', grid.read_text(encoding="utf-8-sig"))[1:]
    return [re.search(r'name\s*=\s*"(.*?)"', t)[1] for t in tiers if 'IntervalTier' in t]


def channel(path):
    x, rate = sf.read(path.with_suffix(".wav"), dtype="float32")
    if rate != 16000 or x.ndim != 1:
        raise ValueError("Expected a 16 kHz mono channel")
    return x


def examples(root, session, skipped):
    yield from paired_turns(root/"raw", session, skipped)


def paired_turns(directory, session, skipped):
    far = directory/f"{session}_DX01C01.TextGrid"
    distant = channel(far)
    speakers = names(far)
    headsets = {}
    for grid in sorted(far.parent.glob(f"{session}_DA*.TextGrid")):
        speaker, = names(grid)
        if speaker in headsets:
            raise ValueError("Ambiguous close microphone")
        headsets[speaker] = (channel(grid), set((a, b, t) for a, b, _, t in turns(grid)))
    intervals = turns(far)
    for a, b, i, t in intervals:
        if re.search(r'[<>\[\]#*(){}]', t) or not tokenize_for_mer(t, lang="cmn"):
            skipped["unclear"] += 1
            continue
        if not 8000 <= b-a <= 30*16000:
            skipped["duration"] += 1
            continue
        if speakers[i] not in headsets:
            skipped["no headset"] += 1
            continue
        close, same = headsets[speakers[i]]
        if (a, b, t) not in same or a < 0 or b > min(len(distant), len(close)):
            skipped["unaligned"] += 1
            continue
        # Count the union of overlaps. Keep non-lexical noises and unclear speech
        # in that union even when their own transcripts are excluded from MER.
        stop = a
        overlap = 0
        for left, right, j, _ in intervals:
            if left >= b:
                break
            if i != j and right > stop:
                overlap += min(right, b)-max(left, stop)
                stop = min(right, b)
        yield [b-a, t, "cmn", session, i, overlap, a], distant[a:b], close[a:b]


def prepare(archive, root):
    sessions = read_channels(archive, root)
    skipped = Counter()
    labels = []
    with (root/"original.f32").open("wb") as distant, (root/"close.f32").open("wb") as close:
        for session in sessions:
            for row, far, near in examples(root, session, skipped):
                far.astype("<f4", copy=False).tofile(distant)
                near.astype("<f4", copy=False).tofile(close)
                labels.append(row)
    if not labels:
        raise ValueError(f"No paired speech in the archive: {skipped}")
    np.save(root/"sizes.npy", [row[0] for row in labels])
    with gzip.open(root/"labels.json.gz", "wt", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False)
    print("Sessions", len(sessions), "paired", len(labels), "overlap", sum(r[5]>0 for r in labels),
          "hours", round(sum(r[0] for r in labels)/57600000, 3), "skipped", dict(skipped), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.root)
