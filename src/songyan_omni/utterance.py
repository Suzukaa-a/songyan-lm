"""Split long utterances at quiet frames without dropping or duplicating audio."""

import math

import numpy as np


def split_wave(wave, seconds):
    limit = int(seconds * 16000)
    if not limit or len(wave) <= limit:
        return [wave]
    if limit < 16000:
        raise ValueError("Choose a segment length of at least one second")
    count = math.ceil(len(wave) / limit)
    hop = 160
    power = np.square(wave[:len(wave)//hop*hop].reshape(-1, hop), dtype=np.float64).mean(axis=1)
    # Prefer a sustained pause over a zero crossing. Give the middle 40 ms extra weight.
    smoothed = np.convolve(power, np.ones(16)/16, "same") + np.convolve(power, np.ones(4)/4, "same")
    cuts = [0]
    for i in range(1, count):
        middle = round(i * len(wave) / count / hop)
        radius = min(200, int(.23 * len(wave) / count / hop))
        candidates = np.arange(middle-radius, middle+radius+1)
        cost = 10*np.log10(smoothed[candidates]+1.e-12) + 6*((candidates-middle)/radius)**2
        cuts.append(int(candidates[cost.argmin()])*hop)
    cuts.append(len(wave))
    return [wave[a:b] for a, b in zip(cuts, cuts[1:])]


def join_text(parts):
    result = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if result and result[-1].isascii() and part[0].isascii() and part[0].isalnum():
            result += " "
        result += part
    return result


def transcribe_batch(run, waves, contexts, seconds):
    if not seconds:
        return run(waves, contexts)
    groups = [[] for _ in waves]
    parts = []
    for i, wave in enumerate(waves):
        for piece in split_wave(wave, seconds):
            parts.append((len(piece), i, len(groups[i]), piece))
            groups[i].append("")
    parts.sort(key=lambda p: p[0])
    for a in range(0, len(parts), len(waves)):
        batch = parts[a:a+len(waves)]
        texts = run([p[-1] for p in batch], [contexts[p[1]] for p in batch])
        for (_, i, j, _), text in zip(batch, texts, strict=True):
            groups[i][j] = text
    return [join_text(g) for g in groups]


def development_clips(root, *, independent=False):
    """Pair unchanged validation audio with held-out concatenations for long-form diagnostics."""
    import json
    from collections import defaultdict
    from dataclasses import dataclass
    from pathlib import Path
    import random

    from .golden import Clip
    from .unified_batches import bucket, read_record

    @dataclass(frozen=True)
    class Example(Clip):
        segments: tuple = ()

        def load(self):
            return np.concatenate([read_record(root, r) for r in self.segments])

    def example(records, long):
        first = records[0]
        return Example(("long_" if long else "short_")+bucket(first), "+".join(r["member"] for r in records),
                       Path(root), first["lang"], sum(r["duration"] for r in records),
                       join_text(r["text"] for r in records), segments=tuple(records))

    clips = []
    groups = defaultdict(list)
    manifest = root / ("independent.jsonl" if independent else "val.jsonl")
    for line in manifest.open():
        row = json.loads(line)
        clips.append(example([row], False))
        groups[bucket(row), row["lang"]].append(row)
    rng = random.Random(5103)
    for rows in groups.values():
        rng.shuffle(rows)
        parts = []
        total = 0
        for row in rows:
            if total + row["duration"] > 34.5:
                if len(parts) >= 2 and total >= 20:
                    clips.append(example(parts, True))
                parts, total = [], 0.
            if row["duration"] > 20.:
                continue
            parts.append(row)
            total += row["duration"]
        if len(parts) >= 2 and total >= 20:
            clips.append(example(parts, True))
    return sorted(clips, key=lambda c: c.seconds)
