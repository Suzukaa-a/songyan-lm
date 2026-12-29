#!/usr/bin/env python3
"""Measure dictation accuracy at several speaking rates on the same recordings.

Usage: PYTHONPATH=src python scripts/eval_dictation_tempo.py --golden golden \
    --native build --bundle unpacked-speech --rates 1 1.25 1.5 --slowdown 0.84 \
    --out tempo.jsonl

With --indices, replay exactly the listed zero-based indices in (split, uid) order.
Without it, replay speech with at least six units and a second of active audio
from the Mandarin and mixed-language panels. --natural-fast takes only sentences
above the 75th percentile of units per active second within each source.
Use --natural-fast --rates 1 --slowdown 0.84 to compare fast speech to itself.
Speed changes require FFmpeg.
--pad-ms adds a separate comparison with silence on both ends of the received audio.
Only audio reaches the recognizer. References are used for selection and scoring.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import subprocess

import numpy as np

from analyze_unified_csw import align
from eval_native_golden import Recording, open_bundle, pcm16
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips


SPLITS = ("ascend_csw", "cs_dialogue_test", "ascend_zh", "contextasr_cmn", "wsc_chuan_mandarin")


def atempo(pcm, rate, ffmpeg):
    if rate == 1:
        return pcm
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-filter_threads", "1", "-f", "s16le",
        "-ar", "16000", "-ac", "1", "-i", "pipe:0", "-af", f"atempo={rate:.8f}",
        "-f", "s16le", "pipe:1",
    ]
    return subprocess.run(command, input=pcm, stdout=subprocess.PIPE, check=True).stdout


def active_seconds(wave):
    # Trim low-energy edges for the pace estimate only. Preserve interior pauses.
    count = len(wave) // 320
    if not count:
        return len(wave) / 16000
    frames = wave[:count * 320].reshape(count, 320)
    power = np.mean(frames * frames, axis=1)
    voiced = np.flatnonzero(power > max(1e-7, np.quantile(power, 0.95) * 0.002))
    return float(voiced[-1] - voiced[0] + 1) * 0.02 if len(voiced) else len(wave) / 16000


def sample(clip, *, exact=False):
    ref = tokenize_for_mer(clip.text, lang=clip.lang)
    if not exact and len(ref) < 6:
        return None
    wave = clip.load()
    seconds = active_seconds(wave)
    if not exact and seconds < 1:
        return None
    return ref, wave, seconds


def fast_indices(clips, ids):
    # A Chinese character and an English word have different typical durations.
    # Rank within each source to keep language mix from determining membership.
    by_source = defaultdict(list)
    for i in ids:
        data = sample(clips[i])
        if data is not None:
            ref, _, seconds = data
            by_source[clips[i].split].append((i, len(ref) / seconds))
    selected = []
    for rows in by_source.values():
        cutoff = np.quantile([pace for _, pace in rows], 0.75)
        selected.extend(i for i, pace in rows if pace > cutoff)
    return selected


def measure(decode, clip, idx, args):
    data = sample(clip, exact=args.indices is not None)
    if data is None:
        return
    ref, wave, seconds = data
    if not ref or seconds == 0:
        raise ValueError(f"Missing reference or audio at recording {idx}")
    original = pcm16(wave)
    for rate in args.rates:
        # A microphone receives the fast signal. Slowing a clean original instead
        # would remove the artifacts of time compression from just one condition.
        received = atempo(original, rate, args.ffmpeg)
        conditions = [(1.0, 0, received)]
        if args.slowdown:
            conditions.append((args.slowdown, 0, atempo(received, args.slowdown, args.ffmpeg)))
        if args.pad_ms:
            edge = bytes(32 * args.pad_ms)
            conditions.append((1.0, args.pad_ms, edge + received + edge))
        for factor, pad, pcm in conditions:
            text, elapsed, tail = decode(pcm)
            hyp = tokenize_for_mer(text, lang=clip.lang)
            aligned, extra, edits = align(ref, hyp)
            deleted = aligned.count(None)
            yield dict(
                index=idx, split=clip.split, rate=rate, correction=factor, pad_ms=pad,
                source_units_per_s=len(ref) / seconds, audio_s=len(pcm) / 32000,
                units=len(ref), edits=edits, substitutions=edits - deleted - len(extra),
                deletions=deleted, insertions=len(extra), empty=not hyp,
                decode_s=elapsed, finish_s=tail,
            )


def summary(rows):
    edits = sum(row["edits"] for row in rows)
    return {
        "sentences": len(rows),
        "sentence_mer_pct": round(100 * np.mean([r["edits"] / r["units"] for r in rows]), 3),
        "pooled_mer_pct": round(100 * edits / sum(row["units"] for row in rows), 3),
        **{key: sum(row[key] for row in rows) for key in ("substitutions", "deletions", "insertions", "empty")},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("native", "bundle", "golden", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--indices", type=Path)
    panel.add_argument("--natural-fast", action="store_true")
    parser.add_argument("--rates", nargs="+", type=float, default=[1.0, 1.25, 1.5])
    parser.add_argument("--slowdown", type=float)
    parser.add_argument("--pad-ms", type=int, default=0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if any(not 0.5 <= rate <= 2 for rate in args.rates) or len(set(args.rates)) != len(args.rates):
        parser.error("Use distinct rates from 0.5 through 2")
    if args.slowdown is not None and not 0.5 <= args.slowdown < 1:
        parser.error("The correction factor must be at least 0.5 and less than 1")
    if not 0 <= args.pad_ms < 30000:
        parser.error("Padding must fit within the recording limit")
    clips = sorted(load_clips(args.golden), key=lambda clip: (clip.split, clip.uid))
    ids = [i for i, clip in enumerate(clips) if clip.split in SPLITS]
    if args.indices:
        selected = [int(i) for i in args.indices.read_text().split()]
        if not selected or len(set(selected)) != len(selected) or set(selected).difference(ids):
            parser.error("Select distinct Mandarin or code-switching recordings")
        ids = selected
    elif args.natural_fast:
        ids = fast_indices(clips, ids)
    groups = defaultdict(list)
    with closing(open_bundle(args.native, args.bundle)) as model, args.out.open("x") as out:
        decode = Recording(model)
        for j, idx in enumerate(ids):
            for row in measure(decode, clips[idx], idx, args):
                print(json.dumps(row), file=out, flush=True)
                groups[row["split"], row["rate"], row["correction"], row["pad_ms"]].append(row)
            if (j + 1) % 16 == 0:
                print(f"Replayed {j + 1} of {len(ids)}", flush=True)
    if not groups:
        parser.error("No recordings met the duration and reference length requirements")
    totals = defaultdict(list)
    for (split, rate, correction, pad), rows in sorted(groups.items()):
        print(json.dumps(dict(split=split, rate=rate, correction=correction, pad_ms=pad, **summary(rows))))
        totals[rate, correction, pad].extend(rows)
    for (rate, correction, pad), rows in sorted(totals.items()):
        print(json.dumps(dict(split="all", rate=rate, correction=correction, pad_ms=pad, **summary(rows))))


if __name__ == "__main__":
    main()
