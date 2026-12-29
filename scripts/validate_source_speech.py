#!/usr/bin/env python3
"""Evaluate on source-held-out speech. No examples leave the evaluator.

Usage: python scripts/validate_source_speech.py --data sourceDev --golden public_eval \
    --pool pool --acoustic sense_small --base turnRouted/step_001400.pt \
    --router speechMode/step_000800.pt --mixed topMix/step_001800.pt deepMix/step_003000.pt
The inputs are CAiRE/ASCEND main validation (ascend.parquet), and OpenSLR LibriSpeech
validation clean and other (clean.parquet and other.parquet). The long English probe
joins adjacent utterances within a chapter. It is not the official LibriSpeech WER.
"""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from pathlib import Path
import io
import json
import random

import numpy as np
import soundfile as sf

from analyze_unified_csw import errors, summarize
from eval_upper_expert import restore
from prepare_read_speech import passages
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips
from train_long_speech import load_detector
from train_speech_mode import load_trunk
from validate_upper_expert import validate


def rows(path):
    import pyarrow.parquet as parquet

    for batch in parquet.ParquetFile(path).iter_batches(batch_size=64):
        yield from batch.to_pylist()


def audio(row):
    wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if rate != 16000 or wave.ndim != 1 or not len(wave):
        raise ValueError("Expected mono 16 kHz validation recordings")
    return wave


def conversation(data, golden):
    # The original ASCEND ids restart at zero in each split. Compare audio, not ids.
    by_length = defaultdict(list)
    for clip in load_clips(golden):
        if clip.split.startswith("ascend"):
            wav = clip.load()
            by_length[len(wav)].append(wav)
    seen = Counter()
    for row in rows(data / "ascend.parquet"):
        w = audio(row)
        if any(np.array_equal(w, old) for old in by_length[len(w)]):
            raise ValueError("A Golden evaluation recording occurs in the ASCEND validation file")
        key = "asc_" + row["language"]
        seen[key] += 1
        lang = "en" if row["language"] == "en" else "cmn"
        yield (w, row["transcription"], lang, key), str(row["original_speaker_id"])
    print("Conversation", dict(seen), flush=True)


def reading_blocks(data, limit=200):
    # Only consecutive utterances by the same narrator for a single chapter.
    # Draw in speaker rounds so a small number of long chapters cannot dominate.
    for name in ("clean", "other"):
        pool = defaultdict(list)
        parts = ((r["id"], audio(r), r["text"], True) for r in rows(data / (name + ".parquet")))
        for block in passages(parts, 32 * 16000):
            if sum(len(w) for _, w, _ in block) >= 16 * 16000:
                pool[block[0][0].split("-")[0]].append(block)
        rng = random.Random(48913)
        for blocks in pool.values():
            rng.shuffle(blocks)
        n = 0
        while pool and n < limit:
            for speaker in rng.sample(sorted(pool), len(pool)):
                block = pool[speaker].pop()
                yield [(w, t) for _, w, t in block], speaker, "book_" + name
                if not pool[speaker]:
                    del pool[speaker]
                n += 1
                if n == limit:
                    break


def readings(data, limit=200):
    for block, speaker, name in reading_blocks(data, limit):
        waves, phrases = zip(*block)
        yield (np.concatenate(waves), " ".join(phrases), "en", name), speaker


def report(name, examples, people, predictions, stats, baseline=None):
    print("Transfer", name, json.dumps({k: round(float(v.mean()), 3) for k, v in stats.items()}), flush=True)
    groups, switches, routes = defaultdict(list), [], Counter()
    for (wave, text, lang, key), speaker, (hyp, mode) in zip(examples, people, predictions, strict=True):
        routes[key, mode] += 1
        groups[key].append(speaker)
        if key == "asc_mixed":
            switches.append(errors(tokenize_for_mer(text), tokenize_for_mer(hyp)))
    if switches:
        summary = summarize(switches)
        print("Transitions", name, {k: summary[k] for k in ("switch_exact", "span_exact", "english_miss",
                                                           "chinese_miss")}, flush=True)
    if baseline is None:
        print("Counts", {k: (len(v), len(set(v))) for k, v in groups.items()}, routes, flush=True)
        return
    for key in ("asc_mixed", "book_clean", "book_other"):
        if key not in groups:
            continue
        labels = np.asarray(groups[key])
        change = stats[key] - baseline[key]
        values = [float(change[labels == speaker].mean()) for speaker in sorted(set(labels))]
        by_speaker = [round(x, 2) for x in sorted(values)] if key == "asc_mixed" else []
        print("Paired", name, key, round(float(change.mean()), 3), "utterances better/worse",
              int((change < 0).sum()), int((change > 0).sum()), "speakers better/worse",
              sum(x < 0 for x in values), sum(x > 0 for x in values), by_speaker, flush=True)


def run(args):
    samples = list(conversation(args.data, args.golden))
    if args.english:
        samples.extend(readings(args.data))
    samples.sort(key=lambda pair: len(pair[0][0]))
    examples, people = zip(*samples)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    detector = load_detector(args.pool / "voice.pt")
    baseline = None
    options = [("shared", None, None)]
    options.extend((str(path), path, None) for path in args.mixed)
    options.extend((str(path), None, path) for path in args.english)
    for name, mixed, english in options:
        router, experts = restore(Namespace(router=args.router, mixed=mixed, english=english), draft)
        predictions = []
        scores = validate(draft, trunk, experts, router, detector, examples, predictions=predictions)
        report(name, examples, people, predictions, scores, baseline)
        if baseline is None:
            baseline = scores
    draft.close()


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    for opt in ("data", "golden", "base", "pool", "acoustic", "router"):
        ap.add_argument("--" + opt, type=Path, required=True)
    for opt in ("mixed", "english"):
        ap.add_argument("--" + opt, type=Path, nargs="+", default=[])
    run(ap.parse_args())
