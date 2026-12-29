#!/usr/bin/env python3
"""Compare unprompted transcription of technical switches on the official ML2021 test lectures.

Usage: python scripts/validate_lecture_mixing.py --test /dev/shm/songyan/lectureOnly \
    --prepare lectureTransfer --course courseSource --dev /dev/shm/songyan/courseDev
Use --model DIR --native DIR --expert FILE --phrases FILE or --reference DIR with --name LABEL.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from songyan_omni.data_utils import decode_audio_bytes_16k
from songyan_omni.eval_isolator import EvalIsolator


def prepare(args):
    import pyarrow.parquet as pq
    from pack_course_speech import course_text
    from score_training_speech import from_experiment

    reserved = EvalIsolator()
    waves, lessons = set(), set()
    for path in [*args.course.glob("train-*.parquet"), *args.dev.glob("dev-*.parquet")]:
        for batch in pq.ParquetFile(path).iter_batches(columns=["file", "audio"], batch_size=64):
            for r in batch.to_pylist():
                lessons.add(Path(r["file"]).parent.name)
                waves.add(sha256(r["audio"]["bytes"]).digest())
    for pool in from_experiment(args.prepare).values():
        for _, row in pool:
            reserved.add_sample(row["text"])
    files = sorted(args.test.glob("test-*.parquet"))
    if len(files) != 9 or not lessons:
        raise ValueError("Supply all official training, development and test lectures")
    counts, topics = Counter(), Counter()
    with (args.test/"clips.f32").open("xb") as data, (args.test/"test.jsonl").open("x") as dest:
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(columns=["file","transcription","audio"], batch_size=64):
                for row in batch.to_pylist():
                    topic = Path(row["file"]).parent.name
                    counts["official"] += 1
                    text = course_text(row["transcription"])
                    if not text:
                        continue
                    counts["mixed"] += 1
                    if topic in lessons:
                        counts["shared_topic"] += 1
                        continue
                    content = row["audio"]["bytes"]
                    signature = sha256(content).digest()
                    if signature in waves:
                        counts["shared_audio"] += 1
                        continue
                    reason = reserved.is_leaked(text)
                    if reason[0]:
                        counts[reason[1]] += 1
                        continue
                    waves.add(signature)
                    pcm = decode_audio_bytes_16k(content)
                    if pcm is None or len(pcm) < 400:
                        raise ValueError("An eligible test recording could not be decoded")
                    entry = dict(start=data.tell()//4, samples=len(pcm), lesson=topic, text=text)
                    data.write(pcm.astype("<f4", copy=False).tobytes())
                    print(json.dumps(entry, ensure_ascii=False), file=dest)
                    counts["isolated"] += 1
                    topics[topic] += 1
            print("Lectures", path.name, dict(counts), flush=True)
    print("Lecture test", len(topics), "topics", "excluded train and dev topics", len(lessons),
          "seconds", (args.test/"clips.f32").stat().st_size//64000, flush=True)


def cases(root):
    pcm = np.memmap(root/"clips.f32", dtype="<f4", mode="c")
    rows = sorted(map(json.loads, (root/"test.jsonl").open()), key=lambda r: -r["samples"])
    return [(pcm[r["start"]:r["start"]+r["samples"]], r["text"], "cmn", r["lesson"]) for r in rows]


def clustered(rows, values, control):
    """Resample lectures, preserving clip counts and pairing within each selected lecture."""
    delta = 100*(values[:, 1]-control[:, 1])/values[:, 0]
    groups, ids = np.unique([r[3] for r in rows], return_inverse=True)
    draws = np.random.default_rng(98206).integers(len(groups), size=(10000, len(groups)))
    weights = np.bincount(ids)
    rates = np.bincount(ids, weights=delta)[draws].sum(1)/weights[draws].sum(1)
    return dict(lessons=len(groups), n=len(rows), difference=round(float(delta.mean()), 4),
                interval=np.percentile(rates, [2.5, 97.5]).round(4).tolist())


def run(args):
    from validate_spontaneous_switches import score
    sample = cases(args.test)
    if args.reference:
        import torch
        from validate_spontaneous_switches import reference
        torch.set_num_threads(3)
        torch.cuda.set_per_process_memory_fraction(.17)
        output = reference(args.reference, sample, args.batch, official=True)
    else:
        from validate_mobile_branches import recognize
        output = recognize(args, sample)
    rates = score(args.name, sample, output)
    np.save(args.test/(args.name+".npy"), rates)
    for name in args.compare:
        other = np.load(args.test/(name+".npy"))
        if not np.array_equal(other[:, [0, 3]], rates[:, [0, 3]]):
            raise ValueError("Score the same clips in the same order")
        print("Lecture comparison", args.name, name, clustered(sample, rates, other), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    for arg in ("prepare", "model", "reference"):
        group.add_argument("--"+arg, type=Path)
    for arg in ("native", "expert", "phrases", "course", "dev"):
        parser.add_argument("--"+arg, type=Path)
    parser.add_argument("--name")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--compare", nargs="*", default=[])
    config = parser.parse_args()
    if config.prepare:
        if not config.course or not config.dev:
            parser.error("Supply --course and --dev for disjointness checks")
        prepare(config)
    else:
        if not config.name or (not config.reference and not (config.native and config.expert)):
            parser.error("Supply --name and a reference or native model")
        run(config)
