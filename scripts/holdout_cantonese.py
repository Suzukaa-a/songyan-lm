#!/usr/bin/env python3
"""Partition YODAS Cantonese by video for a language classifier and an independent diagnostic.

Usage: python scripts/holdout_cantonese.py --input independentYue --speech readSpeech \
  --golden public_eval --out heldYue
For the training partition, add --route-ids eligible.json.gz --held heldYue --source-dev sourceDev
  --extra-dev pairedAll spokenR4 and point --out to a new directory.
No caption is a transcription target. Training records store only the language and audio location.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile

from prepare_yodas_yue import videos
from songyan_omni.data_utils import check_audio_hygiene, decode_audio_bytes_16k, encode_flac_16k, to_simplified
from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.golden import load_clips


def reserved(video_id):
    # Reserve a complete source video, including captions that fail a later audio check.
    return hashlib.blake2b(video_id.encode(), digest_size=1).digest()[0] % 4 == 0


def grams(text):
    return {text[i:i+12] for i in range(len(text)-11)}


def select_segments(groups, allow=None):
    if allow is None:
        return {k: v for k, v in groups.items() if reserved(k)}
    result = {}
    for key, items in groups.items():
        if not reserved(key):
            clips = [(a, b, t) for a, b, t in items if f"{key}_{a}_{b}" in allow]
            if clips:
                result[key] = clips
    return result


def candidates(root, shard, allow=None):
    import pyarrow.parquet as pq
    table = pq.read_table(root/"metadata"/f"{shard:04d}.parquet", columns=["id", "transcript"])
    return select_segments(videos(table.to_pylist()), allow)


def exclude(proposals, speech, golden):
    unique = set()
    windows = set()
    for pool in proposals:
        for group in pool.values():
            for _, _, t in group:
                k = normalize_for_isolation(to_simplified(t))
                unique.add(k)
                windows.update(grams(k))
    def collisions():
        for name in ("train.jsonl", "dev.jsonl"):
            with (speech/name).open() as f:
                for r in map(json.loads, f):
                    if r["lang"] != "en":
                        yield r["text"]
        for c in load_clips(golden):
            yield c.text
    blocked = set()
    for t in collisions():
        k = normalize_for_isolation(to_simplified(t))
        if k in unique:
            blocked.add(k)
        blocked.update(grams(k) & windows)
    return blocked


def run(args):
    training = bool(args.route_ids)
    allow = protected = None
    if training:
        from pack_dialogue_training import protected as dev_filter
        if not args.held or not args.source_dev:
            raise ValueError("Specify the held Cantonese videos and the independent validation source")
        with gzip.open(args.route_ids) as f:
            allow = set(json.load(f))
        protected = dev_filter(args.speech, args.source_dev)
        for root in [args.held, *args.extra_dev]:
            with (root/"dev.jsonl").open() as f:
                for r in map(json.loads, f):
                    protected.add_sample(r["text"], r["member"])
    proposals = [candidates(args.input, i, allow) for i in args.shards]
    print("Training" if training else "Reserved", sum(map(len, proposals)), "videos", flush=True)
    seen = exclude(proposals, args.speech, args.golden)
    stats = Counter()
    args.out.mkdir(exist_ok=True, parents=True)
    folder = args.out/"real_shards"
    folder.mkdir(exist_ok=True)
    manifest, audio = ("language.jsonl", "language.tar") if training else ("dev.jsonl", "held.tar")
    with (args.out/manifest).open("x") as f, tarfile.open(folder/audio, "x:") as dest:
        for shard, pool in zip(args.shards, proposals, strict=True):
            with tarfile.open(args.input/"audio"/f"{shard:04d}.tar", "r:") as tar:
                for item in tar:
                    key = Path(item.name)
                    if not item.isfile() or key.suffix == ".json" or key.stem not in pool:
                        continue
                    wave = decode_audio_bytes_16k(tar.extractfile(item).read())
                    if wave is None:
                        stats["decode_failed"] += 1
                        continue
                    choices = pool.pop(key.stem)
                    random.Random(key.stem).shuffle(choices)
                    count = 0
                    for start, end, text in choices:
                        fingerprint = normalize_for_isolation(to_simplified(text))
                        if fingerprint in seen or grams(fingerprint) & seen:
                            stats["overlap"] += 1
                            continue
                        if training and any(protected.is_leaked(t)[0] for t in (text, to_simplified(text))):
                            stats["validation_overlap"] += 1
                            continue
                        if start < 0 or end*16 > len(wave):
                            continue
                        clip = wave[start*16:end*16]
                        ok, reason, _ = check_audio_hygiene(clip, min_dur=1.5, max_dur=16.)
                        if not ok:
                            stats[reason] += 1
                            continue
                        data = encode_flac_16k(clip)
                        info = tarfile.TarInfo(f"{key.stem}_{start}_{end}.flac")
                        info.size = len(data)
                        offset = dest.offset+512
                        dest.addfile(info, io.BytesIO(data))
                        row = dict(member=info.name, tar=audio, video=key.stem, source="espnet/yodas3.1:yue",
                                   duration=len(clip)/16000, lang="yue", size=info.size, offset=offset)
                        if not training:
                            row.update(text=text, group="yue", val_bucket="out_of_domain")
                        print(json.dumps(row, ensure_ascii=False), file=f)
                        seen.add(fingerprint)
                        stats["clips"] += 1
                        stats["samples"] += len(clip)
                        count += 1
                        if count == args.per_video:
                            break
                    stats["videos"] += int(count > 0)
                    if stats["videos"] % 10 == 0:
                        print("Scanned", stats, flush=True)
    print("Available", stats, "hours", round(stats["samples"]/57600000, 2), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("input", "speech", "golden", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--shards", type=int, nargs="+", default=[0, 1])
    p.add_argument("--per-video", type=int, default=12)
    p.add_argument("--route-ids", type=Path)
    p.add_argument("--source-dev", type=Path)
    p.add_argument("--held", type=Path)
    p.add_argument("--extra-dev", type=Path, nargs="*", default=[])
    run(p.parse_args())
