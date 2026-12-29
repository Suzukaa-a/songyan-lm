#!/usr/bin/env python3
"""Recover mixed technical speech from ML2021 and uncut bilingual speech from NSC.

Usage: python scripts/pack_course_speech.py --input courseSource --out courseSpeech \
    --development /dev/shm/songyan/courseDev --technical /dev/shm/songyan/taiOnly \
    --speech variedRouteSpeech --passages spokenPassage --wild wildPassage --data sourceDev \
    --fleurs /dev/shm/songyan/fleurs --dev /dev/shm/songyan/zhValidation --singapore holdoutSG \
    --golden public_eval --meeting /dev/shm/songyan/meetingOnly
Pass --selected FILE to pack row pairs already isolated from the keyboard and ASR tests.
For complete Singapore recordings also set --conversation and use ASR-PART4 train as input.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
import tarfile

import pyarrow.parquet as pq
import soundfile as sf

from fetch_conversation_training import CREDIT, REPOSITORY
from mine_dialogue_turns import parse_dialogue
from pack_mandarin_readings import blocked_samples
from pack_dialogue_training import write_member
from songyan_omni.data_utils import check_audio_hygiene, decode_audio_bytes_16k, to_simplified, tokenize_for_mer
from songyan_omni.eval_isolator import is_blacklisted_source, normalize_for_isolation
from songyan_omni.unified_batches import read_record

COURSE = "ky552/ML2021_ASR_ST"
REVISION = "1e121cc419e87eed7d4825400baa06f102931944"


def course_text(text):
    # Keep actual English boundaries. Remove spaces between Han characters, never
    # try to infer the speech behind an equation, a symbol or an unspoken number.
    text = to_simplified(text).strip().lower()
    if not re.fullmatch("[a-z一-鿿 '.-]+", text):
        return None
    units = tokenize_for_mer(text)
    en = sum(w.isascii() for w in units)
    if len(units) < 5 or not 0 < en < len(units):
        return None
    return re.sub(r"(?<=[一-鿿]) +(?=[一-鿿])", "", text)


def development_mixed(folder, limit, training=()):
    from songyan_omni.eval_isolator import EvalIsolator
    paths = sorted(folder.glob("dev-*.parquet"))
    items = []
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["audio","transcription"],batch_size=64):
            for r in batch.to_pylist():
                text = course_text(r["transcription"])
                if text:
                    wave = decode_audio_bytes_16k(r["audio"]["bytes"])
                    items.append((wave, text, "cmn", "course_csw"))
    # Compare against older speech too. One English recording can share a
    # technical phrase even when the lecture sources themselves are disjoint.
    dev = EvalIsolator()
    for _, text, _, _ in items:
        dev.add_sample(text)
    collisions = EvalIsolator()
    for text in training:
        if dev.is_leaked(text)[0]:
            collisions.add_sample(text)
    distinct = [row for row in items if not collisions.is_leaked(row[1])[0]]
    print("Course development", len(items), "isolated", len(distinct), flush=True)
    return random.Random(712).sample(distinct, min(limit, len(distinct)))


def reserve(args):
    held = blocked_samples(args)
    for row in map(json.loads, (args.technical/"metadata.jsonl").open()):
        held.add_sample(to_simplified(row["text"]))
    hashes = set()
    dev = sorted(args.development.glob("dev-*.parquet"))
    if len(dev) != 2:
        raise ValueError("Both official ML2021 development shards are needed")
    for path in dev:
        for batch in pq.ParquetFile(path).iter_batches(columns=["audio","transcription","file"],batch_size=64):
            for row in batch.to_pylist():
                held.add_sample(to_simplified(row["transcription"]), row["file"])
                hashes.add(sha256(row["audio"]["bytes"]).digest())
    return held, hashes


def candidates(args, wanted, count):
    src = REPOSITORY if args.conversation else COURSE
    shards = sorted(args.input.glob("train-*.parquet"))
    if is_blacklisted_source(src) or len(shards) != (162 if args.conversation else 13):
        raise ValueError("Check the original training split")
    if args.conversation and json.loads((args.input/"source.json").read_text()) != CREDIT:
        raise ValueError("Expected MERaLiON ASR-PART4")
    held, reserved_audio = reserve(args)
    columns = ["answer"] if args.conversation else ["transcription","file"]
    data = "context" if args.conversation else "audio"
    seen = set()
    for p in shards:
        shard = int(p.name.split("-")[1])
        if wanted is not None and not any(k == shard for k, _ in wanted):
            continue
        start = 0
        for batch in pq.ParquetFile(p).iter_batches(columns=columns+([data] if wanted is not None else []),batch_size=64):
            for row_id, r in enumerate(batch.to_pylist(), start):
                if wanted is not None and (shard, row_id) not in wanted:
                    continue
                count["checked"] += 1
                if args.conversation:
                    tokens, _, _ = parse_dialogue(r["answer"])
                    en = sum(w.isascii() for w in tokens)
                    text = " ".join(tokens)
                    if min(en, len(tokens)-en) < 3 or not re.fullmatch("[a-z一-鿿' ]+", text):
                        continue
                    uid = f"sg_{shard}_{row_id}"
                else:
                    text = course_text(r["transcription"])
                    uid = r["file"]
                if not text:
                    count["unsupported"] += 1
                    continue
                if held.is_leaked(text, src, uid)[0]:
                    count["reserved"] += 1
                    continue
                key = normalize_for_isolation(text)
                if key in seen:
                    count["repeat"] += 1
                    continue
                seen.add(key)
                if wanted is None:
                    yield shard, row_id, text, None
                    continue
                blob = r[data]["bytes"]
                if sha256(blob).digest() in reserved_audio:
                    raise ValueError("Audio overlaps development data")
                yield shard, row_id, text, blob
            start += batch.num_rows


def store_clip(tar, uid, wave):
    data = io.BytesIO()
    sf.write(data, wave, 16000, format="FLAC", subtype="PCM_16")
    name = uid+".flac"
    payload = data.getvalue()
    offset = write_member(tar, name, payload)
    return dict(member=name, size=len(payload), offset=offset, duration=len(wave)/16000)


def pack(args, selected, counts):
    prefix, source = ("nsc", REPOSITORY) if args.conversation else ("ml2021", COURSE)
    folder = args.out/"real_shards"
    folder.mkdir(exist_ok=True)
    archive = folder/(prefix+".tar")
    total = 0.
    with tarfile.open(archive, "w") as tar, (args.out/"train.jsonl").open("w") as index, \
            gzip.open(args.out/"train.jsonl.gz", "wt") as labels:
        for shard, i, text, blob in candidates(args, selected, counts):
            wave = decode_audio_bytes_16k(blob)
            if wave is None:
                raise ValueError("Unreadable recording in the official archive")
            ok, reason, _ = check_audio_hygiene(wave, min_dur=.7, max_dur=35.)
            if not ok:
                counts[reason] += 1
                continue
            uid = f"{prefix}_{shard:03d}_{i:05d}"
            row = dict(source=source, id=uid, text=text, group="csw", lang="cmn", is_csw=True, is_synth=False,
                       is_regional=False, tar=archive.name, label_source="published transcript",
                       **store_clip(tar, uid, wave))
            total += row["duration"]
            line = json.dumps(row, ensure_ascii=False, separators=(",",":"))
            print(line, file=index)
            print(line, file=labels)
            counts["accepted"] += 1
    if counts["checked"] != len(selected) or not counts["accepted"]:
        raise ValueError("The selected public training rows do not match the original release")
    with (args.out/"train.jsonl").open() as records:
        for i, row in enumerate(map(json.loads, records)):
            if i % 53 == 0:
                read_record(args.out, row)
    print("Mixed training", source, dict(counts), round(total/3600,3), "hours",
          archive.stat().st_size, "index", (args.out/"train.jsonl.gz").stat().st_size, flush=True)


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    counts = Counter()
    if args.selected:
        pairs = json.loads(gzip.decompress(args.selected.read_bytes()))
        pack(args, set(map(tuple,pairs)), counts)
    else:
        path = args.out/"candidates.jsonl.gz"
        with gzip.open(path, "wt") as f:
            for shard, i, text, _ in candidates(args, None, counts):
                print(json.dumps([shard, i, text],ensure_ascii=False), file=f)
                counts["eligible"] += 1
        print("Isolated course training transcripts", dict(counts), path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("input","out","development","technical","speech","passages","wild","data","fleurs",
                "dev","singapore","golden","meeting"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--selected",type=Path)
    parser.add_argument("--conversation",action="store_true")
    run(parser.parse_args())
