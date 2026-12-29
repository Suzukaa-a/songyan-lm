#!/usr/bin/env python3
"""Select individual parliamentary recordings for long English speech training.

Usage: python scripts/prepare_parliament_speech.py --out /dev/shm/songyan/parliament \
    --speech readSpeech --data sourceDev --narration spokenR4 --golden public_eval \
    --fleurs /dev/shm/songyan/fleurs --singapore holdoutSG --start 0 --stop 1
Proposals require the separate typing and protected transcript check before training.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import requests
import soundfile as sf

from fetch_conversation_training import fetch
from mine_dialogue_turns import parse_dialogue
from pack_dialogue_training import protected
from songyan_omni.data_utils import check_audio_hygiene
from songyan_omni.golden import load_clips
from songyan_omni.english_isolation import EnglishSpeechControl

SOURCE = "facebook/voxpopuli"
REVISION = "42f01879c780b4a2e90ec0b4f616c2ece526e4f1"
DATA = f"https://huggingface.co/datasets/{SOURCE}/tree/{REVISION}/en"


def sources():
    response = requests.get(f"https://huggingface.co/api/datasets/{SOURCE}/tree/{REVISION}/en", timeout=30)
    response.raise_for_status()
    return {Path(item["path"]).name: item for item in response.json() if item["path"].endswith(".parquet")}


def materialize(root, entry):
    fetch(root, entry, repository=SOURCE, revision=REVISION)
    return root / Path(entry["path"]).name


def reserved(args, files):
    held = protected(args.speech, args.data)
    with (args.narration / "dev.jsonl").open() as f:
        for r in map(json.loads, f):
            if r["group"].startswith("narrated_"):
                held.add_sample(r["text"])
    for c in load_clips(args.golden):
        held.add_sample(c.text)
    for file in args.fleurs.glob("*/test.tsv"):
        for line in file.read_text().splitlines():
            held.add_sample(line.split("\t")[2])
    for file in args.singapore.glob("test-*.parquet"):
        for r in pq.read_table(file, columns=["answer"]).to_pylist():
            held.add_sample(" ".join(parse_dialogue(r["answer"])[0]))
    speakers = set()
    for split in ("validation", "test"):
        src = materialize(args.out, files[split+"-00000-of-00001.parquet"])
        for r in pq.read_table(src, columns=["audio_id", "normalized_text", "speaker_id"]).to_pylist():
            held.add_sample(r["normalized_text"], r["audio_id"])
            speakers.add(r["speaker_id"])
    return held, speakers


def clean_text(row):
    return " ".join(row["normalized_text"].lower().replace(";", " ").split())


def select(path, held, speakers, selected, shard, recurring=False):
    tag = SOURCE+":en/train"
    if recurring:
        control = EnglishSpeechControl(held)
        for r in pq.read_table(path, columns=["speaker_id", "audio_id", "normalized_text",
                                               "is_gold_transcript"]).to_pylist():
            if r["is_gold_transcript"] and r["speaker_id"] and r["speaker_id"] not in speakers:
                control.observe(clean_text(r), tag, r["audio_id"], r["speaker_id"])
    stats = Counter()
    with gzip.open(selected / f"english_{shard:02d}.jsonl.gz", "wt") as out:
        index = -1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, use_threads=False):
            for row in batch.to_pylist():
                index += 1
                stats["total"] += 1
                text = clean_text(row)
                if not row["is_gold_transcript"] or not re.fullmatch(r"[a-z .?!;']+", text):
                    stats["transcript"] += 1
                    continue
                with sf.SoundFile(io.BytesIO(row["audio"]["bytes"])) as fp:
                    if fp.samplerate != 16000 or fp.channels != 1:
                        raise ValueError("Unexpected source sample format")
                    seconds = len(fp) / 16000
                    if not 22 <= seconds <= 34.9:
                        continue
                    stats["long"] += 1
                    if not 1.2 <= len(text.split()) / seconds <= 4.4:
                        stats["rate"] += 1
                        continue
                    if not row["speaker_id"] or row["speaker_id"] in speakers:
                        stats["speaker"] += 1
                        continue
                    if held.is_leaked(text, audio_id=row["audio_id"])[0]:
                        if not recurring or control.decision(text, tag, row["audio_id"]) != "recurring_phrase":
                            stats["held"] += 1
                            continue
                        stats["recurring"] += 1
                    wave = fp.read(dtype="float32")
                ok, reason, _ = check_audio_hygiene(wave, min_dur=22., max_dur=34.9)
                if not ok:
                    stats[reason] += 1
                    continue
                name = f"vp_{shard:02d}_{index:05d}.flac"
                sf.write(selected/name, wave, 16000, subtype="PCM_16")
                print(json.dumps([index, row["audio_id"], text, seconds]), file=out)
                stats["kept"] += 1
                stats["samples"] += len(wave)
    print("English parliament", shard, dict(stats), flush=True)


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    files = sources()
    held, speakers = reserved(args, files)
    print("Reserved parliament speakers", len(speakers), flush=True)
    selected = args.out / "proposed"
    selected.mkdir(exist_ok=True)
    for shard in range(args.start, args.stop):
        name = f"train-{shard:05d}-of-00030.parquet"
        if (args.out/name).is_file():
            select(materialize(args.out, files[name]), held, speakers, selected, shard, args.recurring)
        else:
            with TemporaryDirectory(dir=args.out) as tmp:
                select(materialize(Path(tmp), files[name]), held, speakers, selected, shard, args.recurring)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("out", "speech", "data", "narration", "golden", "fleurs", "singapore"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--recurring", action="store_true", help="Check recurring short phrases in three or more independent training speakers")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    run(parser.parse_args())
