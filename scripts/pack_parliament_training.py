#!/usr/bin/env python3
"""Select and pack intact English speeches from a fixed VoxPopuli training release.

Usage: python scripts/pack_parliament_training.py select --input vpTraining --out longSpeeches \
    --source sourceDev --parliament vp --fleurs fleurs --singapore holdoutSG --shards 0 1 2
Filter proposed training labels against the separate protected typing and speech sets.
Use pack with --approved FILE to materialize only the selected training recordings.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
import re
import tarfile

import pyarrow.parquet as pq
import soundfile as sf

from mine_dialogue_turns import parse_dialogue
from prepare_parliament_speech import SOURCE, REVISION, clean_text
from songyan_omni.data_utils import check_audio_hygiene
from songyan_omni.english_isolation import EnglishSpeechControl
from songyan_omni.eval_isolator import EvalIsolator, normalize_for_isolation
from songyan_omni.unified_batches import read_record

TRAIN = SOURCE + ":en/train"


def source_file(directory, index):
    if not 0 <= index < 30:
        raise ValueError("Expected an English training shard")
    return directory/f"train-{index:05d}-of-00030.parquet"


def protected(args):
    held, speakers = EvalIsolator(), set()
    for split in ("validation", "test"):
        path = args.parliament/f"{split}-00000-of-00001.parquet"
        for r in pq.read_table(path, columns=["normalized_text", "audio_id", "speaker_id"]).to_pylist():
            held.add_sample(r["normalized_text"], r["audio_id"])
            speakers.add(r["speaker_id"])
    for name, column in (("clean","text"), ("other","text"), ("ascend","transcription")):
        for text in pq.read_table(args.source/f"{name}.parquet", columns=[column]).column(column).to_pylist():
            held.add_sample(text)
    for language in ("cmn_hans_cn","en_us"):
        for line in (args.fleurs/language/"test.tsv").read_text().splitlines():
            held.add_sample(line.split("\t")[2])
    for i in range(17):
        path = args.singapore / f"test-{i:05d}-of-00017.parquet"
        for answer in pq.read_table(path, columns=["answer"]).column("answer").to_pylist():
            held.add_sample(" ".join(parse_dialogue(answer)[0]))
    return EnglishSpeechControl(held), speakers


def labels(args, speakers):
    fields = ["speaker_id", "is_gold_transcript", "audio_id", "normalized_text"]
    for index in args.shards:
        table = pq.read_table(source_file(args.input, index), columns=fields)
        for r in table.to_pylist():
            spk, uid, text = r["speaker_id"], r["audio_id"], clean_text(r)
            if (spk and spk not in speakers and uid and r["is_gold_transcript"] and
                    re.fullmatch(r"[a-z .?!']+", text)):
                yield index, uid, text, spk


def select(args):
    control, speakers = protected(args)
    options = list(labels(args, speakers))
    print("Outside held speakers", len(options), len({x[3] for x in options}), flush=True)
    for _, uid, text, spk in options:
        control.observe(text, TRAIN, uid, spk)
    seen, count = set(), Counter()
    path = args.out/"proposed.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for index, uid, text, spk in options:
            normalized = normalize_for_isolation(text)
            if normalized in seen:
                continue
            seen.add(normalized)
            reason = control.decision(text, TRAIN, uid)
            count[reason]+=1
            if reason in ("strict", "recurring_phrase"):
                print(json.dumps((index, uid, text, spk)), file=f)
    print("Speech options", dict(count), path.stat().st_size, flush=True)


def package(root, folder, index, selected):
    stats = Counter()
    rows = []
    name = f"speech_{index:02d}.tar"
    with tarfile.open(folder/"real_shards"/name, "w", format=tarfile.GNU_FORMAT) as tar:
        for batch in pq.ParquetFile(source_file(root, index)).iter_batches(batch_size=32, use_threads=False):
            for r in batch.to_pylist():
                uid = r["audio_id"]
                if uid not in selected:
                    continue
                selected.remove(uid)
                text = clean_text(r)
                if not r["is_gold_transcript"]:
                    raise ValueError("Only human transcripts can be used here")
                data = r["audio"]["bytes"]
                with sf.SoundFile(io.BytesIO(data)) as audio:
                    if audio.samplerate != 16000 or audio.channels != 1:
                        raise ValueError("Unexpected public speech sample format")
                    seconds = len(audio)/16000
                    if not 7 <= seconds < 34.9:
                        stats["duration"] += 1
                        continue
                    if not 1.1 <= len(text.split())/seconds <= 4.6:
                        stats["rate"] += 1
                        continue
                    wave = audio.read(dtype="float32")
                ok, reason, _ = check_audio_hygiene(wave, min_dur=7., max_dur=34.9)
                if not ok:
                    stats[reason] += 1
                    continue
                member = tarfile.TarInfo(f"talk_{len(rows):05d}.flac")
                quality = io.BytesIO()
                sf.write(quality, wave, 16000, format="FLAC", subtype="PCM_16")
                quality.seek(0)
                member.size = quality.getbuffer().nbytes
                row = dict(id=uid, tar=name, member=member.name, size=member.size, offset=tar.offset+512,
                           source=TRAIN, lang="en", speaker=r["speaker_id"], group="parliament",
                           text=text, duration=seconds)
                tar.addfile(member,quality)
                rows.append(row)
                stats["22+" if seconds>=22 else "15-22" if seconds>=15 else "7-15"] += 1
    if selected:
        raise ValueError("Some approved speech IDs are missing from the chosen release")
    print("Speech pack", index, dict(stats), flush=True)
    return rows


def pack(args):
    with gzip.open(args.approved,"rt") as f:
        data = json.load(f)
    if (data["source"],data["split"],data["revision"]) != (SOURCE,"en/train",REVISION):
        raise ValueError("Use the approved VoxPopuli English training partition")
    (args.out/"real_shards").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(package,args.input,args.out,int(index),set(ids)) for index,ids in data["ids"].items()]
        rows = [r for job in jobs for r in job.result()]
    for r in rows[::59]:
        read_record(args.out,r)
    with (args.out/"train.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r),file=f)
    print("Packed",len(rows),"speakers",len({r["speaker"] for r in rows}),"lengths",
          dict(Counter(int(r["duration"]//5)*5 for r in rows)),
          "hours",round(sum(r["duration"] for r in rows)/3600,3),flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="mode",required=True)
    build = cmd.add_parser("select")
    save = cmd.add_parser("pack")
    for sub in (build,save):
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
    for key in ("source","parliament","fleurs","singapore"):
        build.add_argument("--"+key,type=Path,required=True)
    build.add_argument("--shards",type=int,nargs="+",required=True)
    save.add_argument("--approved",type=Path,required=True)
    opt = p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    (select if opt.mode=="select" else pack)(opt)
