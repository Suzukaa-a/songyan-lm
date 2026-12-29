#!/usr/bin/env python3
"""Recover only isolated training readings from the original AISHELL-1 and THCHS-30 audio.

Usage: python scripts/pack_mandarin_readings.py --input readOriginals --subset thchs30 \
    --eligible approvedReadings.jsonl.gz --out readTsinghua --speech variedRouteSpeech \
    --passages spokenPassage --wild wildPassage --data sourceDev --fleurs /dev/shm/songyan/fleurs \
    --dev /dev/shm/songyan/zhValidation --singapore holdoutSG --golden public_eval \
    --meeting /dev/shm/songyan/meetingOnly
"""
from argparse import ArgumentParser
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
import re
import tarfile

import soundfile as sf

from pack_reading_audio import reservation
from speech_training_audio import SOURCES
from songyan_omni.data_utils import check_audio_hygiene, is_wild_csw, to_simplified
from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.unified_batches import read_record
from validate_meeting_duration import recordings



def blocked_samples(args):
    hold, _ = reservation(args)
    for r in map(json.loads, (args.wild/"dev.jsonl").open()):
        hold.add_sample(r["text"], r["member"])
    for _, _, _, text, _ in recordings(args.meeting):
        hold.add_sample(text)
    if getattr(args, "reserved_evaluations", None):
        import pyarrow.parquet as pq

        root = args.reserved_evaluations
        for path in (root/"taiOnly"/"metadata.jsonl", root/"lectureOnly"/"test.jsonl"):
            with path.open() as rows:
                for row in map(json.loads, rows):
                    hold.add_sample(to_simplified(row["text"]))
        course = sorted((root/"courseDev").glob("dev-*.parquet"))
        if len(course) != 2:
            raise ValueError("The lecture validation set requires two shards")
        sources = [(path, "transcription") for path in course]
        sources += [(root/"parliament"/(split+"-00000-of-00001.parquet"), "normalized_text")
                    for split in ("validation", "test")]
        for path, column in sources:
            for value in pq.read_table(path, columns=[column])[column].to_pylist():
                if value:
                    hold.add_sample(to_simplified(value))
    return hold


def aishell(root, references):
    # The OpenSLR download contains three splits in nested speaker archives.
    # Stream metadata and waves, never extract archive paths to the filesystem.
    with tarfile.open(root/"data_aishell.tgz", mode="r|gz") as src:
        for part in src:
            name = Path(part.name).name
            if not part.isfile():
                continue
            if name == "aishell_transcript_v0.8.txt":
                for line in src.extractfile(part).read().decode("utf-8-sig").splitlines():
                    if line.strip():
                        uid, text = line.split(maxsplit=1)
                        references[uid] = text
            elif re.fullmatch(r"S\d+\.tar\.gz", name):
                block = io.BytesIO(src.extractfile(part).read())
                with tarfile.open(fileobj=block, mode="r|gz") as spk:
                    for item in spk:
                        path = Path(item.name)
                        if not (item.isfile() and "train" in path.parts and path.suffix == ".wav"):
                            continue
                        yield path.stem, path.parent.name, spk.extractfile(item).read()


def tsinghua(root, references):
    import pyarrow.parquet as pq

    for shard in sorted(root.glob("train-*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=48):
            for row in batch.to_pylist():
                if row["split"] != "train":
                    raise ValueError("Unexpected THCHS partition")
                uid = row["utt_id"]
                references[uid] = row["text"]
                yield uid, row["speaker_id"], row["audio"]["bytes"]


def encode(blob, duration):
    wav, rate = sf.read(io.BytesIO(blob), dtype="float32")
    if rate != 16000 or wav.ndim != 1 or abs(len(wav)/rate-duration) > .025:
        return None, "signal"
    valid, reason, _ = check_audio_hygiene(wav, min_dur=1., max_dur=30.)
    if not valid:
        return None, reason
    buf = io.BytesIO()
    sf.write(buf, wav, rate, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), len(wav)/rate


def eligible(args, hold, counts):
    labels = {}
    with gzip.open(args.eligible, "rt") as records:
        for item, duration, text in map(json.loads, records):
            subset, uid = item.split(":", 1)
            if subset != args.subset:
                continue
            if re.search(r"\d", text):
                counts["numerals"] += 1
                continue
            if hold.is_leaked(text, SOURCES[subset], item)[0]:
                counts["reserved"] += 1
                continue
            labels[uid] = (duration, text)
    return labels


def pack(args):
    counts = Counter()
    labels = eligible(args, blocked_samples(args), counts)
    source = SOURCES[args.subset]
    references, ready = {}, []
    collect = aishell if args.subset == "aishell1" else tsinghua
    folder = args.out/"real_shards"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder/(args.subset+".tar")
    print("Eligible", args.subset, len(labels), dict(counts), flush=True)
    with ThreadPoolExecutor(6) as pool, tarfile.open(archive, "w") as out:
        def record(uid, speaker, text, future):
            data, value = future.result()
            if data is None:
                counts[value] += 1
                return
            info = tarfile.TarInfo(uid+".flac")
            info.size = len(data)
            switched = is_wild_csw(text)
            row = dict(id=args.subset+":"+uid, source=source, text=text, duration=value,
                       lang="cmn", group="csw" if switched else "cmn", is_csw=switched, is_regional=False,
                       speaker=speaker, tar=archive.name, member=info.name, size=len(data), offset=out.offset+512)
            out.addfile(info, io.BytesIO(data))
            ready.append((uid, row))
            if len(ready) % 10000 == 0:
                print("Packed", len(ready), archive.name, flush=True)

        queue = deque()
        for uid, speaker, audio in collect(args.input/args.subset, references):
            if uid not in labels:
                counts["unselected"] += 1
                continue
            duration, text = labels.pop(uid)
            queue.append((uid, speaker, text, pool.submit(encode, audio, duration)))
            if len(queue) >= 48:
                record(*queue.popleft())
        for entry in queue:
            record(*entry)
    if not references or not ready:
        raise ValueError("No source transcripts or matched training audio")
    # The official transcript can be the last member of the compressed tar stream.
    total, hours = 0, 0.
    speakers = set()
    with (args.out/"train.jsonl").open("w") as train, gzip.open(args.out/"train.jsonl.gz", "wt") as backup:
        for uid, row in ready:
            if normalize_for_isolation(to_simplified(references[uid])) != normalize_for_isolation(row["text"]):
                counts["disagree"] += 1
                continue
            if total % 113 == 0:
                read_record(args.out, row)
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            print(line, file=train)
            print(line, file=backup)
            speakers.add(row["speaker"])
            total += 1
            hours += row["duration"] / 3600
    if not total:
        raise ValueError("None of the approved labels matched the original transcripts")
    print("Accepted", source, total, "speakers", len(speakers), "hours", round(hours, 3),
          "excluded", dict(counts), "outside train", len(labels),
          "archive", archive.stat().st_size, "index", (args.out/"train.jsonl.gz").stat().st_size, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=tuple(SOURCES), required=True)
    for key in ("input", "eligible", "out", "speech", "passages", "wild", "data", "fleurs", "dev", "singapore",
                "golden", "meeting"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--reserved-evaluations", type=Path)
    pack(parser.parse_args())
