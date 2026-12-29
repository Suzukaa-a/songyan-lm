#!/usr/bin/env python3
"""Check speech without supplied words and pack retained original labels into training shards.

Usage: python scripts/pack_dialogue_training.py --input speechSG --turns sgDialogue \
    --speech readSpeech --dev sourceDev --teacher experts/FireRed2 --out realDialogue
The input training_indices.json.gz is a list of row numbers from the isolated training
subset after excluding references held by the typing and ASR evaluation suites.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
import tarfile
from time import monotonic

import numpy as np
import torch

from analyze_unified_csw import errors
from fetch_conversation_training import CREDIT, REPOSITORY
from mine_dialogue_turns import batches, decode, parse_dialogue
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.data_utils import check_audio_hygiene, encode_opus_16k, tokenize_for_mer
from songyan_omni.eval_isolator import EvalIsolator, is_blacklisted_source
from songyan_omni.unified_batches import read_record


def protected(speech, dev):
    import pyarrow.parquet as pq

    held = EvalIsolator()
    with (speech / "dev.jsonl").open() as f:
        for row in map(json.loads, f):
            held.add_sample(row["text"], row["member"])
    for file, col in [("ascend", "transcription"), ("clean", "text"), ("other", "text")]:
        table = pq.read_table(dev / (file + ".parquet"), columns=[col])
        for text in table.column(col).to_pylist():
            held.add_sample(text)
    return held


def complete_phrase(transcript, text):
    tokens, turns, edges = parse_dialogue(transcript)
    words = tokenize_for_mer(text)
    found = False
    for start, end in turns:
        for a in range(start, end-len(words)+1):
            b = a + len(words)
            if tokens[a:b] == words:
                # An ambiguous repeated fragment must have natural endpoints in every occurrence.
                if a not in edges or b not in edges:
                    return False
                found = True
    return found


def clips(args, stats):
    import pyarrow.parquet as pq

    if is_blacklisted_source(REPOSITORY) or json.loads((args.input / "source.json").read_text()) != CREDIT:
        raise ValueError("Unexpected conversation training source")
    keep = set(json.loads(gzip.decompress((args.turns / "training_indices.json.gz").read_bytes())))
    index = defaultdict(lambda: defaultdict(list))
    exclude = protected(args.speech, args.dev)
    with gzip.open(args.turns / "proposed.jsonl.gz") as f:
        for i, segment in enumerate(map(json.loads, f)):
            if i not in keep:
                continue
            keep.remove(i)
            if exclude.is_leaked(segment["text"])[0]:
                stats["dev"] += 1
                continue
            index[segment["shard"]][segment["row"]].append(segment)
    if keep:
        raise ValueError("Training indices exceed the available dialogue segments")
    for shard, selected in sorted(index.items()):
        path = args.input / f"train-{shard:05d}-of-00162.parquet"
        table = pq.read_table(path, columns=["context", "answer"])
        for i, segments in sorted(selected.items()):
            row = table.slice(i, 1).to_pylist()[0]
            wav = decode(row)
            for s in segments:
                if not complete_phrase(row["answer"], s["text"]):
                    stats["partial_phrase"] += 1
                    continue
                audio = wav[s["start"]:s["end"]]
                ok, reason, _ = check_audio_hygiene(audio, max_dur=11)
                if not ok:
                    stats["audio_" + reason] += 1
                    continue
                yield audio, s


def review(row, hypothesis):
    """Reject gaps and wrong languages without requiring an exact copy of teacher spelling."""
    truth = tokenize_for_mer(row["text"])
    decoded = tokenize_for_mer(hypothesis)
    e = errors(truth, decoded)
    mixed = row["group"] == "csw"
    if e["en"] <= e["en_miss"] or (mixed and e["zh"] <= e["zh_miss"]):
        return "unconfirmed_language"
    if e["edits"] > max(1, .32 * len(truth)):
        return "disagreement"
    if e["insertions"] > max(1, .1 * len(truth)) or e["en_deleted"] + e["zh_deleted"] > max(1, .15 * len(truth)):
        return "truncated"
    if e["edits"] and (row["accuracy"] < .64 or row["nll"] > 1.1):
        return "weak_alignment"
    return "retain"


def write_member(pack, name, payload):
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    offset = pack.offset + 512
    pack.addfile(info, io.BytesIO(payload))
    return offset


def shard(out, seq, clips):
    name = f"sg_turns_{seq:03d}.tar"
    path = out / "real_shards" / name
    tmp = path.with_suffix(".partial")
    entries = []
    with tarfile.open(tmp, "w", format=tarfile.GNU_FORMAT) as pack:
        for row, audio in clips:
            key = f"sg_{row['shard']:03d}_{row['row']:03d}_{row['start']}_{row['end']}"
            member = key + ".opus"
            offset = write_member(pack, member, audio)
            mixed = row["group"] == "csw"
            entry = dict(id=key, tar=name, member=member, source=REPOSITORY, group=row["group"],
                         lang="cmn" if mixed else "en", is_csw=mixed, is_regional=False, is_synth=False,
                         size=len(audio), offset=offset, duration=(row["end"]-row["start"])/16000,
                         text=row["text"])
            entries.append(entry)
        write_member(pack, "source.json", json.dumps(CREDIT).encode())
        write_member(pack, "rows.jsonl", lines(entries))
    tmp.replace(path)
    for row in (entries[0], entries[-1]):
        read_record(out, row)
    print("Archive", name, path.stat().st_size, len(entries), flush=True)
    return entries


def lines(records):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()


@torch.inference_mode()
def run(args):
    stats = Counter()
    start = monotonic()
    folder = args.out / "real_shards"
    folder.mkdir(exist_ok=True, parents=True)
    model = AedGuide(args.teacher, torch.device("cuda")).engine
    model.config.beam_size = 2
    records, pending, size, seq = [], [], 0, 0
    with ThreadPoolExecutor(8) as workers:
        for i, group in enumerate(batches(clips(args, stats), args.batch)):
            data = [(16000, np.clip(w*32768, -32768, 32767).astype(np.int16)) for w, _ in group]
            ids = [str(j) for j in range(len(group))]
            guesses = {p["uttid"]: p["text"] for p in model.transcribe(ids, data)}
            selected = []
            for uid, (wave, row) in zip(ids, group, strict=True):
                status = review(row, guesses[uid])
                stats[status] += 1
                if status == "retain":
                    selected.append((wave, row))
                    stats[row["group"]] += 1
                    stats[row["group"]+"_short"] += row["units"] <= 10
            for (_, row), audio in zip(selected, workers.map(encode_opus_16k, (p[0] for p in selected)), strict=True):
                pending.append((row, audio))
                size += len(audio) + 1600
                if size > 19 * 1024**2:
                    records.extend(shard(args.out, seq, pending))
                    pending, size, seq = [], 0, seq+1
            if i % 10 == 0:
                print("Review", dict(stats), round(monotonic()-start, 1), flush=True)
    if pending:
        records.extend(shard(args.out, seq, pending))
    if not records:
        raise ValueError("No dialogue clips passed transcript review")
    (args.out / "train.jsonl").write_bytes(lines(records))
    hours = {k: round(sum(r["duration"] for r in records if r["group"] == k)/3600, 3) for k in ("csw", "en")}
    print("Dialogue result", dict(stats), hours, round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for opt in ("input", "turns", "speech", "dev", "teacher", "out"):
        parser.add_argument("--"+opt, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=48)
    run(parser.parse_args())
