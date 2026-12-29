#!/usr/bin/env python3
"""Check full recordings against FireRedASR2-AED. Keep only original training captions.

Usage: python scripts/pack_continuous_speech.py --labels uncutSource \
    --raw /dev/shm/songyan/zhSpoken --turns speechSG --teacher experts/FireRed2 \
    --out /dev/shm/songyan/uncutTraining --batch 12
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import tarfile
from time import monotonic

import numpy as np
import torch

from fetch_conversation_training import CREDIT
from mine_dialogue_turns import decode, parse_dialogue
from pack_dialogue_training import lines, write_member
from songyan_omni.cross_tokenizer import FireRedAcoustics
from songyan_omni.data_utils import (check_audio_hygiene, compute_normalized_mer, decode_audio_bytes_16k,
                                     encode_opus_16k, tokenize_for_mer)
from songyan_omni.unified_batches import read_record

ORIGIN = {
    "zh": dict(source="espnet/yodas3.1", subset="data/zh", license="CC-BY-4.0",
               revision="0f84863482334602de47c4bfe2ff8f0b1dd25a46",
               dataset="https://huggingface.co/datasets/espnet/yodas3.1"),
    "sg": CREDIT,
}


YODAS2 = dict(source="espnet/yodas2", subset="data/zh000", license="CC-BY-4.0",
              revision="1b8ee741784192802c676d3a168eb5f6bbda5059",
              dataset="https://huggingface.co/datasets/espnet/yodas2")


def selections_for(labels):
    with gzip.open(labels/"allowed.json.gz") as f:
        approved = set(json.load(f))
    index = defaultdict(lambda: defaultdict(list))
    with gzip.open(labels/"proposals.jsonl.gz") as f:
        for i, (source, shard, key, a, b, text, group) in enumerate(map(json.loads, f)):
            if i not in approved:
                continue
            approved.remove(i)
            index[source, shard][key].append((a, b, text, group))
    if approved:
        raise ValueError("Approved rows do not refer to the same source")
    return index


def audio(args, counts):
    import pyarrow.parquet as pq

    for (source, shard), selections in sorted(selections_for(args.labels).items()):
        if args.yodas2:
            if source != "y2":
                raise ValueError("A different release supplied these captions")
            if shard not in args.yodas2:
                continue
        elif args.screen and source != "zh":
            continue
        if source == "sg":
            if json.loads((args.turns/"source.json").read_text()) != CREDIT:
                raise ValueError("Expected the Singapore NSC training partition")
            file = args.turns/f"train-{shard:05d}-of-00162.parquet"
            table = pq.read_table(file, columns=["context", "answer"])
            for pos, items in selections.items():
                row = table.slice(pos, 1).to_pylist()[0]
                text = items[0][2]
                tokens = parse_dialogue(row["answer"])[0]
                if text != "".join((" " if t.isascii() else "")+t for t in tokens).strip():
                    raise ValueError("Conversation words differ from the original training row")
                yield source, f"sg_{shard:03d}_{pos:03d}", text, "csw", decode(row)
            continue
        if source == "y2":
            import gzip
            path = args.raw/"audio"/f"{shard:08d}.tar.gz"
            # Buffered forward reads also consume skipped videos, without expanding a complete shard.
            stream = gzip.open(path, "rb")
        else:
            stream = (args.raw/"audio"/f"{shard:04d}.tar").open("rb")
        with stream, tarfile.open(fileobj=stream, mode="r|", bufsize=1 << 20) as pack:
            for f in pack:
                key = Path(f.name)
                if not f.isfile() or key.suffix == ".json" or key.stem not in selections:
                    continue
                wave = decode_audio_bytes_16k(pack.extractfile(f).read())
                if wave is None:
                    counts["video_decode_failure"] += 1
                    continue
                for a, b, text, group in selections.pop(key.stem):
                    if b*16 > len(wave)+800:
                        counts["timestamp"] += 1
                        continue
                    yield source, f"{source}_{shard:02d}_{key.stem}_{a}_{b}", text, group, wave[a*16:b*16].copy()
            if source == "y2":
                while stream.read(1 << 20):
                    pass
        counts["missing_video"] += len(selections)


def batches(args, stats):
    items = []
    for source, key, text, group, w in audio(args, stats):
        ok, reason, _ = check_audio_hygiene(w, min_dur=22., max_dur=35.)
        if not ok:
            stats[reason] += 1
            continue
        items.append((source, key, text, group, w))
        if len(items) == args.batch:
            yield items
            items = []
    if items:
        yield items


def save(folder, seq, pending, *, prefix="continuous", credit=ORIGIN):
    name = f"{prefix}_{seq:03d}.tar"
    file = folder/"real_shards"/name
    scratch = file.with_suffix(".partial")
    entries = []
    with tarfile.open(scratch, "w", format=tarfile.GNU_FORMAT) as archive:
        for rec, data in pending:
            member = rec["id"]+".opus"
            offset = write_member(archive, member, data)
            entries.append(dict(rec, tar=name, member=member, offset=offset, size=len(data)))
        write_member(archive, "source.json", json.dumps(credit).encode())
        write_member(archive, "rows.jsonl", lines(entries))
    scratch.replace(file)
    for r in (entries[0], entries[-1]):
        read_record(folder, r)
    print("Archive", name, file.stat().st_size, len(entries), flush=True)
    return entries


def acceptable(source, group, text, hyp):
    truth = tokenize_for_mer(text)
    guess = tokenize_for_mer(hyp)
    # Preserve the original spelling even when the independent decoder uses an alias.
    if not truth or not guess:
        return "empty"
    if group == "csw":
        en = {t for t in truth if t.isascii()}
        if not en.intersection(guess):
            return "missing_switch"
    mer = compute_normalized_mer(text, hyp, lang="cmn", yue_semantic_parity=False)
    if mer > (.49 if source == "sg" else .16):
        return "disagreement"
    if not .82 <= len(guess)/len(truth) <= 1.15:
        return "length"
    return "retain"


@torch.inference_mode()
def run(args):
    (args.out/"real_shards").mkdir(exist_ok=True, parents=True)
    stats = Counter()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.22)
    teacher = FireRedAcoustics(args.teacher, torch.device("cuda"))
    teacher.engine.config.beam_size = 2
    pending, records = [], []
    options = dict(prefix="captions", credit=YODAS2) if args.yodas2 else {}
    size = seq = 0
    t = monotonic()
    with ThreadPoolExecutor(4) as workers:
        for i, group in enumerate(batches(args, stats)):
            ids = [str(k) for k in range(len(group))]
            if args.screen:
                guesses = teacher.transcribe_ctc([e[-1] for e in group], None)
                answers = dict(zip(ids, guesses, strict=True))
            else:
                data = [(16000, np.clip(w*32768, -32768, 32767).astype(np.int16)) for *_, w in group]
                answers = {v["uttid"]: v["text"] for v in teacher.engine.transcribe(ids, data)}
            accepted = []
            for uid, (src, key, text, label, wave) in zip(ids, group, strict=True):
                result = acceptable(src, label, text, answers[uid])
                stats[result] += 1
                if result == "retain":
                    stats[src+"_"+label] += 1
                    row = dict(id=key, text=text, lang="cmn", group=label, is_csw=label == "csw",
                               is_regional=False, is_synth=False, duration=len(wave)/16000,
                               source={"zh": "espnet/yodas3.1:zh", "y2": "espnet/yodas2:zh000",
                                       "sg": "MERaLiON/Multitask-National-Speech-Corpus-v1:ASR-PART4"}[src],
                               review="FireRedASR2-AED-CTC" if args.screen else "FireRedASR2-AED",
                               label_source="published transcript")
                    accepted.append((row, wave))

            for (row, _), payload in zip(accepted, workers.map(encode_opus_16k, [w for _, w in accepted]), strict=True):
                pending.append((row, payload))
                size += len(payload)+1800
                if size >= 19*1024**2:
                    records.extend(save(args.out, seq, pending, **options))
                    pending, size, seq = [], 0, seq+1
            if i % 10 == 0:
                print("Long review", i, dict(stats), round(monotonic()-t, 2), flush=True)
    if pending:
        records.extend(save(args.out, seq, pending, **options))
    if not records:
        raise ValueError("No full training recordings passed the speech check")
    (args.out/"train.jsonl").write_bytes(lines(records))
    print("Uncut complete", dict(stats), "hours", round(sum(r["duration"] for r in records)/3600, 3), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("raw", "labels", "turns", "teacher", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--yodas2", type=int, nargs="+", help="Use the selected original zh000 recording shards")
    p.add_argument("--screen", action="store_true", help="Use FireRed's CTC readout on long Chinese captions")
    run(p.parse_args())
