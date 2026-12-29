#!/usr/bin/env python3
"""Select uncut long recordings from YODAS 3.1 (zh) and Singapore NSC (ASR-PART4).

Usage: python scripts/prepare_continuous_speech.py --raw /dev/shm/songyan/zhSpoken \
    --turns extendedSG --speech readSpeech --narration spokenR4 --data sourceDev \
    --singapore holdoutSG --golden public_eval --fleurs /dev/shm/songyan/fleurs --out uncutSource
Apply the additional protected text check before loading the audio for training.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from pack_dialogue_training import protected
from mine_dialogue_turns import parse_dialogue
from prepare_yodas_yue import segments
from songyan_omni.data_utils import to_simplified, tokenize_for_mer
from songyan_omni.eval_isolator import normalize_for_isolation, count_cantonese_leak_chars
from songyan_omni.golden import load_clips

VIDEO = re.compile("[0-9a-f]{32}")
NON_READING = re.compile(r"[0-9０-９…]|第[一二三四五六七八九十]集|字幕组|订阅频道|点赞关注|更多精彩|(?:http|www)", re.I)


def locked(args):
    import pyarrow.parquet as pq

    held = protected(args.speech, args.data)
    excluded = set()
    for source in (args.speech, args.narration):
        with (source/"dev.jsonl").open() as rows:
            for r in map(json.loads, rows):
                if r["group"].startswith("narrated_"):
                    held.add_sample(r["text"])
                excluded.update(VIDEO.findall(str(r.get("id", ""))))
    for c in load_clips(args.golden):
        held.add_sample(c.text)
    for file in args.fleurs.glob("*/test.tsv"):
        for line in file.read_text().splitlines():
            held.add_sample(line.split("\t")[2])
    for file in args.singapore.glob("test-*.parquet"):
        for r in pq.read_table(file, columns=["answer"]).to_pylist():
            held.add_sample(" ".join(parse_dialogue(r["answer"])[0]))
    return held, excluded


def long_captions(lines):
    for a, b, text in segments(lines, target_ms=26000, maximum_ms=34500):
        duration = (b-a) / 1000
        if not 22 <= duration <= 34.5 or NON_READING.search(text) or count_cantonese_leak_chars(text):
            continue
        clean = to_simplified(text)
        units = tokenize_for_mer(clean)
        if not 1.8 <= len(units)/duration <= 7.8 or len(set(units)) < 18:
            continue
        english = sum(w.isascii() for w in units)
        if english > .35 * len(units):
            continue
        yield a, b, clean, "csw" if english else "cmn"


def original_captions(video):
    """YODAS 2 uses centiseconds, with a per-video ordinal before the start and end."""
    timed = []
    for key, text in video["text"].items():
        name, ordinal, start, end = key.rsplit("-", 3)
        if name != video["audio_id"]:
            raise ValueError("Caption belongs to another source video")
        timed.append((int(ordinal), int(start)*10, int(end)*10, text))
    previous = None
    for i, a, b, text in sorted(timed):
        if previous is not None and previous+1 != i:
            # A missing subtitle must break the run, even when its duration is short.
            yield dict(start=a, duration=0, text="")
        yield dict(start=a, duration=b-a, text=text)
        previous = i


def original_passages(args, held, stats):
    from prepare_switch_panel import source_ids
    reserved = set()
    for source in (args.speech, args.narration):
        with (source/"dev.jsonl").open() as rows:
            reserved.update(source_ids(map(json.loads, rows)))
    # Meetings and parliamentary recordings are additional held-out sources.
    from validate_meeting_duration import turns
    for folder in args.meetings:
        for file in folder.glob("*.textgrid"):
            for _, _, _, text in turns(file):
                held.add_sample(text)
    for p in sorted(args.raw.glob("*.json")):
        if not re.fullmatch(r"[0-9]{8}", p.stem):
            continue
        for row in json.loads(p.read_bytes()):
            name = row["audio_id"]
            if name in reserved:
                stats["held_video"] += 1
                continue
            for a, b, text, group in long_captions(list(original_captions(row))):
                stats["candidate"] += 1
                if held.is_leaked(text, audio_id=name)[0]:
                    stats["held_text"] += 1
                    continue
                yield ["y2", int(p.stem), name, a, b, text, group]


def candidates(args, held, excluded, stats):
    if args.yodas2:
        yield from original_passages(args, held, stats)
        return
    import pyarrow.parquet as pq

    for p in sorted((args.raw/"metadata").glob("*.parquet")):
        fields = ["id", "transcript", "transcript_lang"]
        for r in pq.read_table(p, columns=fields).to_pylist():
            if not r["transcript"] or r["transcript_lang"] != "zh":
                continue
            if r["id"] in excluded:
                stats["held_video"] += 1
                continue
            for a, b, text, group in long_captions(json.loads(r["transcript"])):
                stats["captioned"] += 1
                if held.is_leaked(text, audio_id=r["id"])[0]:
                    stats["held_text"] += 1
                    continue
                yield ["zh", int(p.stem), r["id"], a, b, text, group]
    with gzip.open(args.turns/"selected.json.gz") as f:
        allowed = {tuple(pair) for pair in json.load(f)}
    with gzip.open(args.turns/"whole.jsonl.gz") as f:
        for shard, index, text in map(json.loads, f):
            if (shard, index) not in allowed:
                continue
            if held.is_leaked(text)[0]:
                stats["sg_overlap"] += 1
                continue
            yield ["sg", shard, index, 0, 0, text, "csw"]


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    held, excluded = locked(args)
    seen = set()
    stats = Counter()
    with gzip.open(args.out/"proposals.jsonl.gz", "wt") as f:
        for item in candidates(args, held, excluded, stats):
            key = normalize_for_isolation(item[5])
            if key not in seen:
                seen.add(key)
                stats[item[0]+"_"+item[-1]] += 1
                print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=f)
    print("Uncut training proposals", dict(stats), (args.out/"proposals.jsonl.gz").stat().st_size)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("raw", "turns", "speech", "narration", "data", "singapore", "golden", "fleurs", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--yodas2", action="store_true")
    p.add_argument("--meetings", type=Path, nargs="+", default=[])
    run(p.parse_args())
