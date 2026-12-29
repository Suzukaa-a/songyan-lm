#!/usr/bin/env python3
"""Build intact and sequential long training examples from approved speech archives.

Usage: python scripts/prepare_sustained_speech.py --speech readSpeech --narration spokenR4 \
    --dev sourceDev --golden public_eval --out sustained
Never split a spoken word to hit the target duration. Keep published article credits in the source archives.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import random
import re

from pack_dialogue_training import protected
from songyan_omni.data_utils import to_simplified
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.golden import load_clips
from songyan_omni.unified_batches import bucket


def source_order(row):
    uid = str(row["id"])
    if row["group"] == "book_en":
        uid = Path(row["member"]).stem
        m = re.fullmatch(r"(\d+-\d+)-(\d+)", uid)
    elif row["source"] == "yodas31_wild_zh":
        m = re.fullmatch(r"(y31_zh:[a-zA-Z0-9_-]+):(\d+)", uid)
    else:
        m = re.fullmatch(r"(.+)_W(\d+)", uid)
    if m:
        return m[1], int(m[2])


def passages(rows, synthetic):
    pack = []
    duration = 0.
    last = None
    for i, r in sorted(rows, key=lambda item: item[0]):
        # Different source offsets in Emilia or YODAS need not be adjacent.
        # A gap or a duplicate always ends a run of consecutive clips.
        consecutive = synthetic or last is None or i == last + 1
        if not consecutive or duration + .42 + r["duration"] > 34.9:
            if duration >= 22:
                yield pack
            pack, duration = [], 0.
        duration += (.42 if pack else 0.) + r["duration"]
        pack.append(r)
        last = i
        if duration >= 29.5 or r["duration"] >= 22.:
            yield pack
            pack, duration = [], 0.
    if duration >= 22:
        yield pack


def same_reader(speech, common_voice, hold):
    """Only speaker membership is used from the public training table."""
    def table(split):
        path = common_voice/"transcript"/"en"/(split+".tsv")
        with path.open(newline="") as f:
            yield from csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)

    available = {}
    with (speech/"train.jsonl").open() as f:
        for row in map(json.loads, f):
            if row.get("source") != "fsicoli/common_voice_22_0:en" or row["group"] != "en":
                continue
            if row.get("val_bucket") or row.get("is_synth") or uses_qwen_asr_transcript(row):
                raise ValueError("Use only original human English training prompts")
            if not hold.is_leaked(row["text"])[0]:
                available[Path(row["member"]).name] = row
    reserved = {r["client_id"] for split in ("dev", "test") for r in table(split)}
    readers = defaultdict(list)
    for row in table("train"):
        prompt = available.get(row["path"])
        reader = row["client_id"]
        if prompt and reader and reader not in reserved:
            readers[reader].append(prompt)
    # These are separate prompts from the same reader, never consecutive dialogue.
    # Preserve order inside each utterance and include natural inter-sentence gaps.
    rng = random.Random(17391)
    print("Available readings", len(available), "speakers", len(readers), flush=True)
    for items in readers.values():
        rng.shuffle(items)
        for case in passages(enumerate(items), False):
            yield case


def spoken_series(root, held, articles, voices, directory):
    """Filter separate prompts before grouping so one exclusion need not discard a speaker's other work."""
    groups = defaultdict(list)
    rng = random.Random(4508)
    stats = Counter()
    with (root/"train.jsonl").open() as src:
        for r in map(json.loads, src):
            if not r["group"].startswith("narrated_"):
                continue
            if ((r["edition"],r["id"]) in articles or r["voice"] in voices
                    or not r.get("is_synth") or not r["source"].endswith(":kokoro")):
                raise ValueError("Expected training-only article and voice IDs")
            if held.is_leaked(r["text"])[0]:
                stats["excluded_prompt"] += 1
                continue
            groups[r["lang"],r["voice"],r["duration"]>=22].append((rng.random(),r))
    directory.mkdir(exist_ok=True)
    with gzip.open(directory/"training_passages.jsonl.gz", "wt", compresslevel=3) as f:
        for (lang, _, intact), series in sorted(groups.items()):
            for items in passages(series,True):
                text = (" " if lang=="en" else "").join(r["text"] for r in items)
                if held.is_leaked(text)[0]:
                    stats["excluded_combination"] += 1
                    continue
                refs = [(r["tar"], r["member"]) for r in items]
                stats[lang+("_whole" if intact else "_joined")] += 1
                print(json.dumps(["narrated_"+lang,refs,text],separators=(",",":"),ensure_ascii=False),file=f)
    print("New readings",dict(stats),flush=True)


def prepare(args):
    hold = protected(args.speech, args.dev)
    for c in load_clips(args.golden):
        hold.add_sample(c.text)
    articles, voices = set(), set()
    with (args.narration/"dev.jsonl").open() as src:
        for r in map(json.loads, src):
            if r["group"].startswith("narrated_"):
                articles.add((r["edition"], r["id"]))
                voices.add(r["voice"])
                hold.add_sample(r["text"], r["member"])
    if args.narration_only:
        return spoken_series(args.narration, hold, articles, voices, args.out)
    if args.common_voice:
        args.out.mkdir(exist_ok=True)
        path = args.out/"training_passages.jsonl.gz"
        stats = Counter()
        with gzip.open(path, "wt", compresslevel=3) as f:
            for group in same_reader(args.speech, args.common_voice, hold):
                text = " ".join(r["text"] for r in group)
                if hold.is_leaked(text)[0]:
                    stats["overlap"] += 1
                    continue
                refs = [[r["tar"],r["member"]] for r in group]
                print(json.dumps(["real_en",refs,text],ensure_ascii=False,separators=(",",":")),file=f)
                stats["passages"] += 1
                stats["segments"] += len(group)
                stats["seconds"] += sum(r["duration"] for r in group)
        print("Same reader", dict(stats), "bytes", path.stat().st_size)
        return
    groups = defaultdict(list)
    with (args.speech/"train.jsonl").open() as src:
        for r in map(json.loads, src):
            if r["group"] not in ("cmn", "en", "book_en") or bucket(r) not in ("cmn", "en"):
                continue
            order = source_order(r)
            if not order or r.get("is_synth") or r["duration"] > 34.9:
                continue
            source, offset = order
            if r.get("val_bucket") or is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r):
                raise ValueError("Unexpected long-form training source")
            groups[r["lang"], r["source"], source, False].append((offset, r))
    rng = random.Random(73619)
    with (args.narration/"train.jsonl").open() as src:
        for r in map(json.loads, src):
            if not r["group"].startswith("narrated_"):
                continue
            if ((r["edition"], r["id"]) in articles or r["voice"] in voices
                    or not r["source"].endswith(":kokoro") or not r["is_synth"]):
                raise ValueError("Expected only separate training articles and voices")
            groups[r["lang"], r["source"], r["voice"], True].append((rng.random(), r))
    args.out.mkdir(exist_ok=True)
    counts, seconds, rejects = Counter(), Counter(), Counter()
    with gzip.open(args.out/"groups.jsonl.gz", "wt", compresslevel=3) as out:
        for (lang, src, origin, synthetic), rows in sorted(groups.items()):
            for case in passages(rows, synthetic):
                sep = " " if lang == "en" else ""
                ref = sep.join(r["text"] for r in case)
                label = ("narrated_" if synthetic else "real_")+lang
                if any(hold.is_leaked(t)[0] for t in {ref, to_simplified(ref)}):
                    rejects[label] += 1
                    continue
                refs = [[r["tar"], r["member"]] for r in case]
                print(json.dumps([label, refs], separators=(",", ":")), file=out)
                counts[label] += 1
                seconds[label] += sum(r["duration"] for r in case)
                if len(case) == 1:
                    counts["uncut_"+lang] += 1
    print("Long groups", dict(counts), "hours", {k: round(v/3600, 2) for k,v in seconds.items()},
          "exclusions", dict(rejects), "bytes", (args.out/"groups.jsonl.gz").stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in "speech narration dev golden out".split():
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--narration-only", action="store_true", help="Collect approved training articles before the final isolation check")
    p.add_argument("--common-voice", type=Path, help="Build additional same-speaker English series")
    prepare(p.parse_args())
