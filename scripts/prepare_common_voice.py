#!/usr/bin/env python3
"""Add verified recordings from Common Voice 22.0 without changing human transcripts.

Usage: PYTHONPATH=src python scripts/prepare_common_voice.py --input DIR --existing DIR \
       --golden DIR --out DIR --lang en --shards 1 2 3
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import tarfile

from prepare_unified_speech import isolate
from songyan_omni.data_utils import (
    check_audio_hygiene, decode_audio_bytes_16k, is_wild_csw, normalize_asr_transcript,
)
from songyan_omni.eval_isolator import normalize_for_isolation


def transcripts(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)


@lru_cache(maxsize=12)
def handle(tar):
    return os.open(tar, os.O_RDONLY)


def inspect_clip(item):
    tar, member, offset, size = item
    wave = decode_audio_bytes_16k(os.pread(handle(tar), size, offset))
    if wave is None:
        return member, "decode", 0.
    ok, why, _ = check_audio_hygiene(wave, min_dur=.55, max_dur=22.)
    return member, "" if ok else why, len(wave) / 16000.


def candidate(row, lang):
    if int(row["up_votes"]) < 2 or int(row["down_votes"]):
        return ""
    text = normalize_asr_transcript(row["sentence"], lang)
    if not text or re.search(r"https?://|www\.|<[^>]*>|(.)\1{5,}", text):
        return ""
    if lang == "en":
        # Use sentence case and punctuation already present in the original prompt.
        if not (text[0].isupper() and text[-1] in ".?!" and re.search("[a-z]", text)):
            return ""
        if len(re.findall("[a-zA-Z]+", text)) < 3:
            return ""
    elif len(re.findall(r"[\u3400-\u9fff]", text)) < 3:
        return ""
    return text


def prepare_alternates(opts):
    """Index different readings of the exact same training prompt, without reweighting its text."""
    lang = opts.lang
    subset = "validated" if lang == "yue" else "train"
    tsv = opts.input/"transcript"/lang
    iso = isolate(opts.golden, opts.ime)
    excluded, reserved, held_speakers = set(), set(), set()
    for split in ("dev", "test"):
        for r in transcripts(tsv/(split+".tsv")):
            excluded.add(normalize_for_isolation(r["sentence"]))
            reserved.add(r["path"])
            held_speakers.add(r["client_id"])
    for f in (opts.existing/"val.jsonl", opts.existing/"independent.jsonl", opts.panel/"clips.jsonl"):
        for r in map(json.loads, f.open()):
            iso.add_sample(r["text"])
            excluded.add(normalize_for_isolation(r["text"]))
    anchors = defaultdict(list)
    source = f"fsicoli/common_voice_22_0:{lang}"
    with (opts.existing/"train.jsonl").open() as train:
        for line in train:
            if source not in line:
                continue
            r = json.loads(line)
            if r["source"] == source:
                reserved.add(Path(r["member"]).name)
                anchors[r["text"]].append(r["duration"])
    by_text = defaultdict(set)
    values = {}
    for r in transcripts(tsv/(subset+".tsv")):
        if r["path"] in reserved or not r["client_id"] or r["client_id"] in held_speakers:
            continue
        text = candidate(r, lang)
        if not text or text not in anchors or normalize_for_isolation(text) in excluded:
            continue
        if r["client_id"] in by_text[text] or iso.is_leaked(text, audio_id=r["path"])[0]:
            continue
        by_text[text].add(r["client_id"])
        values[r["path"]] = text
    print("Matched", len(values), "readings of", len(by_text), "out of", len(anchors), "prompts", flush=True)
    rejected = Counter()
    seen, minutes = set(), 0.
    with mp.get_context("fork").Pool(opts.workers) as pool, opts.out.open("x") as out:
        kept = 0
        for i in opts.shards:
            path = (opts.input/"audio"/lang/subset/f"{lang}_{subset}_{i}.tar").resolve()
            with tarfile.open(path, "r:") as tf:
                items = [(path, m.name, m.offset_data, m.size) for m in tf
                         if m.isfile() and Path(m.name).name in values]
            for item, (member, issue, duration) in zip(items, pool.imap(inspect_clip, items, chunksize=32),
                                                       strict=True):
                if issue:
                    rejected[issue] += 1
                    continue
                text = values[Path(member).name]
                # Older Opus shards discarded the original clip name. Skip nearly identical
                # durations rather than counting a re-encode of an anchor as a new voice.
                diff = min(abs(duration-d) for d in anchors[text])
                if diff < .12 or diff > 1.75:
                    rejected["duration_match" if diff < .12 else "duration_gap"] += 1
                    continue
                row = dict(text=text, source=source, tar=str(path), member=member,
                           offset=item[2], size=item[3], duration=duration)
                print(json.dumps(row, ensure_ascii=False), file=out)
                kept += 1
                minutes += duration/60
                seen.add(text)
            out.flush()
            print(i, "kept", kept, "prompts", len(seen), "minutes", round(minutes, 2),
                  "rejected", dict(rejected), flush=True)
    if not seen:
        raise ValueError("No alternate recordings matched the training corpus")


def prepare(opts):
    lang = opts.lang
    subset = "train" if lang == "en" else "validated"
    tsv = opts.input/"transcript"/lang
    dest = opts.out/"real_shards"
    dest.mkdir(exist_ok=True, parents=True)
    jobs = []
    selected = set()
    for i in opts.shards:
        path = opts.input/"audio"/lang/subset/f"{lang}_{subset}_{i}.tar"
        stem = dest/f"cv22_more_{lang}_{i:02d}"
        if stem.with_suffix(".jsonl").exists():
            raise FileExistsError(stem)
        with tarfile.open(path, "r:") as tf:
            table = {Path(m.name).name: (m.name, m.offset_data, m.size) for m in tf if m.isfile()}
        jobs.append((path, stem, table))
        selected.update(table)
    print("Audio files", len(selected), flush=True)
    iso = isolate(opts.golden, opts.ime)
    excluded = set()
    for p in (*dest.glob("*.jsonl"), *(opts.existing/"real_shards").glob("*.jsonl")):
        if p.name.startswith("cv22"):
            for line in p.open():
                r = json.loads(line)
                if r.get("lang") == lang:
                    excluded.add(normalize_for_isolation(r["text"]))
    for sp in ("dev", "test"):
        for r in transcripts(tsv/(sp+".tsv")):
            selected.discard(r["path"])
            excluded.add(normalize_for_isolation(r["sentence"]))
    speakers = defaultdict(set)
    values = {}
    for r in transcripts(tsv/(subset+".tsv")):
        name = r["path"]
        if name not in selected:
            continue
        text = candidate(r, lang)
        if not text:
            continue
        key = normalize_for_isolation(text)
        if not key or key in excluded:
            continue
        seen = speakers[key]
        # Cantonese has many readers for the same prompt. Bound repetition inside each split.
        if len(seen) >= (2 if lang == "yue" else 1) or r["client_id"] in seen:
            continue
        if iso.is_leaked(text, audio_id=name)[0]:
            continue
        seen.add(r["client_id"])
        values[name] = text
    print("After text filtering", len(values), flush=True)
    with mp.get_context("fork").Pool(opts.workers) as pool:
        for path, stem, table in jobs:
            items = [(path, *m) for k, m in table.items() if k in values]
            if not items:
                raise ValueError(f"Missing transcripts for {path.name}")
            kept, hours, rejected = 0, 0., Counter()
            tmp = stem.with_suffix(".partial")
            with tmp.open("w") as output:
                for member, issue, duration in pool.imap(inspect_clip, items, chunksize=32):
                    if issue:
                        rejected[issue] += 1
                        continue
                    name = Path(member).name
                    text = values[name]
                    row = dict(id=Path(name).stem, original_id=name, member=member, text=text,
                               lang=lang, source=f"fsicoli/common_voice_22_0:{lang}",
                               duration=duration, is_csw=is_wild_csw(text))
                    print(json.dumps(row, ensure_ascii=False), file=output)
                    kept += 1
                    hours += duration/3600
            if not kept:
                raise ValueError(f"No usable recordings in {path.name}")
            link = stem.with_suffix(".tar")
            if not link.exists():
                link.symlink_to(path.resolve())
            tmp.replace(stem.with_suffix(".jsonl"))
            print(stem.name, kept, round(hours, 3), rejected, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("input", "existing", "golden", "out"):
        ap.add_argument("--"+arg, type=Path, required=True)
    ap.add_argument("--ime", type=Path, default=Path("eval"))
    ap.add_argument("--lang", choices=("en", "yue"), required=True)
    ap.add_argument("--shards", nargs="+", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--alternates", action="store_true",
                    help="Use indexed --existing corpus and write matched recordings to --out FILE")
    ap.add_argument("--panel", type=Path, help="Held-out mixed speech for alternate recording isolation")
    args = ap.parse_args()
    if args.alternates:
        if not args.panel:
            ap.error("Supply --panel when indexing alternate readings")
        prepare_alternates(args)
    else:
        prepare(args)
