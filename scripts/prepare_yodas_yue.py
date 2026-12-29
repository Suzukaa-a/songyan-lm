#!/usr/bin/env python3
"""Validate YODAS 3.1 Cantonese captions against independent AED transcripts.

Usage: PYTHONPATH=src python scripts/prepare_yodas_yue.py --input data/yue --out yue --golden DIR --ime eval --shards 1
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import html
import io
import json
from pathlib import Path
import re
import tarfile

from songyan_omni.data_utils import (
    check_audio_hygiene, compute_normalized_mer, decode_audio_bytes_16k, encode_opus_16k,
    is_wild_csw, normalize_asr_transcript, to_simplified,
)
from songyan_omni.eval_isolator import count_cantonese_leak_chars as yue_count, normalize_for_isolation


def caption_text(raw):
    text = html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()
    if re.search(r"\[|【|https?://|www\.|♪|♫|(.)\1{5,}", text):
        return ""
    # Automatic captions separate individual hanzi as well as real English words.
    text = re.sub(r"(?<![A-Za-z0-9])\s+|\s+(?![A-Za-z0-9\s])", "", re.sub(r"\s+", " ", text))
    return normalize_asr_transcript(text, "yue")


def caption_spans(lines):
    # The display interval often includes the entire *next* caption.
    # Use consecutive timestamps, never label the same audio twice.
    for i, line in enumerate(lines):
        start = line["start"]
        end = start + line["duration"]
        if i+1 < len(lines):
            end = min(end, lines[i+1]["start"])
        text = caption_text(line["text"])
        if "words" in line and line["words"] and start + line["words"][-1]["t"] > end + 120:
            text = ""
        yield start, end, text


def segments(lines, *, target_ms=8000, maximum_ms=15500):
    group, limit = [], 0
    for start, end, text in caption_spans(lines):
        if group and (start-limit > 650 or end-group[0][0] > maximum_ms or not text or start < limit):
            yield group[0][0], limit, caption_text(" ".join(t for _, t in group))
            group = []
        if not text or end <= start:
            continue
        group.append((start, text))
        limit = end
        if limit-group[0][0] >= target_ms:
            yield group[0][0], limit, caption_text(" ".join(t for _, t in group))
            group = []
    if group:
        yield group[0][0], limit, caption_text(" ".join(t for _, t in group))


def videos(rows):
    candidates = {}
    for row in rows:
        if not row["transcript"]:
            continue
        lines = json.loads(row["transcript"])
        if sum(bool(yue_count(c["text"])) for c in lines) < max(5, .16*len(lines)):
            continue
        parts = []
        for a, b, text in segments(lines):
            length = len(normalize_for_isolation(text))
            if not (1500 <= b-a <= 15500 and 1.3*(b-a) <= 1000*length <= 10*(b-a)):
                continue
            if yue_count(text) and length >= 5:
                parts.append((a, b, text))
        if parts:
            candidates[row["id"]] = parts
    return candidates


def verify(opts, shard, transcribe, isolator, pool, seen):
    import pyarrow.parquet as pq

    name = f"yodas31_yue_{shard:04d}"
    table = pq.read_table(opts.input/"metadata"/f"{shard:04d}.parquet", columns=["id", "transcript"])
    texts = videos(table.to_pylist())
    print(name, len(texts), "videos", sum(len(v) for v in texts.values()), "captions", flush=True)
    dest = opts.out/"real_shards"
    dest.mkdir(exist_ok=True, parents=True)
    counts = Counter()
    preview = 0
    with tarfile.open(opts.input/"audio"/f"{shard:04d}.tar", "r:") as source, \
            tarfile.open(dest/f"{name}.tar", "x:") as target, (dest/f"{name}.jsonl").open("x") as output:
        for member in source:
            key = Path(member.name)
            if not member.isfile() or key.suffix == ".json" or key.stem not in texts:
                continue
            wave = decode_audio_bytes_16k(source.extractfile(member).read())
            if wave is None:
                counts["decode_failed"] += 1
                continue
            counts["videos"] += 1
            groups = []
            for start, end, raw in texts[key.stem]:
                uid = f"{key.stem}_{start}_{end}"
                if end*16 > len(wave)+800 or isolator.is_leaked(raw, audio_id=uid)[0]:
                    continue
                clip = wave[start*16:end*16]
                if check_audio_hygiene(clip, min_dur=1.4, max_dur=16.)[0]:
                    groups.append((uid, raw, clip))
            groups.sort(key=lambda item: len(item[2]))
            for i in range(0, len(groups), 96):
                batch = groups[i:i+96]
                hyps = transcribe([w for _, _, w in batch])
                kept = []
                for (uid, raw, clip), hyp in zip(batch, hyps, strict=True):
                    counts["checked"] += 1
                    mer = compute_normalized_mer(raw, hyp, lang="yue", yue_semantic_parity=False)
                    norm = normalize_for_isolation(to_simplified(raw))
                    if not yue_count(hyp) or mer > .20 or norm in seen:
                        continue
                    seen.add(norm)
                    if preview < 6:
                        print("aligned", round(mer, 3), raw, "|", hyp, flush=True)
                        preview += 1
                    kept.append((uid, raw, clip, mer))
                for (uid, raw, clip, mer), data in zip(kept, pool.map(encode_opus_16k, [k[2] for k in kept]), strict=True):
                    counts["kept"] += 1
                    counts["samples"] += len(clip)
                    counts["csw"] += is_wild_csw(raw)
                    fname = f"y31yue_{uid}.opus"
                    info = tarfile.TarInfo(fname)
                    info.size = len(data)
                    target.addfile(info, io.BytesIO(data))
                    row = dict(id=fname[:-5], member=fname, original_id=uid, text=raw, lang="yue",
                               source="espnet/yodas3.1:yue", license="CC-BY-4.0", is_csw=is_wild_csw(raw),
                               duration=round(len(clip)/16000., 4), teacher_mer=round(float(mer), 4))
                    print(json.dumps(row, ensure_ascii=False), file=output)
            print(name, dict(counts), round(counts["samples"]/57_600_000, 2), "h", flush=True)


def main():
    from clean_and_distill_phase1 import _build_firered_transcribe_fn
    from prepare_unified_speech import isolate

    parser = argparse.ArgumentParser()
    for key in ("input", "out", "golden", "ime"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--shards", nargs="+", type=int, required=True)
    opts = parser.parse_args()
    isolator = isolate(opts.golden, opts.ime)
    transcribe = _build_firered_transcribe_fn("FireRedTeam/FireRedASR2-AED", 32)
    seen = set()
    for path in (opts.out/"real_shards").glob("*.jsonl"):
        seen.update(normalize_for_isolation(to_simplified(json.loads(s)["text"])) for s in path.open())
    with ThreadPoolExecutor(10) as pool:
        for shard in opts.shards:
            verify(opts, shard, transcribe, isolator, pool, seen)


if __name__ == "__main__":
    main()
