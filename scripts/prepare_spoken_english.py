#!/usr/bin/env python3
"""Select continuous English speech using source timestamps and protected-text exclusions.

Usage: python scripts/prepare_spoken_english.py --raw /dev/shm/songyan/englishSpeech \
    --speech readSpeech --narration spokenR4 --data sourceDev --singapore holdoutSG \
    --golden public_eval --fleurs /dev/shm/songyan/fleurs --parliament voxLong \
    --start 0 --stop 4 --out englishTrial
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from prepare_continuous_speech import locked
from prepare_yodas_yue import caption_spans
from songyan_omni.eval_isolator import normalize_for_isolation

SPEECH = re.compile(r"[a-zA-Z,.;!?’' -]+")
REJECT = re.compile(r"(?:subscribe|like button|captions by|music playing|background noise|applause|[a-z]{28,})", re.I)


def consecutive(lines, held, *, min_ms=22000, max_ms=34800, unique_words=16):
    # Drop a prefix at a caption boundary when it contains excluded text.
    # Never skip over a caption or collapse a pause in the source waveform.
    pending = []
    for a, b, text in caption_spans(lines):
        if not SPEECH.fullmatch(text) or REJECT.search(text) or b <= a:
            pending.clear()
            continue
        if pending and not 0 <= a-pending[-1][1] <= 650:
            pending.clear()
        pending.append((a, b, text))
        while pending and b-pending[0][0] > max_ms:
            pending.pop(0)
        while pending and b-pending[0][0] >= min_ms:
            phrase = " ".join(x[2] for x in pending).replace("’", "'")
            if held.is_leaked(phrase)[0]:
                pending.pop(0)
                continue
            start = pending[0][0]
            words = phrase.lower().split()
            if 1.2 <= len(words)*1000/(b-start) <= 4.6 and len(set(words)) >= unique_words:
                yield start, b, phrase
                pending.clear()
            break


def durations(lines, held, include_short):
    # Give uncut long passages first choice. Keep shorter examples from
    # the remaining time spans, with no reuse of the long utterances.
    long = list(consecutive(lines, held))
    yield from long
    if not include_short:
        return
    position = 0
    for a, b, text in consecutive(lines, held, min_ms=7000, max_ms=16000, unique_words=9):
        while position < len(long) and long[position][1] <= a:
            position += 1
        if position == len(long) or b <= long[position][0]:
            yield a, b, text


def select(args):
    import pyarrow.parquet as pq

    args.out.mkdir(exist_ok=True, parents=True)
    held, excluded = locked(args)
    for split in ("test", "validation"):
        file = args.parliament/f"{split}-00000-of-00001.parquet"
        for text in pq.read_table(file, columns=["normalized_text"]).column(0).to_pylist():
            held.add_sample(text)
    seen = set()
    with gzip.open(args.out/"proposals.jsonl.gz", "wt", compresslevel=3) as out:
        for shard in range(args.start, args.stop):
            stats = Counter()
            file = args.raw/"metadata"/f"{shard:04d}.parquet"
            for row in pq.read_table(file, columns=["id", "transcript", "transcript_lang"]).to_pylist():
                if row["transcript_lang"] != "en" or not row["transcript"] or row["id"] in excluded:
                    continue
                count = 0
                for a, b, text in durations(json.loads(row["transcript"]), held, args.include_short):
                    norm = normalize_for_isolation(text)
                    if norm in seen:
                        stats["duplicates"] += 1
                        continue
                    seen.add(norm)
                    count += 1
                    stats["long" if b-a >= 22000 else "short"] += 1
                    stats["seconds"] += (b-a)/1000
                    print(json.dumps(["en", shard, row["id"], a, b, text, "en"],
                                     separators=(",", ":")), file=out)
                stats["videos"] += int(count > 0)
                stats["clips"] += count
            print("Continuous English", shard, dict(stats), flush=True)
    print("English proposals", len(seen), (args.out/"proposals.jsonl.gz").stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("raw", "speech", "narration", "data", "singapore", "golden", "fleurs", "parliament", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--include-short", action="store_true", help="Add 7-16 second excerpts outside long windows")
    select(p.parse_args())
