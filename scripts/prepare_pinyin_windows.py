#!/usr/bin/env python3
"""Select contiguous Mandarin writing for character recovery from pinyin.

Usage: python scripts/prepare_pinyin_windows.py --wiki public_text/wiki/20231101.zh \
    --speech readSpeech --data sourceDev --narration spokenR4 --golden public_eval \
    --fleurs DIR --singapore holdoutSG --meetings DIR DIR --out readingCandidates
These are candidates. Apply the independent typing and speech exclusions before training.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import re
from time import monotonic

from prepare_continuous_speech import locked
from sample_encyclopedia import BORING, PAREN
from validate_meeting_duration import turns


RUN = re.compile(r"[\u4e00-\u9fff，。！？；：“”‘’、·《》—…]{32,}")
OTHER = re.compile(r"[^\u4e00-\u9fff]")


def paragraphs(text, limit=16):
    for para in text.splitlines()[:limit]:
        if BORING.match(para):
            break
        if len(para) < 32:
            continue
        for block in RUN.finditer(PAREN.sub(" ", para)):
            pieces = OTHER.sub("", block.group())
            if len(pieces) >= 28:
                yield pieces[:144]


def collect(path, out, cap, passages):
    import pyarrow.parquet as pq
    from opencc import OpenCC
    conv = OpenCC("t2s").convert
    target = out/(path.stem+".jsonl.gz")
    count = size = 0
    with gzip.open(target, "wt", compresslevel=2) as f:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["id", "text"], use_threads=False):
            if size >= cap:
                break
            for article in batch.to_pylist():
                uid = str(article["id"])
                if uid in reserved:
                    continue
                candidates = sorted(paragraphs(article["text"], 16 if passages == 1 else 80),
                                    key=len, reverse=True)[:passages]
                for best in candidates:
                    if len(set(best)) < 15:
                        continue
                    line = conv(best)
                    if held.is_leaked(best)[0] or (best != line and held.is_leaked(line)[0]):
                        continue
                    print(json.dumps([uid, line], ensure_ascii=False, separators=(",", ":")), file=f)
                    count += 1
                    size += len(line)
    return target.name, target.stat().st_size, count, size


def run(args):
    import multiprocessing
    global held, reserved
    start = monotonic()
    held, _ = locked(args)
    for folder in args.meetings:
        for f in folder.glob("*.textgrid"):
            for _, _, _, phrase in turns(f):
                held.add_sample(phrase)
    reserved = set()
    for split in ("train", "dev"):
        with (args.narration/(split+".jsonl")).open() as stream:
            for row in map(json.loads, stream):
                if row.get("edition") == "zh":
                    reserved.add(str(row["id"]))
    args.out.mkdir(exist_ok=True)
    paths = sorted(args.wiki.glob("*.parquet"))
    print("Reading sources", len(paths), "excluded", len(reserved), len(held.ngram_hashes), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for item in pool.map(partial(collect, out=args.out, cap=args.chars, passages=args.passages), paths):
            print("Reading texts", *item, "seconds", round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("wiki", "speech", "data", "narration", "golden", "fleurs", "singapore", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--meetings", type=Path, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--passages", type=int, default=1, help="Maximum passages per article")
    p.add_argument("--chars", type=int, default=6_200_000)
    run(p.parse_args())
