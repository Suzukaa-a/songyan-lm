#!/usr/bin/env python3
"""Find contiguous English passages without discarding a whole article for one shared sentence.

Usage: python scripts/prepare_connected_english.py --wiki public_text/wiki/20231101.en \
    --source public_text/passages/source.json --speech readSpeech --data sourceDev \
    --narration spokenR4 --articles articleTraining --golden public_eval --fleurs DIR --out DIR
Keep the selected paragraphs out of training until the full text and typing exclusions have run.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing
from pathlib import Path
import re
import shutil

from sample_encyclopedia import BORING, CAP, EN, LATIN, normalize
from songyan_omni.eval_isolator import normalize_for_isolation

ENDS = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
NOISY = re.compile(r"\b[A-Za-z]\.|\b(?:www|http)|\.{2,}")


def windows(body, held, low=40, high=74):
    for raw in body.splitlines()[:20]:
        if BORING.match(raw):
            break
        if len(raw) < 3*low:
            continue
        kept = []
        n = 0
        for sentence in ENDS.split(normalize(raw, "en")):
            count = len(sentence.split())
            # A removed sentence must never make nonadjacent clauses look continuous.
            if (not 4 <= count <= high or not EN.fullmatch(sentence)
                    or sentence[-1] not in ".!?" or NOISY.search(sentence)
                    or sentence.count(",") > 6
                    or any(len(w) >= 24 or (len(w) > 2 and w.isupper()) for w in LATIN.findall(sentence))
                    or held.is_leaked(sentence)[0]):
                kept.clear()
                n = 0
                continue
            kept.append((sentence, count))
            n += count
            while n > high:
                n -= kept.pop(0)[1]
            # A match can also cross punctuation and whitespace.
            total = n
            for start, (_, length) in enumerate(kept):
                if total < low:
                    break
                text = " ".join(s for s, _ in kept[start:])
                if (text.count(",") <= 9 and len(CAP.findall(text[1:])) >= 2
                        and not held.is_leaked(text)[0]):
                    yield text
                    break
                total -= length


def setup(args):
    global held, skip
    from pack_dialogue_training import protected
    from songyan_omni.golden import load_clips

    held = protected(args.speech, args.data)
    skip = set()
    for split in ("train", "dev"):
        with (args.narration/(split+".jsonl")).open() as f:
            for r in map(json.loads, f):
                if r["group"].startswith("narrated_") and r["edition"] == "en":
                    skip.add(str(r["id"]))
                    if split == "dev":
                        held.add_sample(r["text"])
    with gzip.open(args.articles/"en.jsonl.gz") as f:
        skip.update(str(r["id"]) for r in map(json.loads, f))
    for c in load_clips(args.golden):
        held.add_sample(c.text)
    for file in args.fleurs.glob("*/test.tsv"):
        for line in file.read_text().splitlines():
            held.add_sample(line.split("\t")[2])


def select(job):
    index, path, out, limit = job
    import pyarrow.parquet as pq
    stats = Counter()
    dest = out/f"passages{index:02d}.jsonl.gz"
    seen = set()
    source = pq.ParquetFile(path)
    with gzip.open(dest, "wt", compresslevel=3) as target:
        for batch in source.iter_batches(batch_size=128, columns=["id", "title", "text"], use_threads=False):
            for r in batch.to_pylist():
                stats["articles"] += 1
                if str(r["id"]) in skip:
                    continue
                best = None
                for text in windows(r["text"], held):
                    if best is None or len(text.split()) > len(best.split()):
                        best = text
                    if len(text.split()) >= 52:
                        break
                if not best:
                    continue
                key = normalize_for_isolation(best)
                if key in seen:
                    continue
                seen.add(key)
                print(json.dumps(dict(id=r["id"], title=r["title"], edition="en", text=best),
                                 ensure_ascii=False, separators=(",", ":")), file=target)
                stats["candidates"] += 1
                stats["over_51_words"] += int(len(best.split()) >= 52)
            if len(seen) >= limit:
                break
    print("Finished shard", dest.name, dest.stat().st_size, dict(stats), flush=True)
    return stats


def main(args):
    paths = sorted(args.wiki.glob("*.parquet"))
    if not paths or not (args.fleurs/"en_us/test.tsv").exists():
        raise ValueError("Expected English articles and the FLEURS evaluation split")
    args.out.mkdir(parents=True)
    shutil.copyfile(args.source, args.out/"source.json")
    jobs = [(i, p, args.out, args.limit) for i, p in enumerate(paths)]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=setup, initargs=(args,)) as pool:
        print("English article pool", sum(pool.map(select, jobs), Counter()))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for field in ("wiki", "source", "speech", "data", "narration", "articles", "golden", "fleurs", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--limit", type=int, default=18000)
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args())
