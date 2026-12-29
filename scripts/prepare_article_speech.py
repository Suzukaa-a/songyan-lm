#!/usr/bin/env python3
"""Select connected paragraphs for stock-voice training, excluding all previously read articles.

Usage: python scripts/prepare_article_speech.py --wiki public_text/wiki --passages public_text/passages \
    --speech readSpeech --narration spokenR4 --data sourceDev --golden public_eval --out paragraphs
The output needs the full training exclusion check before synthesis.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import re
import shutil

from sample_encyclopedia import BORING, CAP, EN, LATIN, ZH, normalize


def paragraphs(body, lang):
    eng = lang == "en"
    low, high = (52, 76) if eng else (110, 143)
    for raw in body.splitlines()[:16]:
        if BORING.match(raw):
            return
        if len(raw) < low*(4 if eng else 1):
            continue
        text = normalize(raw, lang)
        lines = re.split(r"(?<=[.!?])\s+(?=[A-Z])" if eng else r"(?<=[。！？])", text)
        parts, size = [], 0
        for line in lines:
            if not line:
                continue
            count = len(line.split()) if eng else len(line)
            ok = (EN.fullmatch(line) and line[-1] in ".!?" and
                  not re.search(r"\b[A-Za-z]\.|\b(?:www|http)|\.{2,}", line) and
                  all(len(w) < 24 and not (len(w)>2 and w.isupper()) for w in LATIN.findall(line))
                  if eng else ZH.fullmatch(line) and line[-1] in "。！？" and line.count("、") < 4)
            if not ok:
                parts, size = [], 0
                continue
            while parts and size+count > high:
                size -= parts.pop(0)[1]
            parts.append((line, count))
            size += count
            if low <= size <= high:
                passage = (" " if eng else "").join(x[0] for x in parts)
                if eng:
                    if passage.count(",") <= 9 and len(CAP.findall(passage[1:])) >= 3:
                        yield passage
                elif all(passage.count(l)==passage.count(r) for l,r in [("《","》"),("“","”"),("‘","’")]):
                    yield passage


def collect(path, *, out, skip, cap):
    import pyarrow.parquet as pq
    from opencc import OpenCC
    lang = path.parent.suffix[1:]
    convert = OpenCC("t2s").convert if lang == "zh" else str
    dest = out/(lang+"-"+path.stem+".tmp.gz")
    count = 0
    with gzip.open(dest, "wt", compresslevel=1) as f:
        for b in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["id","title","text"],use_threads=False):
            for r in b.to_pylist():
                if (lang,str(r["id"])) in skip:
                    continue
                text = next(paragraphs(r["text"], lang), None)
                if text:
                    print(json.dumps(dict(id=r["id"], title=r["title"], edition=lang,
                                          text=convert(text)), ensure_ascii=False), file=f)
                    count += 1
                    if count >= cap:
                        return dest
    return dest


def prepare(args):
    from pack_dialogue_training import protected
    from songyan_omni.golden import load_clips
    from songyan_omni.eval_isolator import normalize_for_isolation
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.passages/"source.json", args.out/"source.json")
    skip = set()
    dev = []
    for split in ("train","dev"):
        with (args.narration/(split+".jsonl")).open() as f:
            for r in map(json.loads, f):
                if r["group"].startswith("narrated_"):
                    skip.add((r["edition"],str(r["id"])))
                    if split == "dev":
                        dev.append(r["text"])
    print("Reserved articles",len(skip),flush=True)
    hold = None
    with ProcessPoolExecutor(args.workers) as jobs:
        for lang, cap in [("en",7000),("zh",1700)]:
            paths = sorted((args.wiki/("20231101."+lang)).glob("*.parquet"))
            if not paths:
                raise FileNotFoundError(lang)
            work = jobs.map(partial(collect,out=args.out,skip=skip,cap=cap), paths)
            if hold is None:
                hold = protected(args.speech, args.data)
                for t in dev:
                    hold.add_sample(t)
                for c in load_clips(args.golden):
                    hold.add_sample(c.text)
            dest = args.out/(lang+".jsonl.gz")
            seen = set()
            stats = Counter()
            with gzip.open(dest, "wt", compresslevel=2) as target:
                for result in work:
                    with gzip.open(result, "rt") as records:
                        for line in records:
                            r = json.loads(line)
                            norm = normalize_for_isolation(r["text"])
                            stats["candidate"] += 1
                            if norm in seen or hold.is_leaked(r["text"])[0]:
                                continue
                            seen.add(norm)
                            target.write(line)
                            stats["train_candidates"] += 1
                    print("Connected paragraphs",lang,dict(stats),flush=True)
            print("Ready for full isolation",lang,dest.stat().st_size,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("wiki", "passages", "speech", "narration", "data", "golden", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    prepare(parser.parse_args())

