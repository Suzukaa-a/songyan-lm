#!/usr/bin/env python3
"""Read voice-training passages from a fixed Wikimedia dump, retaining article credit.

Usage: python scripts/sample_encyclopedia.py --root public_text/wiki --out public_text/passages
The output is a candidate pool. Isolate held-out material before using it for training.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import random
import re
import unicodedata

REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SOURCE = "wikimedia/wikipedia"
CREDIT = "Wikipedia contributors, 2023-11-01. https://creativecommons.org/licenses/by-sa/3.0/"
BORING = re.compile(r"^(references|external links|notes|see also|sources|bibliography|參考|参考|外部|参见|另见)", re.I)
PAREN = re.compile(r"[(（][^()（）]{0,160}[)）]")
EN = re.compile(r"[A-Za-z .,';:!?\-]+")
ZH = re.compile(r"[\u4e00-\u9fff，。、《》：；！？“”‘’·、]+")
CAP = re.compile(r"\b[A-Z][a-z]{2,}\b")
LATIN = re.compile(r"[a-zA-Z]+")
HAN = re.compile(r"[\u4e00-\u9fff]")


def normalize(line, lang):
    line = PAREN.sub("", line.replace("’", "'").replace("‘", "'"))
    if lang == "en":
        line = unicodedata.normalize("NFC", line).replace("“","").replace("”","").replace('"', '')
        return re.sub(r" +", " ", line.replace("–", ", ").replace("—", ", ")).strip()
    return re.sub(r"\s+", "", line).strip()


def snippets(body, lang):
    for paragraph in body.splitlines()[:12]:
        if BORING.match(paragraph):
            break
        if len(paragraph) < (65 if lang == "en" else 23):
            continue
        paragraph = normalize(paragraph, lang)
        seq = re.split(r"(?<=[.!?])\s+(?=[A-Z])" if lang == "en" else r"(?<=[。！？])", paragraph)
        for i, part in enumerate(seq):
            if lang == "en":
                if not 65 <= len(part) <= 335 or not EN.fullmatch(part) or part[-1] not in ".?!":
                    continue
                words = LATIN.findall(part)
                if not 13 <= len(words) <= 54 or max(map(len, words)) > 24:
                    continue
                if any(len(w)>2 and w.isupper() for w in words):
                    continue
                # Names and technical vocabulary are both useful. Reject lists and initials.
                if part.count(",") > 6 or re.search(r"\b[A-Za-z]\.|\b(?:www|http)|\.{2,}", part):
                    continue
                if len(CAP.findall(part[1:])) < 2 and sum(len(w) >= 10 for w in words) < 3:
                    continue
                yield part
            else:
                if i + 1 < len(seq) and len(part) < 50 and len(part)+len(seq[i+1]) < 94:
                    part += seq[i+1]
                if not 26 <= len(part) <= 102 or not ZH.fullmatch(part) or part[-1] not in "。！？":
                    continue
                if part.count("、") > 4 or part.count("，") > 7 or part.count("·") > 2:
                    continue
                if any(part.count(a) != part.count(b) for a,b in [("《","》"),("“","”")]):
                    continue
                if len(HAN.findall(part)) >= .85*len(part):
                    yield part


def sample_one(p, count):
    import pyarrow.parquet as pq
    from opencc import OpenCC
    lang = p.parent.name.split(".")[-1]
    convert = OpenCC("t2s").convert if lang == "zh" else None
    rng = random.Random(p.name+lang+"/284")
    table = pq.ParquetFile(p)
    selected = []
    for batch in table.iter_batches(batch_size=768, columns=["id","title","text"], use_threads=False):
        idx = list(range(len(batch)))
        rng.shuffle(idx)
        for j in idx:
            r = batch.slice(j,1).to_pylist()[0]
            text = next(snippets(r["text"],lang), None)
            if not text:
                continue
            if convert:
                text = convert(text)
            selected.append((r["id"], r["title"], text))
            if len(selected) >= count:
                return selected
    return selected


def main(opts):
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out/"source.json").write_text(json.dumps(dict(source=SOURCE,revision=REVISION,
        credit=CREDIT,modifications="Removed parentheticals and quotes, normalized spaces and Chinese script. "
        "Source article: https://{edition}.wikipedia.org/?curid={id}", license="CC-BY-SA-3.0"),indent=2))
    for edition, limit in [("en",opts.english),("zh",opts.mandarin)]:
        files = sorted((opts.root/("20231101."+edition)).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(edition)
        with ProcessPoolExecutor(min(6,len(files))) as jobs:
            groups = list(jobs.map(partial(sample_one,count=limit//len(files)+25),files))
        rows = [r for g in groups for r in g]
        rng = random.Random(4138)
        rng.shuffle(rows)
        seen = set()
        with gzip.open(opts.out/(edition+".jsonl.gz"),"wt",compresslevel=2) as f:
            for uid, title, text in rows:
                if text.casefold() in seen:
                    continue
                seen.add(text.casefold())
                print(json.dumps(dict(id=uid,edition=edition,title=title,text=text),
                                 ensure_ascii=False,separators=(",",":")),file=f)
                if len(seen)==limit:
                    break
        print(edition, len(seen), (opts.out/(edition+".jsonl.gz")).stat().st_size,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--english",type=int,default=68000)
    parser.add_argument("--mandarin",type=int,default=24000)
    main(parser.parse_args())

