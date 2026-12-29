#!/usr/bin/env python3
"""Index original long-form speech and unpack only previously isolated training rows.

Usage: python scripts/prepare_long_aed.py --packed recovery/training/packed --out longAudio --scan
       python scripts/prepare_long_aed.py --packed recovery/training/packed --out longAudio --selected train_rows.npy
       python scripts/prepare_long_aed.py --packed recovery/training/packed --out books --books book_rows.npz
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
from time import monotonic

import numpy as np
import soundfile as sf

from songyan_omni.eval_isolator import is_blacklisted_source, normalize_for_isolation, uses_qwen_asr_transcript


CORPORA = ("articleSpeech", "spokenPassage", "uncutDialogue", "wildPassage", "variedRouteSpeech")


def training_rows(root, originals):
    seen = set()
    for path in originals:
        with gzip.open(path/"references.jsonl.gz", "rt") as stream:
            seen.update(normalize_for_isolation(r[3]) for r in map(json.loads,stream))
    for name in CORPORA:
        folder = root/name
        with gzip.open(folder/"train.jsonl.gz", "rt") as stream:
            for i, row in enumerate(map(json.loads,stream)):
                seconds = row["duration"]
                if not (12 <= seconds <= 34 and row["lang"] == "cmn"):
                    continue
                if (row.get("is_synth") or row.get("is_regional") or row.get("val_bucket") or
                        row.get("label_source","published transcript") != "published transcript" or
                        is_blacklisted_source(row["source"]) or uses_qwen_asr_transcript(row)):
                    continue
                text = normalize_for_isolation(row["text"])
                if text in seen or len(text) < 10 or not .6 <= len(text)/seconds <= 10:
                    continue
                seen.add(text)
                yield name, i, row


def unpack(task):
    path, offset, size = task
    with path.open("rb") as f:
        f.seek(offset)
        samples, rate = sf.read(io.BytesIO(f.read(size)),dtype="float32")
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Invalid training signal")
    if rate != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(rate,16000)
        samples = resample_poly(samples,16000//g,rate//g)
    return samples


def book_rows(root, selected):
    with np.load(selected,allow_pickle=False) as keep:
        ids = set(keep["ids"].tolist())
        shards = set(keep["shards"].tolist())
    with gzip.open(root/"approvedBooks"/"train.jsonl.gz","rt") as stream:
        for i, row in enumerate(map(json.loads,stream)):
            if i not in ids:
                continue
            ids.remove(i)
            speakers = {key.split("-")[0] for key in row["recordings"]}
            if (len(speakers)!=1 or row["tar"] not in shards or row["lang"]!="en" or
                    row["source"] not in ("openslr/librispeech_asr:train.100","openslr/librispeech_asr:train.360")):
                raise ValueError("Expected approved English training speech from a single reader")
            # Adjacent and combined clips from one chapter belong to the same split.
            yield "approvedBooks", f"{speakers.pop()}:{i}", row
    if ids:
        raise ValueError("Selected recordings missing from the English training index")


def training_readers(packed, books, seed=31885):
    """Reuse the long English split, keeping every held reader out of short crops."""
    from pack_training_backup import require_training
    from train_long_aed import split_books

    root = packed/"approvedBooks"
    with gzip.open(books/"references.jsonl.gz", "rt") as f:
        labels = list(map(json.loads, f))
    lengths = np.load(books/"sizes.npy", allow_pickle=False)
    short, long, _, _ = split_books(labels, 0, 0, lengths/160, seed)
    selected = {int(labels[i][1].split(":")[2]): labels[i] for i in np.concatenate((short, long))}
    with gzip.open(root/"train.jsonl.gz", "rt") as f:
        for i, row in enumerate(map(json.loads, f)):
            if i not in selected:
                continue
            _, key, lang, text = selected.pop(i)
            require_training(row)
            readers = {r.split("-")[0] for r in row["recordings"]}
            if (readers != {key.split(":")[1]} or lang != "en" or row["text"] != text or
                    row["source"] not in ("openslr/librispeech_asr:train.100","openslr/librispeech_asr:train.360")):
                raise ValueError("English training recording does not match the original chapter")
            yield row["duration"], [(root, row)]
    if selected:
        raise ValueError("Missing English recording in the training archive")


def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    if args.books:
        write_recordings(args,list(book_rows(args.packed,args.books)))
        return
    items = list(training_rows(args.packed,args.original))
    if args.scan:
        with gzip.open(args.out/"rows.jsonl.gz","wt") as stream:
            for name, i, row in items:
                print(json.dumps((name,i,row["id"],row["member"],row["text"],row["duration"],
                                  row["source"],row["is_csw"]),ensure_ascii=False),file=stream)
        print("Candidates",len(items),Counter(x[0] for x in items),flush=True)
        return
    chosen = np.load(args.selected,allow_pickle=False)
    if chosen.dtype.kind not in "iu" or chosen.ndim!=2 or chosen.shape[1]!=2:
        raise ValueError("Expected corpus numbers and row offsets")
    rows = {(CORPORA.index(name),i):r for name,i,r in items}
    records = [(CORPORA[c],idx,rows[c,idx])for c,idx in chosen]
    write_recordings(args,records)


def write_recordings(args,records):
    jobs = []
    for name,idx,row in records:
        jobs.append((args.packed/name/"real_shards"/row["tar"],row["offset"],row["size"]))
    start = monotonic()
    sizes = []
    counts = Counter()
    with (args.out/"original.f32").open("wb")as audio, gzip.open(args.out/"references.jsonl.gz","wt")as stream:
        with ThreadPoolExecutor(args.workers) as pool:
            for base in range(0,len(records),128):
                batch = records[base:base+128]
                waves = pool.map(unpack,jobs[base:base+128])
                for (name,idx,row),wave in zip(batch,waves,strict=True):
                    if abs(len(wave)/16000-row["duration"]) > .15:
                        raise ValueError(("Unexpected duration",name,idx,len(wave)/16000,row["duration"]))
                    wave.astype("<f4",copy=False).tofile(audio)
                    sizes.append(len(wave))
                    lang = "csw" if row["is_csw"] else row["lang"]
                    counts[lang] += 1
                    print(json.dumps((len(sizes)-1,f"{name}:{idx}",lang,row["text"]),ensure_ascii=False),file=stream)
                if base%1024==0:
                    print("Unpacked",len(sizes),len(records),round(monotonic()-start,1),flush=True)
    np.save(args.out/"sizes.npy",sizes)
    print("Recordings",dict(counts),"hours",round(sum(sizes)/57600000,3),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for field in ("packed","out"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--original",type=Path,nargs="+",default=[])
    scope=p.add_mutually_exclusive_group(required=True)
    scope.add_argument("--scan",action="store_true")
    scope.add_argument("--selected",type=Path)
    scope.add_argument("--books",type=Path)
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args())

