#!/usr/bin/env python3
"""Fetch English-dominant, conversational code switching on the training machine.

Usage: python scripts/fetch_conversation_training.py --out speechSG
The pinned MERaLiON release lists the Singapore Open Data Licence. ASR-PART4
contains both train and test objects. Only the train parquet files are selected.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import requests

REPOSITORY = "MERaLiON/Multitask-National-Speech-Corpus-v1"
REVISION = "85d0d88465fa5991b871af1d1f6c71cbc0ae4981"
PART = "ASR-PART4"
CREDIT = {
    "source": "Multitask National Speech Corpus, derived from IMDA National Speech Corpus",
    "publisher": "MERaLiON",
    "dataset": f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}/{PART}",
    "license": "https://data.gov.sg/open-data-licence",
    "split": "train",
}


def training_files():
    response = requests.get(
        f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/{PART}?limit=1000",
        timeout=30,
    )
    response.raise_for_status()
    files = [f for f in response.json() if re.fullmatch(r"ASR-PART4/train-\d{5}-of-\d{5}\.parquet", f["path"])]
    files.sort(key=lambda f: f["path"])
    if not files or [f["path"] for f in files] != [
            f"{PART}/train-{i:05d}-of-{len(files):05d}.parquet" for i in range(len(files))]:
        raise ValueError("The training split listing is incomplete")
    return files


def fetch(folder, entry, *, repository=REPOSITORY, revision=REVISION):
    path = folder / Path(entry["path"]).name
    if path.exists() and path.stat().st_size == entry["size"]:
        return path.stat().st_size
    url = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{entry['path']}"
    part = path.with_suffix(".partial")
    with requests.get(url, stream=True, timeout=(15, 60)) as reply:
        if not reply.ok:
            raise IOError(f"{path.name}: HTTP {reply.status_code}")
        with part.open("wb") as out:
            for chunk in reply.iter_content(1 << 20):
                out.write(chunk)
    if part.stat().st_size != entry["size"]:
        raise IOError(f"Incomplete training shard {path.name}")
    part.replace(path)
    return entry["size"]


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "source.json").write_text(json.dumps(CREDIT, indent=2))
    files = training_files()
    print("Training sources", len(files), sum(f["size"] for f in files), flush=True)
    total = 0
    failures = []
    with ThreadPoolExecutor(args.workers) as pool:
        tasks = [(f, pool.submit(fetch, args.out, f)) for f in files]
        for i, (f, result) in enumerate(tasks, 1):
            try:
                total += result.result()
            except (OSError, requests.RequestException) as error:
                failures.append((f["path"], type(error).__name__))
            if i % 10 == 0 or i == len(files):
                print("Received", i - len(failures), "of", len(files), total, flush=True)
    if failures:
        raise IOError(f"Remaining training shards: {failures}")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    run(p.parse_args())
