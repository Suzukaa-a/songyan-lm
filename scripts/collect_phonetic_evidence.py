#!/usr/bin/env python3
"""Collect first-pass spelling alternatives from the deployed acoustic route, without prompts.

Usage: python scripts/collect_phonetic_evidence.py --pool pool --acoustic sense_small --source experts/funCTC \
    --base turnRouted/step_001400.pt --frozen-route temporalRoute/step_002000.pt phraseDepth/step_007500.pt \
    --duration activeDepth/step_001000.pt --speech variedRouteSpeech --dev zhValidation \
    --fleurs fleurs --out spellings
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import tarfile
from time import monotonic

import soundfile as sf
import torch
from audit_reading_fusion import spellings
from train_shared_readout import fixed_speech
from validate_fleurs import entries, comparison_text
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.unified_batches import read_record


def development(root, disallowed):
    rows = {}
    for line in (root/"dev.tsv").read_text().splitlines():
        uid, name, text, _, _, ns, _ = line.split("\t")
        rows[name] = text, int(ns), uid
    with tarfile.open(root/"dev.tar.gz", "r|gz") as data:
        for part in data:
            if not part.isfile():
                continue
            text, n, uid = rows.pop(Path(part.name).name)
            if comparison_text(text) in disallowed:
                continue
            wave, rate = sf.read(BytesIO(data.extractfile(part).read()), dtype="float32")
            if rate != 16000 or wave.shape != (n,):
                raise ValueError("Unexpected validation audio")
            yield wave, text, "fleurs_dev", uid
    if rows:
        raise ValueError("Missing validation audio")


def selection(path, forbidden, allow_mixed=False):
    rows = []
    with path.open() as f:
        for row in map(json.loads, f):
            if row["group"] != "cmn" and not (allow_mixed and row["group"] in ("csw", "yue", "regional_cmn")):
                continue
            if not 2 <= row["duration"] <= 35 or comparison_text(row["text"]) in forbidden:
                continue
            if is_blacklisted_source(row["source"]) or uses_qwen_asr_transcript(row):
                continue
            rows.append(row)
    return sorted(rows, key=lambda x: x["duration"])


def batches(root, samples):
    def read(row):
        return read_record(root, row), row["text"], row["group"], row["source"]

    with ThreadPoolExecutor(4) as workers:
        for i in range(0, len(samples), 24):
            batch = samples[i:i+24]
            yield list(workers.map(read, batch)) if root else batch


@torch.inference_mode()
def collect(draft, path, root, samples):
    start = monotonic()
    tmp = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    print("Collecting", path, len(samples), flush=True)
    count = Counter()
    with tmp.open("w") as out:
        for i, batch in enumerate(batches(root, samples)):
            z, sizes, _, _ = acoustic_forward(draft, [x[0] for x in batch])
            # Match the eight nonblank hypotheses exposed by the native projection.
            scores, indices = z.log_softmax(-1).topk(8, dim=-1)
            indices[...,0] = z.argmax(-1)
            for item, n, top, values in zip(batch, sizes, indices.tolist(), scores.tolist(), strict=True):
                wave, text, group, source = item
                hyp, alternatives = spellings(draft.speech.pieces, top[:n], values[:n])
                print(json.dumps([group, hyp, text, round(len(wave)/16000, 3), source, alternatives],
                                 ensure_ascii=False, separators=(",",":")), file=out)
                count[group] += 1
            del z, scores, indices
            if i % 100 == 0:
                print("Aligned", path, sum(count.values()), "seconds", round(monotonic()-start, 1), flush=True)
    tmp.replace(path)
    print("Finished", path, dict(count), path.stat().st_size, flush=True)


def run(args):
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(exist_ok=True, parents=True)
    blocked = {comparison_text(t) for _, t, _ in entries(args.fleurs/"cmn_hans_cn").values()}
    dev = sorted(development(args.dev, blocked), key=lambda row: len(row[0]))
    blocked.update(comparison_text(x[1]) for x in dev)
    val = selection(args.speech/"dev.jsonl", blocked, allow_mixed=True)
    blocked.update(comparison_text(x["text"]) for x in val)
    with fixed_speech(args) as draft:
        if not args.train_only:
            collect(draft, args.out/"fleurs_dev.jsonl", None, dev)
            collect(draft, args.out/"held.jsonl", args.speech, val)
        train = selection(args.speech/"train.jsonl", blocked)
        print("Sources", dict(Counter(r["source"] for r in train)), flush=True)
        collect(draft, args.out/"training.jsonl", args.speech, train)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    for name in ("pool","acoustic","base","source","duration","speech","dev","fleurs","out"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--frozen-route", type=Path, nargs=2, required=True)
    ap.add_argument("--train-only", action="store_true")
    run(ap.parse_args())
