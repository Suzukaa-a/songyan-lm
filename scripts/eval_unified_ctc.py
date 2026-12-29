#!/usr/bin/env python3
"""Diagnose phonetic alignment separately from text decoding, including English spellings.

Usage: PYTHONPATH=src python scripts/eval_unified_ctc.py --tokenizer FILE --model FILE --lexicons DIR --speech DIR --out DIR
"""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

import torch

from songyan_omni.data_utils import _levenshtein
from songyan_omni.golden import load_clips
from songyan_omni.mobile import MobileModel
from songyan_omni.pronunciation import Pronunciation
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import bucket, read_record


def collapse(sequence):
    return [v for v, _ in groupby(sequence) if v]


def dataset(opts):
    if opts.golden:
        for c in load_clips(opts.golden):
            yield c.uid, c.split, c.lang, c.text, c.load
    else:
        val = [json.loads(line) for line in (opts.speech/"val.jsonl").open()]
        for r in sorted(val, key=lambda row: row["duration"]):
            yield r["member"], bucket(r), r["lang"], r["text"], lambda r=r: read_record(opts.speech, r)


def counter(reference, predicted, letters):
    ref_en = [v for v in reference if v in letters]
    hyp_en = [v for v in predicted if v in letters]
    return Counter(n=1, ref=len(reference), hyp=len(predicted), errors=_levenshtein(reference, predicted),
                   reference_letters=len(ref_en), predicted_letters=len(hyp_en),
                   spelling_errors=_levenshtein(ref_en, hyp_en), false_start=int(not reference and bool(predicted)),
                   empty=int(not predicted), exact=int(reference == predicted))


@torch.inference_mode()
def evaluate(opts):
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    phones = Pronunciation(tok, opts.lexicons)
    letters = {phones.lookup[v] for k, v in phones.spelling.items() if k.isalpha()}
    model = MobileModel.from_checkpoint(opts.model, tok).eval().to(device="cuda", dtype=torch.bfloat16)
    mel = MelExtractor(torch.device("cuda"))
    rows = torch.tensor(phones.rows, device="cuda")
    records = list(dataset(opts))
    counts = defaultdict(Counter)
    opts.out.mkdir(parents=True, exist_ok=True)
    with (opts.out/"ctc_predictions.jsonl").open("w") as f:
        for i in range(0, len(records), opts.batch):
            batch = records[i:i+opts.batch]
            waves = [r[4]() for r in batch]
            _, lengths, logits = model.from_audio(waves, mel, ctc_rows=rows)
            for item, length, seq in zip(batch, lengths, logits.argmax(-1).tolist(), strict=True):
                uid, split, lang, text, _ = item
                units = collapse(seq[:2*length])
                target = phones.encode(text, lang)
                counts[split].update(counter(target, units, letters))
                print(json.dumps(dict(id=uid, split=split, ref=target, hyp=units)), file=f)
    results = {}
    for split, stats in counts.items():
        results[split] = dict(stats)
        for name, error, total in (("unit_error", "errors", "ref"),
                                   ("spelling_error", "spelling_errors", "reference_letters")):
            if stats[total]:
                results[split][name] = round(100*stats[error]/stats[total], 3)
        print(split, stats["n"], results[split].get("unit_error"), results[split].get("spelling_error"),
              stats["ref"], stats["hyp"], "false starts", stats["false_start"])
    (opts.out/"ctc_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("tokenizer", "model", "lexicons", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--golden", type=Path)
    source.add_argument("--speech", type=Path)
    ap.add_argument("--batch", type=int, default=24)
    evaluate(ap.parse_args())

