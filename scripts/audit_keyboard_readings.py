#!/usr/bin/env python3
"""Rerank genuine native keyboard alternatives with the speech reading model.

Usage: python scripts/audit_keyboard_readings.py --keyboard M/keyboard.sym --tokenizer M/tokenizer.json \
    --lexicon v9_word_py.tsv.gz --checkpoint wideChoice/step_056000.pt --predictions native_reviewM
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct

import numpy as np
import torch

from eval_unified_typing import summary
from songyan_omni.reading_choice import Alphabet, ReadingChoice
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def mobile_embedding(path, tokenizer):
    """Read the same row-quantized character table as the standalone keyboard."""
    with path.open("rb") as source:
        magic, version, count, dim = struct.unpack("<4s3I", source.read(16))
        if magic != b"SYNM" or version not in (1, 3) or count != len(tokenizer.id_to_bytes):
            raise ValueError("Expected a mobile MoE and its own tokenizer")
        source.seek(128)
        offsets = np.fromfile(source, "<u4", count+1)
        if not np.array_equal(offsets, np.cumsum([0, *map(len, tokenizer.id_to_bytes)])):
            raise ValueError("Different keyboard text rows")
        source.seek(-source.tell() % 64, 1)
        if source.read(int(offsets[-1])) != b"".join(tokenizer.id_to_bytes):
            raise ValueError("The keyboard vocabulary does not match the reading model")
        source.seek(-source.tell() % 64 + count, 1)
        source.seek(-source.tell() % 64, 1)
        q = np.fromfile(source, "i1", count*dim).reshape(count, dim)
        source.seek(-source.tell() % 64, 1)
        scales = np.fromfile(source, "<f4", count)
    return torch.from_numpy(q*scales[:, None])


def alternatives(row, alphabet):
    """Leave the key alignment untouched. Only compare identical pronunciation sequences."""
    best = row["all"]
    if not best or any(c not in alphabet.codes for c in best):
        return []
    codes = [alphabet.codes[c] for c in best]
    phones = alphabet.phone_ids[codes]
    results = [(best, codes)]
    for option in row["proposals"]:
        word = option["text"]
        if word == best or len(word) != len(best) or not all(c in alphabet.codes for c in word):
            continue
        ids = [alphabet.codes[c] for c in word]
        if torch.equal(phones, alphabet.phone_ids[ids]):
            results.append((word, ids))
    return results if len(results) > 1 else []


@torch.inference_mode()
def score(model, rows, alphabet):
    jobs = []
    for i, row in enumerate(rows):
        for text, codes in alternatives(row, alphabet):
            jobs.append((i, text, codes))
    results = [[] for _ in rows]
    for i in range(0, len(jobs), 64):
        batch = jobs[i:i+64]
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x[2]) for x in batch], batch_first=True)
        scores = []
        for context in (ids, torch.zeros_like(ids)):
            logprob = model(ids, context).log_softmax(-1)
            values = logprob.gather(-1, model.index[ids].unsqueeze(-1)).squeeze(-1)
            scores.append((values*ids.ne(0)).sum(1).tolist())
        for (index, text, _), full, phonetic in zip(batch, *scores, strict=True):
            results[index].append((text, full, phonetic))
    return results


def select(previous, choices, context_weight, margin):
    if not choices:
        return previous

    def quality(item):
        return context_weight*item[1]+(1.-context_weight)*item[2]

    best = max(choices, key=quality)
    return best[0] if quality(best)-quality(choices[0]) > margin else previous


def evaluate(rows, scores, weight, margin):
    by = {"clean": [], "typo": []}
    for row, options in zip(rows, scores, strict=True):
        text = select(row["all"], options, weight, margin)
        by["clean" if row["category"] == "clean_guard" else "typo"].append(dict(row, revised=text))
    result = {}
    for name, group in by.items():
        correct = sum(r["all"] != r["ref"] == r["revised"] for r in group)
        harmed = sum(r["all"] == r["ref"] != r["revised"] for r in group)
        result[name] = dict(before=summary(group, "all"), after=summary(group, "revised"),
                            corrected=correct, harmed=harmed)
    return result


def assess(args, state):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    alphabet = Alphabet.load(args.tokenizer, args.lexicon)
    model = ReadingChoice(mobile_embedding(args.keyboard, tok), alphabet, **state["spec"]).eval()
    model.load_state_dict(state["model"])
    rows = json.loads((args.predictions/"validation"/"correction_predictions.json").read_text())
    values = score(model, rows, alphabet)
    ranked = []
    for weight in (0., .5, 1.):
        for margin in (0., .5, 1., 2., 3., 4., 6., 8., float("inf")):
            groups = evaluate(rows, values, weight, margin)
            if any(g["harmed"] > g["corrected"] for g in groups.values()):
                continue
            gain = sum(g["corrected"]-g["harmed"] for g in groups.values())
            cer = sum(g["after"]["cer_pct"] for g in groups.values())
            ranked.append((gain, -cer, margin, weight, groups))
    _, _, margin, weight, report = max(ranked, key=lambda item: item[:4])
    print("Keyboard calibration", state["step"], weight, margin, json.dumps(report), flush=True)
    test = json.loads((args.predictions/"correction_predictions.json").read_text())
    if {r["ref"] for r in test} & {r["ref"] for r in rows}:
        raise ValueError("The calibration and test prompts overlap")
    print("Keyboard held", state["step"], json.dumps(evaluate(test, score(model, test, alphabet), weight, margin)),
          flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("keyboard", "tokenizer", "lexicon", "checkpoint", "predictions"):
        p.add_argument("--"+name, required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    assess(args, torch.load(args.checkpoint, map_location="cpu", weights_only=True))
