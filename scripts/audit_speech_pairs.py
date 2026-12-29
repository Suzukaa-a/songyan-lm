#!/usr/bin/env python3
"""Measure audio/text agreement without replacing any transcript.

Usage: PYTHONPATH=src python scripts/audit_speech_pairs.py --speech DIR --teacher DIR \
    --tokenizer FILE --out scores.tsv --per-source 256 --contrast
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from clean_and_distill_phase1 import assert_allowed_teacher_model
from songyan_omni.cross_tokenizer import FireRedTeacher
from songyan_omni.ctc_choices import distance
from songyan_omni.ctc_equivalence import transcript
from songyan_omni.data_utils import tokenize_for_mer, to_simplified
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import read_record


def sample(root, limit, seed):
    """Preserve line numbers so audit scores never have to repeat transcript text or audio IDs."""
    rng = random.Random(seed)
    seen, groups = Counter(), defaultdict(list)
    with (root/"train.jsonl").open() as f:
        for n, row in enumerate(map(json.loads, f)):
            key = row["source"]
            seen[key] += 1
            if not limit:
                yield n, row
            elif seen[key] <= limit:
                groups[key].append((n, row))
            else:
                k = rng.randrange(seen[key])
                if k < limit:
                    groups[key][k] = n, row
    if limit:
        yield from itertools.chain.from_iterable(groups.values())


def reference(teacher, text):
    words = tokenize_for_mer(to_simplified(transcript(text)))
    _, ids = teacher.engine.tokenizer.tokenize(" ".join(words))
    return list(ids)


def hypothesis_scores(teacher, memory, mask, paths, targets):
    logits = teacher.decode(memory, mask, targets)
    y = torch.full(logits.shape[:2], -100, device=memory.device, dtype=torch.long)
    for i, row in enumerate(targets):
        if row:
            y[i, :len(row)] = torch.tensor(row, device=y.device)
    cost = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
    sizes = y.ne(-100).sum(1).clamp_min(1)
    ce = (cost.sum(1)/sizes).tolist()
    accuracy = ((logits.argmax(-1) == y).sum(1)/sizes).tolist()
    for ref, pred, loss, correct in zip(targets, paths, ce, accuracy, strict=True):
        yield (len(ref), len(pred), distance(ref, pred), round(loss, 4), round(correct, 4))


def swapped(batch):
    targets = list(range(len(batch)))
    by_source = defaultdict(list)
    for i, (_, r) in enumerate(batch):
        by_source[r["source"]].append(i)
    for rows in by_source.values():
        for i, j in zip(rows, rows[1:]+rows[:1]):
            if batch[i][1]["text"] != batch[j][1]["text"]:
                targets[i] = j
    return targets


@torch.inference_mode()
def run(args):
    assert_allowed_teacher_model(str(args.teacher))
    teacher = FireRedTeacher(args.teacher, SongyanUnifiedTokenizer.load(args.tokenizer), torch.device("cuda"))
    feed = sample(args.speech, args.per_source, args.seed)
    total = audio = 0
    start = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("x") as dest:
        print("row\tsource\tseconds\tref\tctc\tedits\tnll\taccuracy\tshuffled", file=dest)
        while part := list(itertools.islice(feed, args.batch * 96)):
            part.sort(key=lambda x: (x[1]["source"] if args.contrast else "", x[1]["duration"]))
            futures = [pool.submit(read_record, args.speech, r) for _, r in part]
            for i in range(0, len(part), args.batch):
                batch = part[i:i+args.batch]
                waves = [result.result() for result in futures[i:i+args.batch]]
                targets = [reference(teacher, r["text"]) for _, r in batch]
                memory, lengths, mask = teacher.encode(waves)
                ids = teacher.model.ctc.ctc_lo(memory).argmax(-1).tolist()
                paths = [[k for k, _ in itertools.groupby(row[:n]) if k]
                         for row, n in zip(ids, lengths.tolist(), strict=True)]
                if args.contrast:
                    other = swapped(batch)
                for shuffled in range(1+int(args.contrast)):
                    truth = targets if not shuffled else [targets[j] for j in other]
                    for j, values in enumerate(hypothesis_scores(teacher, memory, mask, paths, truth)):
                        if shuffled and other[j] == j:
                            continue
                        idx, r = batch[j]
                        print(idx, r["source"], round(r["duration"], 4), *values, shuffled, sep="\t", file=dest)
                total += len(batch)
                audio += sum(len(w) for w in waves)/57600000
                if total == len(batch) or total % (args.batch*96) == 0:
                    dest.flush()
                    print("Reviewed", total, "hours", round(audio, 2), "elapsed", round(time.monotonic()-start, 2),
                          "GPU", round(torch.cuda.max_memory_allocated()/1.e9, 2), flush=True)
        print("Complete", total, round(audio, 2), round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("speech", "teacher", "tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--per-source", type=int, default=0)
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=45602)
    run(p.parse_args())
