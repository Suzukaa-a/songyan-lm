#!/usr/bin/env python3
"""Measure coverage of training transcripts with the independent FireRed CTC and AED heads.

Usage: PYTHONPATH=src:experts/FireRedASR2S python scripts/score_training_speech.py \
    --experiment lectureTransfer --teacher experts/FireRed2 --out lectureReliability
"""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
import re
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from analyze_unified_csw import errors
from clean_and_distill_phase1 import assert_allowed_teacher_model
from songyan_omni.aed_transfer import AedGuide, aed_labels
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import read_record
from train_bilingual_transfer import AudioBatches


def from_experiment(folder):
    cfg = json.loads((folder/"config.json").read_text())
    for name in ("speech", "passages", "wild", "articles", "selected", "switch_additions"):
        cfg[name] = Path(cfg[name]) if cfg.get(name) else None
    cfg["supplements"] = [Path(p) for p in cfg.get("supplements", [])]
    return AudioBatches(Namespace(**cfg)).samples


def compare(guide, waves, records):
    memory, lengths, mask = guide.encode(waves)
    ids = guide.model.ctc.ctc_lo(memory).argmax(-1)
    sequences = [row[:size].unique_consecutive() for row, size in zip(ids, lengths.tolist(), strict=True)]
    texts = [r["text"] for r in records]
    x, y = aed_labels(guide.tokenizer, texts, memory.device)
    logits = guide.predict(memory, mask, x).float()
    visible = y.ne(-100)
    costs = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    mean = costs.sum(1)/visible.sum(1)
    percent = (logits.argmax(-1) == y).sum(1)/visible.sum(1)
    for r, code, loss, hit in zip(records, sequences, mean.tolist(), percent.tolist(), strict=True):
        hyp = guide.tokenizer.detokenize(code[code != 0].tolist())
        ref = tokenize_for_mer(r["text"], lang=r["lang"])
        actual = tokenize_for_mer(re.sub("<[^<>]+>", "", hyp), lang=r["lang"])
        c = errors(ref, actual)
        yield [c[k] for k in ("units", "edits", "insertions", "zh_deleted", "en", "en_miss",
                               "transitions", "joined_correct")] + [round(loss, 5), round(hit, 5)]


def summary(rows):
    a = np.asarray(rows, dtype=np.float64)
    n, edit, insert, omit, en, missed, changes, joined = a.sum(0)[:8]
    return [len(rows), *np.round([100*edit/max(n, 1), 100*insert/max(n, 1), 100*omit/max(n, 1),
                                  100*missed/max(en, 1), 100*joined/max(changes, 1),
                                  np.median(a[:, -2]), 100*a[:, -1].mean()], 3).tolist()]


def sample(groups, count, seed):
    rng = random.Random(seed)
    for key, items in groups.items():
        for path, row in rng.sample(items, min(count, len(items))) if count else items:
            if (row.get("val_bucket") or row.get("is_synth") or is_blacklisted_source(row["source"])
                    or uses_qwen_asr_transcript(row)):
                raise ValueError("Expected genuine training recordings with independent captions")
            yield key, path, row


@torch.inference_mode()
def run(args):
    start = monotonic()
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_num_threads(3)
    assert_allowed_teacher_model(str(args.teacher))
    groups = from_experiment(args.experiment)
    if args.extra:
        groups = {}
        for path in args.extra:
            for row in map(json.loads, (path/"train.jsonl").open()):
                groups.setdefault(row["group"], []).append((path, row))
    items = list(sample(groups, args.per_group, 59811))
    args.out.mkdir(parents=True, exist_ok=True)
    guide = AedGuide(args.teacher, torch.device("cuda"))
    stats = defaultdict(list)
    print("Coverage columns: count, token MER, inserted, Chinese omitted, English missed,",
          "correct switch boundaries, median AED NLL, AED accuracy", flush=True)
    rng = random.Random(61509)
    rng.shuffle(items)
    with ThreadPoolExecutor(5) as pool:
        for start_row in range(0, len(items), 4096):
            chunk = sorted(items[start_row:start_row+4096], key=lambda x: x[2]["duration"])
            file = args.out/f"train_{start_row:06d}.jsonl.gz"
            if file.exists():
                with gzip.open(file) as f:
                    for (key, _, row), (group, source, uid, values) in zip(chunk, map(json.loads, f), strict=True):
                        if (key, row["source"], row["id"]) != (group, source, uid):
                            raise ValueError("Scores and training order disagree")
                        stats[group].append(values)
                continue
            part = file.with_suffix(".partial")
            with gzip.open(part, "wt", compresslevel=3) as f:
                for i in range(0, len(chunk), args.batch):
                    sub = chunk[i:i+args.batch]
                    waves = list(pool.map(lambda v: read_record(v[1], v[2]), sub))
                    scores = compare(guide, waves, [r for _, _, r in sub])
                    for (key, _, r), values in zip(sub, scores, strict=True):
                        if not np.all(np.isfinite(values)):
                            raise ValueError("Nonfinite reference score")
                        print(json.dumps([key, r["source"], r["id"], values], separators=(",", ":")), file=f)
                        stats[key].append(values)
                    if start_row == 0 and i in (0, args.batch*12):
                        print("Speech", i+len(sub), "peak", round(torch.cuda.max_memory_allocated()/2**30, 2),
                              "elapsed", round(monotonic()-start), flush=True)
            part.replace(file)
            print("Checked", start_row+len(chunk), "of", len(items), "peak",
                  round(torch.cuda.max_memory_allocated()/2**30, 2), "elapsed", round(monotonic()-start), flush=True)
            if not start_row:
                for k, values in sorted(stats.items()):
                    print("Initial", k, summary(values), flush=True)
    for k, values in sorted(stats.items()):
        print("Coverage", k, summary(values), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("experiment", "teacher", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--extra", nargs="+", type=Path)
    p.add_argument("--per-group", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    run(p.parse_args())
