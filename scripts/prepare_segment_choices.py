#!/usr/bin/env python3
"""Collect reference edit costs and FireRed likelihoods for the same competing speech spans.

Usage: PYTHONPATH=src python scripts/prepare_segment_choices.py --speech DIR --teacher DIR \
  --tokenizer FILE --acoustic DIR --out DIR --batches 20
"""
import argparse
from collections import Counter, deque
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from clean_and_distill_phase1 import assert_allowed_teacher_model
from eval_ctc_teacher import rescore
from prepare_ctc_ranking import prepare_worker
import prepare_ctc_ranking
from songyan_omni.cross_tokenizer import FireRedTeacher
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.segment_choices import spans, sparse_frames
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream, bucket


def search(item):
    ids, values, text = item
    return list(spans(prepare_ctc_ranking.vocab, sparse_frames(ids, values), text=text))


def collect(teacher, pending, meta, binary, counts, wins):
    waves, keys, hidden, task = pending.popleft()
    selected = [(w, k, h, group) for w, k, h, group in zip(waves, keys, hidden, task.get(timeout=90), strict=True)
                if group]
    if not selected:
        return
    groups = [[[(word, q["score"], sentence) for word, sentence, q in row]
               for _, row in group] for _, _, _, group in selected]
    scored = rescore(teacher, [w for w, _, _, _ in selected], groups, 48)
    for (_, key, states, original), result in zip(selected, scored, strict=True):
        for (indices, options), scores in zip(original, result, strict=True):
            items = []
            for (_, _, q), r in zip(options, scores, strict=True):
                q["teacher"] = round(r["lm"]-scores[0]["lm"], 5)
                items.append(q)
            start = binary.tell()//1024
            states[indices].tofile(binary)
            print(json.dumps([key, start, len(indices), items], separators=(",", ":")), file=meta)
            counts[key] += 1
            wins[key] += items[0]["cost"] > 0


@torch.inference_mode()
def extract(args, corpus, pool):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    teacher = FireRedTeacher(args.teacher, tok, torch.device("cuda"))
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    counts, wins, pending = Counter(), Counter(), deque()
    start = time.monotonic()
    hours = 0.
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out/"groups.jsonl").open("w") as meta, (args.out/"states.f16").open("wb") as data:
        for step in range(1, args.batches+1):
            waves, refs, _, _ = corpus.batch()
            keys = [bucket(r[0]) for r in corpus.current_records]
            hours += sum(map(len, waves))/57600000
            h, _, sizes, _ = speech.encode(waves)
            logits = speech.logits(h)
            top, local = logits[:, :, 1:].topk(8, dim=-1)
            ids = speech.ids[local+1].cpu().numpy().astype(np.uint16)
            scores = (torch.cat((logits[:, :, :1], top), -1)-top[:, :, :1]).half().cpu().numpy()
            del logits
            items = [(ids[i, :n], scores[i, :n], r) for i, (n, r) in enumerate(zip(sizes, refs, strict=True))]
            pending.append((waves, keys, h.half().cpu().numpy(), pool.map_async(search, items, 4)))
            if len(pending) > 5:
                collect(teacher, pending, meta, data, counts, wins)
            if step == args.batches:
                while pending:
                    collect(teacher, pending, meta, data, counts, wins)
            if step in (10, 32, args.batches) or not step % 100:
                data.flush()
                meta.flush()
                print(json.dumps(dict(batch=step, seconds=round(time.monotonic()-start, 2),
                                     groups=sum(counts.values()), corrections=sum(wins.values()),
                                     hours=round(hours, 2), storage_mb=round(data.tell()/1.e6, 1),
                                     by_language=counts, sampling=corpus.counts,
                                     peak_gb=round(torch.cuda.max_memory_allocated()/1.e9, 2))), flush=True)
    print("Sources", dict(corpus.sources))
    print("Corrections", dict(wins))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("speech", "acoustic", "tokenizer", "teacher", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batches", type=int, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--processes", type=int, default=5)
    p.add_argument("--seed", type=int, default=96492)
    args = p.parse_args()
    assert_allowed_teacher_model(str(args.teacher))
    with mp.get_context("fork").Pool(args.processes, prepare_worker, (args.tokenizer,)) as pool:
        corpus = SpeechStream(args.speech, args.batch, seed=args.seed, workers=4, silence=0.,
                              concat=.08, hotwords=0., limit_seconds=20., dense_csw=.4,
                              speech_shares=dict(cmn=23, csw=31, en=24, regional_cmn=8, yue=14))
        try:
            extract(args, corpus, pool)
        finally:
            corpus.close()
