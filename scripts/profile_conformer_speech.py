#!/usr/bin/env python3
"""Measure the cost of acoustic layer and channel removal with a fixed speech decoder.

Usage: python scripts/profile_conformer_speech.py --model experts/cohere2nano \
    --books approvedBooks --out depthPlan --parliament vp --data sourceDev
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.compact_conformer import SpeechMoments, narrow_layers, selected_layers
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.unified_batches import read_record
from train_speech_bridge import REVISION, TranscriptionGuide


def approved_audio(path):
    with (path/"train.jsonl").open() as rows:
        for line in rows:
            r = json.loads(line)
            if (r["source"] not in {"openslr/librispeech_asr:train.100", "openslr/librispeech_asr:train.360"}
                    or r["group"] != "book_en" or r["is_csw"] or r["lang"] != "en"):
                raise ValueError("Expected the isolated English audiobook training set")
            if 3. <= r["duration"] <= 34.:
                yield r


def calibration(guide, args):
    rng = random.Random(args.seed)
    by_length = defaultdict(list)
    for row in approved_audio(args.books):
        by_length[int(row["duration"] >= 15) + int(row["duration"] >= 22)].append(row)
    selected = [r for i in (0, 1, 2) for r in rng.sample(by_length[i], args.batches*args.batch//3)]
    print("Acoustic calibration", len(selected), "hours", round(sum(r["duration"] for r in selected)/3600, 3),
          "speakers", len({r["id"].split("-")[0] for r in selected}),
          "sources", dict(Counter(r["source"] for r in selected)), flush=True)
    selected.sort(key=lambda r: r["duration"])
    batches = []
    with ThreadPoolExecutor(4) as jobs:
        for start in range(0, len(selected), args.batch):
            rows = selected[start:start+args.batch]
            waves = list(jobs.map(lambda r: read_record(args.books, r), rows))
            strings = [r["text"].strip().lower().capitalize() for r in rows]
            data = guide.inputs(waves, strings)
            target = guide.net.model.encoder(data.input_features, attention_mask=data.attention_mask)
            batches.append((data, target.last_hidden_state, target.attention_mask.bool()))
    return batches


def cost(guide, batches):
    stats = []
    for data, target, valid in batches:
        memory = guide.net.model.encoder(data.input_features, attention_mask=data.attention_mask)
        frames = memory.last_hidden_state[valid].float()
        ref = target[valid].float()
        distance = 1. - F.cosine_similarity(frames, ref, dim=-1).mean()
        mask = data.labels.ne(-100)
        scores = guide.read(memory, data)[mask]
        ce = F.cross_entropy(scores.float(), data.labels[mask])
        stats.append(torch.stack([ce, distance]))
    ce, distance = torch.stack(stats).mean(dim=0).tolist()
    return ce + distance, ce, distance


def measure_depth(guide, batches, depth):
    encoder = guide.net.model.encoder
    # Keep transcripts and clip lengths fixed for every proposed deletion.
    chosen = list(range(len(encoder.layers)))
    order = []
    while len(chosen) > depth:
        scores = {}
        for i in chosen:
            keep = [j for j in chosen if j != i]
            with selected_layers(encoder, keep):
                scores[i] = cost(guide, batches)
        drop = min(chosen, key=lambda j: scores[j][0])
        chosen.remove(drop)
        print("Acoustic depth", len(chosen), "removed", drop,
              "cost", np.round(scores[drop], 5).tolist(), "worst", round(max(row[0] for row in scores.values()), 4),
              flush=True)
        order.append(dict(layer=drop, scores=scores))
    return order


def capture(encoder, batches):
    tracker = SpeechMoments(encoder.layers)
    try:
        for data, _, mask in batches:
            tracker.select(mask)
            encoder(data.input_features, attention_mask=data.attention_mask)
    finally:
        tracker.close()
    print("Acoustic observations", tracker.frames, flush=True)
    return tracker.moments


@contextmanager
def compact(encoder, width, moments, ridge):
    if width == encoder.config.intermediate_size:
        yield
        return
    original = encoder.layers
    encoder.layers = deepcopy(original)
    try:
        narrow_layers(encoder, moments, width, ridge)
        yield
    finally:
        encoder.layers = original


def development(args):
    from validate_source_speech import readings
    from validate_parliament_speech import examples

    # Do not open development audio until calibration decisions have been written.
    pairs = list(readings(args.data, limit=args.limit))
    buckets = defaultdict(list)
    for (w, t, lang, label), speaker in examples(args.parliament):
        key = label + ("_22" if len(w) >= 22*16000 else "_15")
        buckets[key].append(((w, t, lang, key), speaker))
    for key in sorted(buckets):
        chunk = buckets[key]
        rng = random.Random(129012)
        rng.shuffle(chunk)
        pairs.extend(chunk[:args.limit])
    return sorted(pairs, key=lambda v: -len(v[0][0]))


def evaluate(guide, observations, batch):
    errors = defaultdict(list)
    for i in range(0, len(observations), batch):
        items = observations[i:i+batch]
        query = guide.inputs([v[0][0] for v in items])
        memory = guide.net.model.encoder(query.input_features, attention_mask=query.attention_mask)
        answers = guide.decode(memory, query)
        for ((w, text, language, key), speaker), hyp in zip(items, answers, strict=True):
            rate = 100 * compute_normalized_mer(text, hyp, lang=language, yue_semantic_parity=False)
            errors[key].append(rate)
    return {k: np.asarray(v) for k, v in errors.items()}


def show(tag, errors, base):
    means = {}
    for k, x in sorted(errors.items()):
        means[k] = [len(x), round(x.mean(), 4), round((x-base[k]).mean(), 4)]
    print("Acoustic validation", tag, means, flush=True)


@torch.inference_mode()
def run(args):
    started = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.33)
    torch.set_float32_matmul_precision("high")
    guide = TranscriptionGuide(args.model)
    encoder = guide.net.model.encoder
    full = len(encoder.layers)
    inner = encoder.config.intermediate_size
    if not 0 < args.depth <= full or any(w < 1 or w > inner for w in args.width):
        raise ValueError("Check the depth and channel counts against the source encoder")
    print("Acoustic source", REVISION, full, encoder.config.hidden_size, inner,
          sum(p.numel() for p in encoder.parameters()), torch.cuda.mem_get_info(), flush=True)
    batches = calibration(guide, args)
    representative = [batches[i] for i in range(0, len(batches), args.stride)]
    baseline = cost(guide, representative)
    print("Acoustic base", baseline, flush=True)
    if args.plan:
        plan = json.loads(args.plan.read_text())
        order = plan["order"]
        if plan["revision"] != REVISION or len(order) < full - args.depth:
            raise ValueError("Incompatible speech depth plan")
    else:
        order = measure_depth(guide, representative, args.depth)
    kept = [i for i in range(full) if i not in {x["layer"] for x in order[:full-args.depth]}]
    plan = dict(revision=REVISION, seed=args.seed, batch=args.batch, batches=args.batches,
                stride=args.stride, base=baseline, depth=args.depth, retained=kept, order=order,
                widths=args.width, ridge=args.ridge)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"plan.json").write_text(json.dumps(plan, allow_nan=False, indent=2))
    dev = development(args)
    scores = {}
    base = evaluate(guide, dev, args.batch)
    scores["original"] = base
    show("original", base, base)
    depths = sorted({args.depth, full, (full+args.depth)//2}, reverse=True)
    for depth in depths:
        indices = [i for i in range(full) if i not in {x["layer"] for x in order[:full-depth]}]
        with selected_layers(encoder, indices):
            widths = [inner] if depth not in (full, args.depth) else list(dict.fromkeys([inner, *args.width]))
            moments = capture(encoder, batches) if len(widths)>1 else None
            for width in widths:
                if depth == full and width == inner:
                    continue
                tag = f"{depth}x{width}"
                with compact(encoder, width, moments, args.ridge):
                    print("Acoustic candidate", tag, sum(p.numel() for p in encoder.parameters()),
                          "cost", np.round(cost(guide, representative), 5).tolist(), flush=True)
                    scores[tag] = evaluate(guide, dev, args.batch)
                    show(tag, scores[tag], base)
                print("Acoustic elapsed", round(monotonic()-started, 2), "peak GiB",
                      round(torch.cuda.max_memory_allocated()/2**30, 3), flush=True)
            del moments
    np.savez(args.out/"dev.npz", **{key+"_"+k: v for key, groups in scores.items() for k,v in groups.items()})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("model", "books", "out", "data", "parliament"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--batches", type=int, default=12)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--width", type=int, nargs="*", default=[1536, 1024])
    p.add_argument("--depth", type=int, default=18)
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--ridge", type=float, default=.035)
    p.add_argument("--seed", type=int, default=84137)
    run(p.parse_args())

