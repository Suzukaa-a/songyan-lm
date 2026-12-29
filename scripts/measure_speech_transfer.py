#!/usr/bin/env python3
"""Compare fitted directions on disjoint training batches without updating a weight.

Usage: python scripts/measure_speech_transfer.py --pool pool --acoustic sense_small \
    --base turnRouted/step_001400.pt --speech readSpeech --articles readArticles
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import random
from time import monotonic

import torch

from songyan_omni.depth_training import shared_projections
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.unified_batches import read_record
from train_shared_speech import supervision
from train_speech_mode import load_trunk


def cohorts(args):
    rng = random.Random(args.seed)
    for source in [args.speech, args.articles]:
        pool = defaultdict(list)
        with (source / "train.jsonl").open() as f:
            for row in map(json.loads, f):
                name, seconds = row["group"], row["duration"]
                if source == args.speech:
                    if row.get("is_synth"):
                        continue
                    if name in ("book_en", "cmn", "csw") and 18 <= seconds <= 32:
                        pool["long_" + name].append(row)
                    elif name in ("en", "cmn", "csw") and 3 <= seconds < 10:
                        pool["short_" + name].append(row)
                elif name in ("narrated_cmn", "narrated_en") and 22 <= seconds <= 32:
                    pool[name].append(row)
        for key in sorted(pool):
            needed = args.groups * args.batch
            print("Training speech", key, len(pool[key]), "selected", needed, flush=True)
            yield key, source, rng.sample(pool[key], needed)


def gradient(draft, adapters, routes, graph, source, examples, batch):
    adapters.zero_grad(set_to_none=True)
    count = 0
    for start in range(0, len(examples), batch):
        part = examples[start:start + batch]
        routes.clear()
        waves = [read_record(source, r) for r in part]
        texts = [r["text"] for r in part]
        logits, sizes, _, _ = acoustic_forward(draft, waves)
        loss, valid = supervision(graph, logits, sizes, texts)
        n = round(valid.item() * len(part))
        if n:
            (loss * n).backward()
            count += n
        del logits, loss
    # At zero B the gradient for every A is zero. Keeping only B is exact here.
    return torch.cat([m.b.grad.flatten() for m in adapters.updates]).div_(count), count


def relationships(vectors, names, layers):
    # Compare two different mini-batches even along the diagonal. A self-product
    # would hide the variation between examples from the same source.
    unit = torch.nn.functional.normalize(vectors, dim=-1)
    sim = torch.einsum("aid,bjd->abij", unit, unit)
    n = vectors.size(1)
    keep = ~torch.eye(n, dtype=torch.bool)
    means = sim[:, :, keep].mean(-1)
    print("Cross gradients", layers, *names)
    for name, values in zip(names, means):
        print("Cross gradients", layers, name, *[round(x, 4) for x in values.tolist()])
    for i in range(len(names)):
        for j in range(i):
            dots = sim[i, j]
            # Disjoint delete-one-batch jackknife across the independent samples.
            estimates = [dots[mask][:, mask].sum()/((n-1)*(n-2)) -
                         dots.diagonal()[mask].sum()/((n-1)*(n-2)) for mask in keep]
            se = torch.stack(estimates).std(unbiased=False)*(n-1)**.5
            if means[i, j] < -2 * se:
                print("Opposed gradients", layers, names[i], names[j],
                      round(float(means[i, j]), 4), round(float(se), 4))


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    graph = SurfaceCTC(draft.speech.pieces)
    start = monotonic()
    try:
        with trunk.attach(draft.speech.encoder) as routes:
            changes = shared_projections(draft.speech.encoder, 24, after=10).cuda()
            split = sum(m.b.numel() for m, name in zip(changes.updates, changes.paths)
                        if name.startswith("encoders.") and int(name.split(".")[1]) < 30)
            names, gradients = [], []
            for key, source, rows in cohorts(args):
                batches = []
                total = 0
                for first in range(0, len(rows), args.batch):
                    grad, n = gradient(draft, changes, routes, graph, source, rows[first:first + args.batch],
                                       args.micro_batch)
                    batches.append(grad.cpu())
                    total += n
                group = torch.stack(batches)
                names.append(key)
                gradients.append(group)
                print("Gradient norm", key, round(group.norm(dim=1).mean().item(), 5),
                      "aligned", total, "elapsed", round(monotonic()-start, 1), flush=True)
        data = torch.stack(gradients)
        del gradients
        print("Gradient columns", data.size(-1), "first block", split)
        relationships(data, names, "all")
        relationships(data[:, :, :split], names, "early")
        relationships(data[:, :, split:], names, "late")
    finally:
        draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("pool", "acoustic", "base", "speech", "articles"):
        p.add_argument("--"+item, type=Path, required=True)
    p.add_argument("--groups", type=int, default=6)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--gpu-fraction", type=float, default=.067)
    p.add_argument("--seed", type=int, default=46314)
    run(p.parse_args())
