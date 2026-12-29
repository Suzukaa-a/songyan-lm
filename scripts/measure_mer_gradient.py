#!/usr/bin/env python3
"""Compare Monte Carlo MER gradient variance at identical frozen training logits.

Usage: python scripts/measure_mer_gradient.py --pool pool --acoustic sense_small \
    --base turnRouted/step_001400.pt --articles readArticles --conversation realDialogue
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import random
from time import monotonic

import torch

from songyan_omni.routed_acoustic import acoustic_forward, local_risk, paired_risk, path_costs, replacement_costs
from songyan_omni.unified_batches import read_record
from train_speech_mode import load_trunk


def records(args):
    rng = random.Random(args.seed)
    for source in ([args.speech] if args.speech else [args.conversation, args.articles]):
        examples = defaultdict(list)
        with (source/"train.jsonl").open() as f:
            for row in map(json.loads, f):
                if (source == args.speech and row["group"] in ("cmn", "book_en", "csw")
                        and 18 <= row["duration"] <= 32 and not row.get("is_synth")):
                    examples["recorded_"+row["group"]].append(row)
                elif source == args.conversation and row["is_csw"] and row["duration"] > 4:
                    examples["mixed"].append(row)
                elif (source == args.articles and row["group"].startswith("narrated_")
                      and row["duration"] >= 22):
                    examples[row["group"]].append(row)
        for group in sorted(examples):
            batch = rng.sample(examples[group], args.batch)
            yield group, [read_record(source, r) for r in batch], [r["text"] for r in batch]


def compare(scores, ids, lengths, pieces, texts, args):
    width = scores.size(1)
    valid = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    values = (scores.float()/1.25).requires_grad_()
    weights = values.detach().softmax(-1).flatten(0, 1)
    start = monotonic()
    draws = []
    for _ in range(args.samples):
        choice = torch.multinomial(weights, 12, replacement=True).view(*scores.shape[:2], 12)
        paths = ids.gather(-1, choice).transpose(1, 2).tolist()
        draws.append((choice, paths))
    print("Draws", len(draws), list(lengths), "seconds", round(monotonic()-start, 3))
    reference = None
    for window in [0]+args.windows:
        start = monotonic()
        gradients, counts = [], []
        for choice, paths in draws:
            selected = values.log_softmax(-1).gather(-1, choice)
            if not window:
                costs = scores.new_tensor(path_costs(paths, lengths, texts, pieces))
                risk = paired_risk((selected*valid[..., None]).sum(1), costs)
            else:
                endpoints, changes = replacement_costs(paths, lengths, texts, pieces, window, width)
                costs = scores.new_tensor(endpoints)
                risk = local_risk(selected, valid, costs, scores.new_tensor(changes), window)
            counts.append(costs)
            gradients.append(torch.autograd.grad(risk, values)[0])
        elapsed = monotonic()-start
        counts = torch.stack(counts)
        grad = torch.stack(gradients).flatten(2)
        noise = grad.var(dim=0).sum(-1)
        if not window:
            reference, base, seconds = counts, noise, elapsed
        else:
            torch.testing.assert_close(counts, reference)
        relative = (noise.sum()/base.sum()).item()
        return_values = (window, round(relative, 4), round(elapsed/seconds, 2),
                         round(relative*elapsed/seconds, 3), round(elapsed/args.samples, 4),
                         int((noise < base).sum()), len(texts))
        print("Estimator", *return_values, flush=True)


def measure(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.038)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    try:
        with trunk.attach(draft.speech.encoder) as routes:
            for name, waves, texts in records(args):
                routes.clear()
                print("Training speech", name, len(waves), round(sum(map(len, waves))/16000, 1), flush=True)
                with torch.no_grad():
                    z, sizes, _, _ = acoustic_forward(draft, waves)
                    scores, ids = z.topk(12, dim=-1)
                    del z
                compare(scores.float().cpu(), ids.cpu(), list(map(int, sizes)), draft.speech.pieces, texts, args)
    finally:
        draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for field in ("pool", "acoustic", "base", "articles", "conversation"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--speech", type=Path, help="Measure complete long recordings in the human training set")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--windows", type=int, nargs="+", default=[96, 48, 24])
    p.add_argument("--seed", type=int, default=971)
    measure(p.parse_args())
