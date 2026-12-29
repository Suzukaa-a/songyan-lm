#!/usr/bin/env python3
"""Teach the shared MoE to compare mobile spelling paths given the observed keys.

Usage: PYTHONPATH=src python scripts/train_prompt_ranking.py --keyboard pool \
    --initial alignedM/step_001600.pt --data paired --keys keyBeam22 --out promptKeys --preflight
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from prepare_key_ranking import key_row, replay_rows
from train_homophone_pairs import checkpoint, keyboard, restore
from songyan_omni.ctc_ranking import list_loss, prefix_pruning_loss, shared_updates
from songyan_omni.tokenizer import BOS_ID
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import collate_text


def observed_prompts(table, ids, layouts, tok):
    # A correction cannot be reconstructed from its answer. Only join a
    # labelled path set to an unambiguous observation from the same corpus.
    prompts = {}
    for index in np.concatenate(list(layouts.values())):
        offset, length, first, _ = map(int, table[index])
        seq = ids[offset:offset+length].tolist()
        parsed = key_row(seq, first, tok, extended=True)
        if parsed:
            layout, _, label = parsed
            key = layout, label
            prompt = seq[:first]
            prompts[key] = prompt if prompts.get(key, prompt) == prompt else None
    return prompts


def path_batch(items, rng, limit, conditioned):
    rows, groups, priors, errors, shifts = [], [], [], [], []
    for prompt, paths in items:
        if len(paths) > limit:
            paths = [*paths[:2], *(paths[i] for i in rng.choice(len(paths)-2, limit-2, replace=False)+2)]
        prefix = prompt if conditioned else [BOS_ID]
        groups.append(paths)
        for i, (tokens, prior) in enumerate(paths):
            rows.append((prefix + tokens[1:], len(prefix)))
            shifts.append(len(prefix)-1)
            errors.append(int(i != 0))
            priors.append(prior)
    return rows, groups, priors, errors, shifts


class Prompts:
    def __init__(self, data, keys, tok):
        table, pieces, layout = replay_rows(data/"replay.npz")
        self.table, self.ids = table, pieces
        with np.load(data/"replay.npz") as source:
            self.names = source["groups"].tolist()
        prompts = observed_prompts(table, pieces, layout, tok)
        self.seen = Counter()
        self.sampled = Counter()
        self.buckets = {}
        letters = tok.unicode_char_to_id
        with (keys/"groups.jsonl").open() as f:
            for layout, cost, choices in map(json.loads, f):
                prompt = prompts.get((layout, choices[0][0]))
                if prompt is None:
                    continue
                paths = [([BOS_ID, *(letters[ch] for ch in text)], prior) for text, prior in choices]
                self.buckets.setdefault((layout, bool(cost)), []).append((prompt, paths))
        print("Matched prompts", {k:len(v) for k,v in self.buckets.items()}, flush=True)
        # Use the same length quantile in all four layout/edit strata. Every
        # step sees clean input as well as errors, without paying for long
        # padded inputs on every short utterance.
        for key, samples in self.buckets.items():
            samples.sort(key=lambda x:len(x[0])+len(x[1][0][0]))
        speech = [i for i,name in enumerate(self.names) if name.startswith("speech_")]
        talk = np.isin(table[:, 3], speech)
        text = np.flatnonzero(~talk)
        self.speech = np.flatnonzero(talk)
        self.written = np.array_split(text[np.argsort(table[text,1])], 16)

    def draw(self, rng, batch):
        bucket = int(rng.integers(12))
        items = []
        for key, examples in self.buckets.items():
            start, end = len(examples)*bucket//12, len(examples)*(bucket+1)//12
            items.extend(examples[i] for i in rng.integers(start, end, batch//len(self.buckets)))
            self.sampled[key] += batch//len(self.buckets)
        return items

    def replay(self, rng, count):
        n = int(.4*count)
        rows = []
        indices = np.concatenate([rng.choice(self.speech, n),
                                  rng.choice(self.written[rng.integers(len(self.written))], count-n)])
        for offset, length, start, group in self.table[indices].tolist():
            self.seen[self.names[group]] += 1
            rows.append((self.ids[offset:offset+length], start))
        return rows


def likelihood(model, rows, device):
    ids, pos, targets = collate_text(rows, device)
    hidden = model.net(ids, valid=ids.ne(0), return_logits=False)["hidden"]
    logits = model.logits(hidden.flatten(0, 1).index_select(0, pos))
    normalizer = logits.logsumexp(-1)
    logps = logits.gather(1, targets[:, None]).squeeze(1) - normalizer
    return logps, .03*normalizer.square()-logps, pos, ids.size(1)


def objective(model, batch, device):
    rows, groups, priors, errors, shifts = batch
    logps, nll, pos, width = likelihood(model, rows, device)
    seq = pos // width
    positive = (torch.as_tensor(errors, device=device)[seq] == 0).float()
    ce = (nll*positive).sum()/positive.sum()
    rank = list_loss(logps, seq, list(map(len, groups)), priors, errors, .6, 5., risk=.35)
    # Pruning happens on Han depth, independent of the length of each key prefix.
    offset = torch.as_tensor(shifts, device=device)[seq]
    prune = prefix_pruning_loss(logps, pos-offset, width, groups)
    return .38*ce + .42*rank + .20*prune, torch.stack((ce, rank, prune)).detach()


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = keyboard(args.keyboard, args.initial).float().eval().to(device)
    updates = shared_updates(model, args.rank, mobile=True).to(device)
    params = dict(updates.named_parameters())
    print("Shared projections", len(updates.paths), updates.n, "W8A8, Q8G32 cache", flush=True)
    data = Prompts(args.data, args.keys, model.tok)
    opt = torch.optim.AdamW(params.values(), lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()
              if k not in {"preflight","out","resume","until","save_every"}}
    config.update(decoder=model.spec["decoder"], adapter=updates.spec)
    first = restore(args.resume, config, params, opt) if args.resume else 0
    last = min(args.steps, first+args.until) if args.until else args.steps
    if args.preflight:
        last = min(last, first+12)
    else:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.out == args.resume.parent))
        (args.out/"config.json").write_text(json.dumps(config, indent=2))
    start = monotonic()
    report = torch.zeros(5, device=device)
    previous = first
    for step in range(first+1, last+1):
        rng = np.random.default_rng([args.seed, step])
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .12)
        batch = path_batch(data.draw(rng, args.batch), rng, args.limit, step % 4 != 0)
        with torch.autocast("cuda", torch.bfloat16):
            loss, values = objective(model, batch, device)
        loss.backward()
        with torch.autocast("cuda", torch.bfloat16):
            replay = likelihood(model, data.replay(rng, args.replay), device)[1].mean()
        (.55*replay).backward()
        grad = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        report[:3] += values
        report[3] += replay.detach()
        report[4] += grad.detach()
        if step in (first+1, last) or step % 100 == 0:
            stats = [round(v, 5) for v in (report/(step-previous)).tolist()]
            print("Prompt", step, "ce, rank, prune, replay, grad", stats, "seconds", round(monotonic()-start, 2),
                  "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            report.zero_()
            previous = step
        if step in (first+12,last) or step % 800 == 0:
            print("Observed", step, dict(data.sampled), dict(data.seen), flush=True)
        if not args.preflight and (step in (250,last) or step % args.save_every == 0):
            checkpoint(args.out, step, config, params, opt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("keyboard","initial","data","keys","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    for name, default in (("seed",1747),("steps",4000),("until",0),("rank",16),("batch",48),
                          ("limit",6),("replay",48),("warmup",180),("save-every",800)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=.00045)
    parser.add_argument("--preflight", action="store_true")
    options = parser.parse_args()
    if options.batch < 4 or options.batch % 4 or options.limit < 2 or options.replay < 4:
        parser.error("Use a multiple of four key examples, two or more paths and at least four replays")
    train(options)
