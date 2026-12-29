#!/usr/bin/env python3
"""Continue next-token training for both ASR and standalone typing in mobile arithmetic.

Usage: python scripts/train_shared_text.py --keyboard pool --initial alignedM/step_001600.pt \
    --data paired --typing sharedText22 --out fluencyM22 --preflight
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from train_homophone_pairs import checkpoint, keyboard, restore
from train_prompt_ranking import likelihood
from songyan_omni.ctc_ranking import shared_updates
from songyan_omni.tokenizer import BOS_ID
from songyan_omni.train_utils import cosine_warmup_lr_scale

# Bare keyboard candidates are scored from BOS even when the search was
# constrained by a spelling. Key prompts supervise the separate prompted API.
CYCLE = ("text", "bare", "keys", "text", "speech", "text",
         "switch", "keys", "bare", "text", "keys", "speech")
SOURCES = {
    "text": ("cmn", "en", "yue", "slang"),
    "switch": ("csw",),
    "bare": ("full_pinyin", "flypy", "mix_keys", "long_keys"),
    "keys": ("full_pinyin", "flypy", "mix_keys", "long_keys", "py", "jp"),
    "speech": ("speech_cmn", "speech_csw", "speech_regional_cmn", "speech_yue", "speech_en"),
}


def reserved(index, ids):
    # Layouts for the same answer must stay in the same partition. This is
    # an internal training diagnostic, separate from the held-out benchmarks.
    mask = np.empty(len(index), dtype=bool)
    for i in range(0, len(index), 250000):
        a, n, first, _ = index[i:i+250000].T.astype(np.int64)
        h = n-first
        for offset in (a+first, a+(n+first)//2, a+n-2):
            h = (h*1000003 + ids[offset]) % 2147483647
        mask[i:i+len(a)] = h % 128 == 3
    return mask


class Corpus:
    def __init__(self, path, typing):
        with np.load(path/"replay.npz") as f:
            self.ids, self.index = f["ids"], f["table"]
            self.names = f["groups"].tolist()
        if typing:
            info = json.loads((typing/"typing.json").read_text())
            table = np.memmap(typing/"index.u32", mode="r", dtype="<u4").reshape(-1, 4)
            words = np.memmap(typing/"ids.u16", mode="r", dtype="<u2")
            # Keep only speech from replay. Reusing both copies of text would
            # upweight part of the original corpus by accident.
            speech = np.isin(self.index[:, 3], [self.names.index(x) for x in SOURCES["speech"]])
            right = self.index[speech].copy()
            right[:, 0] += len(words)
            mapping = [self.names.index(x) for x in sorted(info["groups"], key=info["groups"].get)]
            self.index = np.concatenate((table, right))
            self.index[:len(table), 3] = np.take(mapping, table[:, 3])
            self.ids = np.concatenate((words, self.ids))
        self.seen = Counter()
        self.tokens = Counter()
        held = reserved(self.index, self.ids)
        self.bins, self.valid = {}, {}
        a, length, first, group = self.index.T
        for mode, labels in SOURCES.items():
            rows = np.flatnonzero(np.isin(group, [self.names.index(x) for x in labels]))
            split = held[rows]
            view = rows[split]
            self.valid[mode] = view
            rows = rows[~split]
            widths = length[rows]-first[rows] if mode == "bare" else length[rows]-1
            groups = np.searchsorted([8, 16, 24, 32, 48, 64, 96, 128, 192], widths)
            bins = []
            for label in np.unique(groups):
                take = groups == label
                bins.append((rows[take], int(widths[take].max()), int(widths[take].sum())))
            mass = np.asarray([n for _, _, n in bins], dtype=np.float64)
            self.bins[mode] = bins, mass/mass.sum()
            print("Corpus", mode, len(rows), "diagnostic", len(view), "tokens", int(mass.sum()), flush=True)

    def rows(self, mode, positions, *, observe=False):
        items = []
        for a, n, first, g in self.index[positions].tolist():
            tokens = self.ids[a:a+n]
            if mode == "bare":
                tokens = [BOS_ID, *tokens[first:].tolist()]
                first = 1
            if observe:
                self.seen[self.names[g]] += 1
                self.tokens[mode] += len(tokens)-first
            items.append((tokens, first))
        return items

    def sample(self, step, budget, seed):
        mode = CYCLE[(step-1) % len(CYCLE)]
        rng = np.random.default_rng([seed, step])
        bins, prob = self.bins[mode]
        candidates, width, _ = bins[rng.choice(len(bins), p=prob)]
        indices = rng.choice(candidates, max(1, budget//width))
        return self.rows(mode, indices, observe=True)


@torch.no_grad()
def validate(model, corpus, device, step, budget):
    rng = np.random.default_rng(8570)
    report = {}
    for mode, view in corpus.valid.items():
        indices = rng.choice(view, min(len(view), 512), replace=False)
        items = sorted(corpus.rows(mode, indices), key=lambda row:len(row[0]))
        nll = torch.zeros((), device=device)
        count = 0
        while items:
            n = max(1, budget // len(items[-1][0]))
            with torch.autocast("cuda", torch.bfloat16):
                values = likelihood(model, items[-n:], device)[0]
            nll -= values.sum()
            count += values.numel()
            del items[-n:]
        report[mode] = (nll/count).item()
    print("Reserved CE", step, {k:round(v, 5) for k,v in report.items()}, flush=True)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = keyboard(args.keyboard, args.initial).float().eval().to(device)
    updates = shared_updates(model, args.rank, mobile=True).to(device)
    params = dict(updates.named_parameters())
    print("QAT", updates.spec["quantization"], "rank", args.rank, "training", updates.n, flush=True)
    corpus = Corpus(args.data, args.typing)
    opt = torch.optim.AdamW(params.values(), lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()
              if k not in {"preflight", "out", "resume", "until", "save_every"}}
    config.update(decoder=model.spec["decoder"], adapter=updates.spec, cycle=list(CYCLE))
    first = restore(args.resume, config, params, opt) if args.resume else 0
    last = min(args.steps, first+args.until) if args.until else args.steps
    if args.preflight:
        last = min(last, first+len(CYCLE))
    else:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.out == args.resume.parent))
        (args.out/"config.json").write_text(json.dumps(config, indent=2))
    validate(model, corpus, device, first, args.tokens)
    start = monotonic()
    report = torch.zeros(3, device=device)
    previous = first
    for step in range(first+1, last+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .12)
        batch = corpus.sample(step, args.tokens, args.seed)
        with torch.autocast("cuda", torch.bfloat16):
            logp, penalty, _, _ = likelihood(model, batch, device)
            loss = penalty.mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        report += torch.stack((-logp.detach().mean(), loss.detach(), grad.detach()))
        if step in (first+1, last) or step % 100 == 0:
            stats = [round(x, 5) for x in (report/(step-previous)).tolist()]
            print("Text", step, "ce loss grad", stats, "seconds", round(monotonic()-start, 1),
                  "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            previous = step
            report.zero_()
        if step in (first+len(CYCLE), last) or step % args.save_every == 0:
            print("Actual", step, dict(corpus.seen), "target tokens", dict(corpus.tokens), flush=True)
        if not args.preflight and (step in (250, last) or step % args.save_every == 0):
            checkpoint(args.out, step, config, params, opt)
            validate(model, corpus, device, step, args.tokens)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("keyboard", "initial", "data", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--typing", type=Path)
    parser.add_argument("--resume", type=Path)
    for name, default in (("tokens",6144), ("steps",16000), ("save-every",1600), ("until",0),
                          ("warmup",500), ("rank",32), ("seed",5207)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=.00035)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if min(args.rank, args.steps, args.tokens, args.save_every) < 1:
        parser.error("Use positive token, step, rank and checkpoint settings")
    train(args)
