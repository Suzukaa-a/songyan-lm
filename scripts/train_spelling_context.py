#!/usr/bin/env python3
"""Train a leave-one-out character scorer on prefiltered keyboard and article text.

Usage: python scripts/train_spelling_context.py --pool smallTyping --data reviewText --out spellingContext
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.phone_context import read_keyboard
from songyan_omni.reading_choice import SpellingContext
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot


def build(pool, width, depth):
    tokenizer = SongyanUnifiedTokenizer.load(pool/"tokenizer.json")
    mapping = sorted((c, w) for c, w in tokenizer.unicode_char_to_id.items() if "一" <= c <= "鿿")
    chars, ids = zip(*mapping)
    embedding, cfg, step = read_keyboard(pool/"keyboard.pt")
    print("Keyboard", step, cfg["d_model"], cfg["n_layers"], cfg["vocab_size"], len(ids), flush=True)
    model = SpellingContext(embedding, torch.tensor(ids), width, depth)
    model.spec["keyboard_step"] = step
    return model, chars, ids


def confusions(chars):
    from collections import defaultdict
    from pypinyin import lazy_pinyin

    by_sound = defaultdict(list)
    for i, c in enumerate(chars, 1):
        by_sound[lazy_pinyin(c)[0]].append(i)
    table = np.zeros((len(chars)+1, max(map(len, by_sound.values()))), np.int32)
    for group in by_sound.values():
        table[group, :len(group)] = group
    return torch.from_numpy(table)


class TextWindows:
    def __init__(self, root, ids, device):
        self.seen = Counter()
        self.corpora = {}
        lut = np.zeros(65536, np.int16)
        lut[list(ids)] = np.arange(1, len(ids)+1)
        for source in ("article", "keyboard"):
            info = json.loads((root/(source+".json")).read_text())
            width = info["width"] if source == "article" else 24
            rows = []
            for key, stats in info["parts"].items():
                raw = np.memmap(root/(key+".u16"), mode="r", dtype="<u2").reshape(stats["segments"], info["width"])
                words = raw[:, :width]
                lengths = np.count_nonzero(words, axis=1).astype(np.int16)
                rows.append(torch.from_numpy(np.column_stack([lengths, lut[words]])).to(device))
            self.corpora[source] = torch.cat(rows)
            print("Corpus", source, self.corpora[source].shape, flush=True)

    def draw(self, step, tokens):
        source = "keyboard" if step % 3 == 0 else "article"
        data = self.corpora[source]
        batch = tokens//(data.shape[1]-1)
        self.seen[source] += batch
        part = data.index_select(0, torch.randint(len(data), (batch,), device=data.device)).long()
        return part[:, 1:], part[:, 0]


def corrupt(words, alternatives, counts):
    u = torch.rand(words.shape, device=words.device)
    index = (u*counts[words]).long()
    replacement = alternatives[words, index]
    p = torch.rand_like(u)
    return torch.where(p < .035, 0, torch.where(p < .105, replacement, words))


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    model, chars, ids = build(args.pool, args.width, args.depth)
    model.cuda()
    data = TextWindows(args.data, ids, "cuda")
    alternatives = confusions(chars).cuda()
    counts = alternatives.ne(0).sum(-1)
    schedule = dict(steps=args.steps, warmup=args.warmup, lr=args.lr)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .97), weight_decay=.02, fused=True)
    offset = origin = 0
    if args.resume or args.extend:
        state = torch.load(args.resume or args.extend, map_location="cpu", weights_only=True)
        # An extension keeps Adam moments and the sampling stream, but
        # schedules its learning rate relative to the completed first pass.
        if args.extend:
            if state["step"] != state["schedule"]["steps"] or args.steps <= state["step"]:
                raise ValueError("Extend a completed run to a later step")
            schedule["origin"] = state["step"]
        elif "origin" in state["schedule"]:
            schedule["origin"] = state["schedule"]["origin"]
        origin = schedule.get("origin", 0)
        if (state["spec"] != model.spec or (args.resume and state["schedule"] != schedule)
                or state["batch"] != args.batch
                or args.seed != state["seed"]):
            raise ValueError("Incompatible context training state")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        offset = state["step"]
        del state
    print("Context", model.spec, sum(p.numel() for p in model.parameters()), "start", offset, flush=True)
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.out == args.resume.parent))
        (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    end = offset+8 if args.preflight else args.steps
    totals = torch.zeros(4, device="cuda", dtype=torch.float64)
    started = monotonic()
    for step in range(offset+1, end+1):
        clean, lengths = data.draw(step, args.batch)
        observed = corrupt(clean, alternatives, counts)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step-origin, args.steps-origin, args.warmup)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model(observed, lengths)
            loss = F.cross_entropy(scores.flatten(0, 1), clean.flatten(), ignore_index=0)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        with torch.no_grad():
            active = clean.ne(0)
            n = active.sum()
            hit = (scores.argmax(-1).eq(clean) & active).sum()
            totals += torch.stack([loss*n, hit, n, norm*n])
        del scores
        if step in (offset+1, offset+8, end) or step % 250 == 0:
            ce, correct, count, grad = totals.tolist()
            if not np.isfinite(ce+grad):
                raise FloatingPointError("Non-finite context update")
            print("Context step", step, "ce", round(ce/count, 4), "accuracy", round(correct/count, 5),
                  "norm", round(grad/count, 3), "samples", dict(data.seen),
                  "peak", round(torch.cuda.max_memory_allocated()/2**30, 3),
                  "elapsed", round(monotonic()-started, 2), flush=True)
            totals.zero_()
        if not args.preflight and (step == end or step % args.save_every == 0):
            snapshot(args, step, model, opt, model.spec, schedule)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "data", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=32000)
    p.add_argument("--warmup", type=int, default=600)
    p.add_argument("--lr", type=float, default=.00095)
    p.add_argument("--batch", type=int, default=6144, help="Padded tokens per update")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--seed", type=int, default=871103)
    p.add_argument("--preflight", action="store_true")
    restarts = p.add_mutually_exclusive_group()
    restarts.add_argument("--resume", type=Path)
    restarts.add_argument("--extend", type=Path, help="Start a fresh cosine schedule after a completed run")
    run(p.parse_args())
