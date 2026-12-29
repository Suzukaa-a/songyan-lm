#!/usr/bin/env python3
"""Recover an English encoder after layer and channel pruning with a frozen speech decoder.

Usage: python scripts/train_compact_conformer.py --model experts/cohere2nano --books approvedBooks \
    --plan depthPlan/plan.json --data sourceDev --parliament vp --out compactDepth
"""
from argparse import ArgumentParser, Namespace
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
from torch import nn
from torch.nn import functional as F

from profile_conformer_speech import approved_audio, calibration, capture, development, evaluate, show
from train_speech_bridge import REVISION, TranscriptionGuide
from songyan_omni.attention_adaptation import AttentionAdapters
from songyan_omni.compact_conformer import narrow_layers, selected_layers
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import read_record
from songyan_omni.unified_moe import compute_ratio_gated_distill_loss


@torch.no_grad()
def compress(guide, plan, books, width):
    encoder = guide.net.model.encoder
    if plan["revision"] != REVISION or not 0 < width <= encoder.config.intermediate_size:
        raise ValueError("Invalid encoder plan or feed-forward width")
    with selected_layers(encoder, plan["retained"]):
        student = deepcopy(encoder)
    if width < encoder.config.intermediate_size:
        samples = calibration(guide, Namespace(books=books, **plan))
        narrow_layers(student, capture(student, samples), width, plan["ridge"])
    student.config.intermediate_size = width
    student.config.num_hidden_layers = len(student.layers)
    return student.eval().requires_grad_(False)


@torch.no_grad()
def recovered(guide, checkpoint, books):
    from songyan_omni.compact_conformer import fold_updates

    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    spec = state["spec"]
    plan = dict(spec["calibration"], revision=spec["revision"], retained=spec["retained"])
    encoder = compress(guide, plan, books, spec["inner"])
    fold_updates(encoder, state)
    print("Restored encoder", checkpoint, state["step"], len(encoder.layers),
          spec["inner"], "rank", spec["rank"], flush=True)
    return encoder


def adapt(student, rank):
    paths = {k for k, layer in student.named_modules()
             if isinstance(layer, nn.Linear) and k.startswith("layers.") and
             k.endswith((".q_proj", ".k_proj", ".v_proj", ".o_proj", ".gate_proj", ".up_proj", ".down_proj"))}
    return AttentionAdapters(student, rank, False, paths=paths).cuda()


@contextmanager
def substitute(guide, student):
    original = guide.net.model.encoder
    guide.net.model.encoder = student
    try:
        yield
    finally:
        guide.net.model.encoder = original


class Batches:
    def __init__(self, args):
        self.rows = defaultdict(list)
        for r in approved_audio(args.books):
            group = int(r["duration"] >= 15) + int(r["duration"] >= 22)
            self.rows[group].append((args.books, r))
        if args.speeches:
            for line in (args.speeches/"train.jsonl").read_text().splitlines():
                r = json.loads(line)
                if (r["source"], r["group"], r["lang"]) != ("facebook/voxpopuli:en/train", "parliament", "en"):
                    raise ValueError("Expected speaker-isolated English VoxPopuli training audio")
                if 3 <= r["duration"] <= 34:
                    self.rows[3].append((args.speeches, r))
        print("Training clips", {k: len(rows) for k, rows in self.rows.items()},
              "hours", round(sum(r["duration"] for rows in self.rows.values() for _, r in rows)/3600, 4),
              "languages", dict(Counter(r["lang"] for rows in self.rows.values() for _, r in rows)),
              "sources", dict(Counter(r["source"] for rows in self.rows.values() for _, r in rows)), flush=True)
        self.args = args

    def sample(self, step):
        rng = random.Random(self.args.seed + step)
        group = (0, 1, 2, 1, 0)[(step-1) % 5]
        if self.args.speeches and step % 25 == 0:
            group = 3
        choices = rng.sample(self.rows[group], self.args.batch)
        return choices

    def read(self, step):
        items = self.sample(step)
        waves = [read_record(root, r) for root, r in items]
        texts = [r["text"].strip().lower().capitalize() for _, r in items]
        return waves, texts, Counter(r["source"] for _, r in items)


def loss_step(student, guide, waves, texts, args):
    with torch.no_grad():
        data = guide.inputs(waves, texts)
        target = guide.net.model.encoder(data.input_features, attention_mask=data.attention_mask)
        frames = target.attention_mask.bool()
        truth = data.labels != -100
        labels = data.labels[truth]
        teacher = guide.read(target, data)[truth] if args.decoder_weight else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = student(data.input_features, attention_mask=data.attention_mask)
        distance = 1. - F.cosine_similarity(pred.last_hidden_state[frames].float(),
                                            target.last_hidden_state[frames].float(), dim=-1).mean()
        if teacher is not None:
            scores = guide.read(pred, data)[truth]
            blend, ce, kl, trust = compute_ratio_gated_distill_loss(
                scores, teacher, labels, temperature=1.4, kl_max_weight=.8)
            ref = F.cross_entropy(teacher.float(), labels)
        else:
            blend = ce = kl = trust = ref = distance.new_zeros(())
        loss = args.align_weight * distance + args.decoder_weight * blend
    return loss, dict(distance=distance, ce=ce, reference=ref, kl=kl, trust=trust)


def snapshot(args, step, adapter, optimizer, spec, schedule):
    path = args.out / f"step_{step:06d}.pt"
    torch.save(dict(step=step, spec=spec, model=adapter.state_dict(), optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(), schedule=schedule,
                    seed=args.seed, batch=args.batch), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print("Saved", path, path.stat().st_size, flush=True)


@torch.no_grad()
def validate(student, guide, dev, args, step, reference):
    with substitute(guide, student), torch.autocast("cuda", dtype=torch.bfloat16):
        current = evaluate(guide, dev, args.batch)
    show(f"step_{step:06d}", current, reference)
    np.savez(args.out / f"dev_{step:06d}.npz", **current)


def run(args):
    started = monotonic()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("until", "resume")}
    settings = json.dumps(settings, default=str, indent=2)
    config = args.out/"config.json"
    if args.resume:
        if json.loads(config.read_text()) != json.loads(settings):
            raise ValueError("Use the same training settings when resuming the acoustic run")
    else:
        with config.open("x") as f:
            f.write(settings)
    batches = Batches(args)
    plan = json.loads(args.plan.read_text())
    guide = TranscriptionGuide(args.model)
    student = compress(guide, plan, args.books, args.width)
    adapters = adapt(student, args.rank)
    optimizer = torch.optim.AdamW(adapters.parameters(), lr=args.lr, fused=True, weight_decay=.01)
    spec = dict(revision=REVISION, paths=adapters.paths, rank=args.rank, encoder_window_mode="full",
                encoder_lora_active=True, speech_text_ffn_dim=0, retained=plan["retained"],
                inner=args.width, encoder_width=student.config.hidden_size, conditioning="en",
                calibration={k: plan[k] for k in ("seed", "batch", "batches", "ridge")})
    schedule = dict(steps=args.steps, lr=args.lr, warmup=args.warmup, decoder_weight=args.decoder_weight,
                    align_weight=args.align_weight)
    start = 0
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        if state["spec"] != spec or state["schedule"] != schedule or (state["seed"],state["batch"]) != (args.seed,args.batch):
            raise ValueError("Incompatible acoustic checkpoint")
        adapters.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        start = state["step"]
        print("Resume", start, len(optimizer.state), "states", flush=True)
    print("Student", {k:v for k,v in spec.items() if k!="paths"},
          "frozen", sum(p.numel() for p in student.parameters()), "learned", adapters.n,
          "projections", len(adapters.paths), "free/total", torch.cuda.mem_get_info(), flush=True)
    end = args.until or args.steps
    if not start < end <= args.steps:
        raise ValueError("Check final and starting step")
    dev = base = None
    stats = defaultdict(list)
    counts = Counter()
    seconds = 0.
    with ThreadPoolExecutor(3) as workers:
        queue = {s: workers.submit(batches.read, s) for s in range(start+1, min(end, start+3)+1)}
        for step in range(start+1, end+1):
            waves, texts, records = queue.pop(step).result()
            if step+3 <= end:
                queue[step+3] = workers.submit(batches.read, step+3)
            counts.update(records)
            seconds += sum(map(len, waves))/16000
            lr = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, meters = loss_step(student, guide, waves, texts, args)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(adapters.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            for k, v in dict(meters, norm=norm, loss=loss).items():
                stats[k].append(v.detach())
            if step <= start+3 or step % 50 == 0 or step == end:
                means = {k: round(torch.stack(v).mean().item(), 5) for k,v in stats.items()}
                stats.clear()
                print("Step", step, means, "lr", round(lr, 7), "hours", round(seconds/3600, 3),
                      "seen", dict(counts), "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 3),
                      "elapsed", round(monotonic()-started, 2), flush=True)
            if step % args.save_every == 0 or step == end:
                snapshot(args, step, adapters, optimizer, spec, schedule)
            if step % args.validate_every == 0 or step == args.steps:
                if dev is None:
                    dev = development(args)
                    with torch.no_grad():
                        base = evaluate(guide, dev, args.batch)
                    show("original", base, base)
                    np.savez(args.out/"reference.npz", **base)
                validate(student, guide, dev, args, step, base)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("model", "plan", "books", "out", "data", "parliament"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--speeches", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--until", type=int)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--lr", type=float, default=.0006)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--align-weight", type=float, default=3.)
    parser.add_argument("--decoder-weight", type=float, default=.35)
    parser.add_argument("--seed", type=int, default=81032)
    run(parser.parse_args())
