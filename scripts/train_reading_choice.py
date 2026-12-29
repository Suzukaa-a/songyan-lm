#!/usr/bin/env python3
"""Train a small bidirectional pinyin ranker on isolated text. Keep the keyboard frozen.

Usage: python scripts/train_reading_choice.py --pool pool --lexicon pronunciations/v9_word_py.tsv.gz \
    --articles readingTraining --speech readSpeech --dev DIR/readingDev.jsonl --out readingChoice --preflight
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.phone_context import read_keyboard
from songyan_omni.reading_choice import Alphabet, ReadingChoice
from songyan_omni.data_utils import compute_normalized_mer, to_simplified
from songyan_omni.eval_isolator import uses_qwen_asr_transcript, is_blacklisted_source


def samples(rows, alphabet, length, minimum):
    result = []
    for text in rows:
        for _, run in alphabet.runs(text):
            for begin in range(0, len(run), length):
                part = run[begin:begin+length]
                if len(part) >= minimum:
                    result.append(part)
    data = np.zeros((len(result), length), dtype=np.int16)
    for i, row in enumerate(result):
        data[i, :len(row)] = row
    return data


def bank(args, alphabet, device):
    def articles():
        for path in sorted(args.articles.glob("train-*.jsonl.gz")):
            with gzip.open(path) as inp:
                for _, line in map(json.loads, inp):
                    yield line

    def speech():
        with (args.speech/"train.jsonl").open() as inp:
            for r in map(json.loads, inp):
                if (r["group"] not in ("csw", "cmn", "regional_cmn") or r.get("val_bucket")
                        or is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r)):
                    continue
                yield r["text"]

    data = {}
    for key, rows, min_size in [("wiki", articles(), 12), ("speech", speech(), 5)]:
        x = samples(rows, alphabet, args.length, min_size)
        print("Reading bank", key, len(x), "characters", int(np.count_nonzero(x)), flush=True)
        if not len(x):
            raise ValueError("No eligible "+key+" records")
        data[key] = torch.as_tensor(x, device=device)
    return data


def batch(data, model, count):
    parts = []
    for name, n in (("wiki", count-count//4), ("speech", count//4)):
        source = data[name]
        parts.append(source[torch.randint(len(source), (n,), device=source.device)])
    clean = torch.cat(parts).long()
    # The same ranking must work for pure pinyin, a partly accepted keyboard
    # candidate and continuous ASR where several neighbours can be wrong.
    probs = torch.rand(len(clean), 1, device=clean.device)
    masking = torch.where(probs < .22, 1., torch.where(probs < .45, .6, .03))
    options = model.options[clean]
    idx = (torch.rand(clean.shape, device=clean.device)*options.ne(0).sum(-1)).long()
    substitute = options.gather(-1, idx[..., None]).squeeze(-1)
    x = torch.where(torch.rand_like(clean, dtype=torch.float) < .08, substitute, clean)
    x = torch.where(torch.rand_like(clean, dtype=torch.float) < masking, 0, x)
    return clean, x


def objective(model, clean, observed):
    logits = model(clean, observed)
    truth = model.index[clean]
    active = model.options[clean, 1].ne(0)
    per = F.cross_entropy(logits.flatten(0, 1), truth.flatten(), reduction="none").view_as(truth)
    count = active.sum().clamp_min(1)
    return (per*active).sum()/count, ((logits.argmax(-1) == truth) & active).sum()/count


def inputs(dev):
    # No references are used in candidate generation.
    with dev.open() as f:
        return [(k, lang, to_simplified(h), ref) for k, lang, h, ref in map(json.loads, f)]


def windows(texts, alphabet, length):
    for i, text in enumerate(texts):
        for start, run in alphabet.runs(text):
            if len(run) < 3:
                continue
            for at in range(0, len(run), length):
                block = run[at:at+length]
                if len(block) >= 3:
                    yield i, start+at, block


@torch.inference_mode()
def predict(model, alphabet, texts, length, device, *, phonetic=False):
    parts = sorted(windows(texts, alphabet, length), key=lambda v: len(v[2]))
    results = [[] for _ in texts]
    for i in range(0, len(parts), 128):
        subset = parts[i:i+128]
        data = torch.nn.utils.rnn.pad_sequence([torch.tensor(seq) for _, _, seq in subset], batch_first=True)
        data = data.to(device)
        scores = model(data, torch.zeros_like(data) if phonetic else data)
        original = scores.gather(-1, model.index[data].unsqueeze(-1)).squeeze(-1)
        value, choice = scores.max(-1)
        codes = model.options[data].gather(-1, choice.unsqueeze(-1)).squeeze(-1).tolist()
        gains = (value-original).tolist()
        for (n, start, run), ids, changes in zip(subset, codes, gains, strict=True):
            for j in range(len(run)):
                if ids[j] != run[j]:
                    results[n].append((start+j, alphabet.symbols[ids[j]], changes[j]))
    return results


def rerank(text, changes, threshold):
    result = list(text)
    for pos, new, gain in changes:
        if gain >= threshold:
            result[pos] = new
    return "".join(result)


@torch.inference_mode()
def assess(model, alphabet, dev, length, step, device):
    model.eval()
    readings = [to_simplified(ref) for k, _, _, ref in dev if k in ("narrated_cmn_long", "cmn")]
    chars = sum(len(x) for _, _, x in windows(readings, alphabet, length))
    pure = predict(model, alphabet, readings, length, device, phonetic=True)
    errors = sum(map(len, pure))
    print("Reading pinyin", step, chars, errors, "accuracy", round(100*(1.-errors/chars), 3), flush=True)
    proposed = predict(model, alphabet, [x[2] for x in dev], length, device)
    by_group = defaultdict(list)
    correct = Counter()
    margins = (2., 4., 6., 8.)

    def distance(ref, hyp, lang):
        return 100*compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False)

    for (group, lang, hyp, ref), changes in zip(dev, proposed, strict=True):
        baseline = distance(ref, hyp, lang)
        costs = [baseline]
        for margin in margins:
            updated = rerank(hyp, changes, margin)
            val = distance(ref, updated, lang) if updated != hyp else baseline
            if val != baseline:
                correct[margin, "better" if val < baseline else "worse"] += 1
            costs.append(val)
        by_group[group].append(costs)
    print("Reading dev", step, "thresholds", margins,
          [(correct[g, "better"], correct[g, "worse"]) for g in margins], flush=True)
    for k, v in by_group.items():
        print("Reading scores", step, k, len(v), np.mean(v, axis=0).round(3).tolist(), flush=True)
    model.train()


def save(args, model, step, opt):
    target = args.out/f"step_{step:06d}.pt"
    tmp = target.with_suffix(".partial")
    torch.save(dict(model=model.state_dict(), spec=model.spec, step=step, optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), tmp)
    tmp.replace(target)
    print("Saved", target, target.stat().st_size, flush=True)


def run(args):
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    alphabet = Alphabet.load(args.pool/"tokenizer.json", args.lexicon)
    embedding, config, step = read_keyboard(args.pool/"keyboard.pt")
    model = ReadingChoice(embedding, alphabet, args.width, args.depth).to(device)
    print("Reading frozen keyboard", step, config["vocab_size"], config["n_layers"], config["d_model"],
          "characters", len(alphabet.symbols)-1, "syllables", len(set(alphabet.phone_ids.tolist()))-1, flush=True)
    print("Reading trainable", model.spec, sum(p.numel() for p in model.parameters()), flush=True)
    data = bank(args, alphabet, device)
    dev = inputs(args.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.02, fused=True)
    off = 0
    if args.initialize and not args.resume:
        parent = torch.load(args.initialize, map_location="cpu", weights_only=True)
        model.load_state_dict(parent["model"])
        print("Reading initialized", parent["step"], parent["spec"], flush=True)
        del parent
    if args.resume:
        snapshot = torch.load(args.resume, map_location="cpu", weights_only=True)
        cfg = json.loads((args.resume.parent/"config.json").read_text())
        for name, value in vars(args).items():
            if name not in ("out", "save_every", "resume", "preflight") and str(value) != str(cfg.get(name)):
                raise ValueError("Reading training configuration differs at "+name)
        model.load_state_dict(snapshot["model"])
        opt.load_state_dict(snapshot["optimizer"])
        torch.set_rng_state(snapshot["rng"])
        torch.cuda.set_rng_state(snapshot["gpu_rng"])
        off = snapshot["step"]
        print("Reading restored", off, snapshot["spec"], flush=True)
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.out == args.resume.parent))
        (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    start = monotonic()
    end = off+8 if args.preflight else args.steps
    totals = torch.zeros(3, device=device)
    seen = 0
    for step in range(off+1, end+1):
        truth, noisy = batch(data, model, args.batch)
        lr = args.lr*min(step/args.warmup, 1.)*(.57+.43*math.cos(math.pi*step/args.steps))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, accuracy = objective(model, truth, noisy)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        totals += torch.stack([loss.detach(), accuracy, norm])
        seen += 1
        if step in (off+1, off+8, end) or step % 200 == 0:
            print("Reading step", step, "loss hit norm", (totals/seen).cpu().numpy().round(4).tolist(),
                  "GiB", round(torch.cuda.max_memory_allocated()/2**30, 3), "elapsed", round(monotonic()-start, 2),
                  flush=True)
            totals.zero_()
            seen = 0
        if step == end or step == 1000 or step % args.save_every == 0:
            if not args.preflight:
                save(args, model, step, opt)
            assess(model, alphabet, dev, args.length, step, device)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "lexicon", "articles", "speech", "dev", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--lr", type=float, default=.0012)
    p.add_argument("--warmup", type=int, default=420)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--seed", type=int, default=616227)
    p.add_argument("--resume", type=Path)
    p.add_argument("--initialize", type=Path, help="Begin a new training schedule with a compatible reading model")
    p.add_argument("--preflight", action="store_true")
    run(p.parse_args())
