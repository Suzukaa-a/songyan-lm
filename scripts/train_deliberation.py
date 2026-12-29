#!/usr/bin/env python3
"""Train a speech editing pass on the frozen keyboard and acoustic model.

Usage: PYTHONPATH=src python scripts/train_deliberation.py --pool pool --speech speech \
       --acoustic sense_small --out edits --steps 1200 --save-every 300
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
import random
import time

import torch

from songyan_omni.acoustic_deliberation import Deliberation, DraftEncoder, apply_edits
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream, read_record


def load_models(pool, acoustic):
    tok = SongyanUnifiedTokenizer.load(pool/"tokenizer.json")
    keyboard = MobileModel.from_checkpoint(pool/"keyboard.pt", tok)
    keyboard = keyboard.to("cuda", torch.bfloat16).eval().requires_grad_(False)
    net = SenseVoiceFeatures(acoustic, tok, torch.device("cuda"), itn=False)
    print("Acoustic", len(net.destination), "text rows, full attention, 70 blocks, LoRA off. Frozen keyboard.")
    return DraftEncoder(keyboard, net, pool/"route.pt")


def validation(source, n):
    groups = defaultdict(list)
    for row in map(json.loads, (source/"dev.jsonl").open()):
        groups[row["group"]].append(row)
    rng = random.Random(913)
    rows = []
    for group, pool in sorted(groups.items()):
        rows.extend(rng.sample(pool, min(len(pool), n)))
    return sorted(rows, key=lambda x: x["duration"])


def evaluate_rows(rows, drafts, predictions):
    values = defaultdict(lambda: defaultdict(float))
    for row, text, hyp in zip(rows, drafts, predictions, strict=True):
        k = row["group"]
        a, b = [compute_normalized_mer(row["text"], t, lang=row["lang"], yue_semantic_parity=False)
                for t in (text, hyp)]
        v = values[k]
        v["n"] += 1
        v["raw"] += a
        v["new"] += b
        v["better"] += a > b
        v["worse"] += a < b
    return {k: [int(v["n"]), round(100*v["raw"]/v["n"], 3), round(100*v["new"]/v["n"], 3),
                int(v["better"]), int(v["worse"])] for k,v in values.items()}


@torch.no_grad()
def validate(net, encoder, source, rows, batch, cache):
    net.eval()
    tok = encoder.keyboard.tok
    if not cache:
        with ThreadPoolExecutor(4) as jobs:
            for i in range(0, len(rows), batch):
                wavs = list(jobs.map(partial(read_record, source), rows[i:i+batch]))
                cache.append(encoder.batch(wavs))
    drafts, predictions = [], defaultdict(list)
    for draft in cache:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, z = net.edits(draft, encoder.keyboard.embed)
        for ids, delta, tokens in zip(draft.ids, d.tolist(), z.tolist(), strict=True):
            for cutoff in (-1., 0., 1.):
                seq = apply_edits(ids, delta, tokens, cutoff)
                predictions[cutoff].append(tok.decode(seq))
        drafts.extend(draft.text)
    for cutoff, pred in predictions.items():
        print("development", cutoff, evaluate_rows(rows, drafts, pred), flush=True)
    net.train()


def save(args, net, opt, step):
    target = args.out / f"step_{step:06}.pt"
    staged = target.with_suffix(".partial")
    torch.save(dict(model=net.state_dict(), step=step, spec=net.spec,
                    optimizer=opt.state_dict(), schedule=args.steps, seed=args.seed, batch=args.batch,
                    rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(),
                    shares=args.shares), staged)
    staged.replace(target)
    print("saved", target, target.stat().st_size, flush=True)


def train(args, stream):
    encoder = load_models(args.pool, args.acoustic)
    net = Deliberation(input_width=encoder.keyboard.net.cfg.d_model, width=args.width, layers=args.layers).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(.9,.95), weight_decay=.03, fused=True)
    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (state["spec"], state["seed"], state["batch"], state["shares"]) != (
                net.spec, args.seed, args.batch, args.shares):
            raise ValueError("The resumed batch, sampling shares, seed and decoder must match the checkpoint")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        print("Resuming optimizer at", start_step, state["spec"], flush=True)
        for _ in range(start_step):
            stream.batch()
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
    print("Trainable weights", sum(p.numel() for p in net.parameters()), net.spec)
    stats, begin = Counter(), time.monotonic()
    dev = validation(args.speech, args.dev_per_group)
    cache = []
    for step in range(start_step+1, args.steps+1):
        opt.zero_grad(set_to_none=True)
        ratio = min(1., step/args.warmup) * (.1+.9*math.cos(math.pi/2*step/args.steps)**2)
        opt.param_groups[0]["lr"] = args.lr * ratio
        waves, texts, _, _ = stream.batch()
        draft = encoder.batch(waves)
        a, z, n = encoder.labels(draft, texts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act, lex, hits, count = net.loss(draft, encoder.keyboard.embed, a, z)
            loss = act + args.lexical * lex
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        stats.update(dict(actions=act.detach().item(), words=lex.detach().item(), hits=hits.item(), count=count,
                          accepted=n, steps=1, clips=len(texts), seconds=sum(map(len, waves))/16000))
        if step == start_step+1 or step%50 == 0 or step==args.steps:
            print(json.dumps(dict(step=step, seconds=round(time.monotonic()-begin,1),
                 grad=round(grad.item(),3), peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
                 clips=stats["clips"], hours=round(stats["seconds"]/3600,2),
                 accepted=stats["accepted"], corrections=stats["count"], action=round(stats["actions"]/stats["steps"],4),
                 lexical=round(stats["words"]/stats["steps"],3),
                 accuracy=round(stats["hits"]/max(1,stats["count"]),4))), flush=True)
            stats.clear()
        if step%args.save_every == 0 or step==args.steps:
            total=sum(stream.counts.values())
            print("Speech share", {k: round(100*v/total, 2) for k,v in stream.counts.items()}, flush=True)
            print("Sources", dict(stream.sources), flush=True)
            if not args.preflight:
                save(args, net, opt, step)
            validate(net, encoder, args.speech, dev, args.batch, cache)
    encoder.close()


def run(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    stream = SpeechStream(args.speech, args.batch, seed=args.seed, workers=args.workers, silence=0.,
                          hotwords=0., concat=.17, long_form=.08, limit_seconds=25., dense_csw=.15,
                          speech_shares=args.shares)
    try:
        train(args, stream)
    finally:
        stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "speech", "acoustic", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--save-every", type=int, default=300)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=43985)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--dev-per-group", type=int, default=120)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--warmup", type=int, default=120)
    p.add_argument("--lexical", type=float, default=.13)
    p.add_argument("--lr", type=float, default=.00048)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--shares", type=float, nargs=5, default=[25,24,35,6,10])
    args = p.parse_args()
    args.shares = dict(zip(("cmn","csw","en","regional_cmn","yue"), args.shares, strict=True))
    run(args)

