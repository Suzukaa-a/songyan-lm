#!/usr/bin/env python3
"""Fit a speech-only residual on frozen keyboard states, without modifying the typing checkpoint.

Usage: PYTHONPATH=src python scripts/train_segment_ranker.py --keyboard DIR --pairs DIR \
    --out DIR --preflight --steps 32
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import torch

from songyan_omni.language_routing import token_languages
from songyan_omni.mobile import MobileModel
from songyan_omni.segment_ranker import SegmentRanker, SegmentStream, collate, evidence, language_loss, objective
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale


def train(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    lookup = token_languages(tok, device)
    model = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt", tok)
    model.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)
    head = SegmentRanker(model.net.cfg.d_model, args.width, routing=not args.uniform).to(device)
    stream = SegmentStream(args.pairs)
    order = list(range(len(stream.rows)))
    rng = random.Random(args.seed)
    counts = Counter()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out/"run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print("Frozen SANM, full attention, no LoRA. Keyboard frozen", model.spec,
          "choices", len(order), "trainable", sum(p.numel() for p in head.parameters()), flush=True)
    start = time.monotonic()
    metrics = torch.zeros(6, device=device)
    pos = len(order)
    for step in range(1, args.steps+1):
        if pos+args.batch > len(order):
            rng.shuffle(order)
            pos = 0
        groups = [stream.read(j) for j in order[pos:pos+args.batch]]
        pos += args.batch
        counts.update(k for k, _, _ in groups)
        data = collate(groups, device)
        observed = evidence(model, data, args.lm_weight, args.lm_bonus)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .1)
        adjustment, logits, gate = head(data, observed)
        scores = observed["base"]+adjustment
        loss, hard, trust = objective(scores, data, args.kd)
        baseline = objective(observed["base"], data, 0.)[1]
        language = language_loss(logits, observed, data, lookup) if not args.uniform else loss.new_zeros(())
        total = loss+.15*language+.002*adjustment.square().mean()
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        metrics += torch.stack((baseline, hard, language, trust, norm, adjustment.abs().mean())).detach()
        if step in (1, 8, 32, args.steps) or step % 100 == 0:
            b, h, lang, ratio, grad, residual = [round(x, 5) for x in (metrics/step).tolist()]
            print(json.dumps(dict(step=step, peak_gb=round(torch.cuda.max_memory_allocated()/1.e9, 2),
                                  elapsed=round(time.monotonic()-start, 2), baseline=b, hard=h, language=lang,
                                  trust=ratio, grad=grad, shift=residual, sampling=counts)), flush=True)
        if not args.preflight and (step % args.save_every == 0 or step == args.steps):
            torch.save(dict(step=step, spec=head.spec, model=head.state_dict(), weight=args.lm_weight,
                            bonus=args.lm_bonus, sampling=dict(counts)), args.out/f"step_{step:06}.pt")
    stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("keyboard", "pairs", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--save-every", type=int, default=600)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--warmup", type=int, default=80)
    p.add_argument("--lm-weight", type=float, default=.1)
    p.add_argument("--lm-bonus", type=float, default=8.)
    p.add_argument("--kd", type=float, default=.4)
    p.add_argument("--seed", type=int, default=68472)
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--preflight", action="store_true")
    train(p.parse_args())
