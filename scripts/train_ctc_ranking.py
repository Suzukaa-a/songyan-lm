#!/usr/bin/env python3
"""Jointly teach acoustic ranking, transcript prediction and typing to the same MoE.

Usage: PYTHONPATH=src python scripts/train_ctc_ranking.py --keyboard DIR --source-tokenizer FILE \
  --typing DIR --pairs DIR --out DIR --steps 32 --preflight
"""
import argparse
import json
from pathlib import Path
import time

import torch

from train_aligned import shares
from train_ctc_refinement import keyboard_loss, save_keyboard
from songyan_omni.ctc_ranking import KeyRankingBatch, RankingBatch, gate_updates, shared_updates
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import TypingStream


def restore(args, updates, optimizer, pairs, typing):
    settings = json.loads((args.resume.parent/"config.json").read_text())
    settings.setdefault("mobile_rank", False)
    settings.setdefault("key_choices", None)
    settings.setdefault("key_weight", .25)
    settings.setdefault("key_limit", None)
    settings.setdefault("prefix_weight", 0.)
    settings.setdefault("speech_gap", None)
    settings.setdefault("initial", None)
    settings.setdefault("key_risk", 0.)
    for key, value in vars(args).items():
        if key not in ("out", "resume", "save_every", "preflight") and str(value) != str(settings[key]):
            raise ValueError("Incompatible training setting: "+key)
    state = torch.load(args.resume, map_location="cpu", weights_only=True)
    if state["spec"] != updates.spec or not 0 < state["step"] < args.steps:
        raise ValueError("The keyboard, projections or schedule do not match the checkpoint")
    updates.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    # Advance both samplers without reading, decoding or retokenizing the examples.
    for _ in range(state["step"]):
        pairs.draw(args.batch, args.limit)
        typing.draw_rows(args.text_batch)
    torch.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    print("Restored", state["step"], "Adam entries", len(optimizer.state), flush=True)
    return state["step"]


def save_update(args, step, updates, optimizer):
    path = args.out/f"step_{step:06d}.pt"
    tmp = path.with_suffix(".part")
    torch.save(dict(model=updates.state_dict(), spec=updates.spec, step=step, optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), tmp)
    tmp.replace(path)
    print("Saved", path, path.stat().st_size, flush=True)


def train(args):
    print(args, flush=True)
    torch.manual_seed(args.seed)
    if args.mobile_gates or args.mobile_rank:
        torch.cuda.set_per_process_memory_fraction(.15)
        torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/("config.json" if args.rank or args.mobile_gates else "run.json")).write_text(json.dumps(vars(args), default=str, indent=2))
    start = time.monotonic()
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    original = SongyanUnifiedTokenizer.load(args.source_tokenizer)
    device = torch.device("cuda")
    model = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt", tok).float().to(device)
    if args.gates and not model.net.cfg.language_layers:
        model.add_language_gates(args.gates)
    print("Frozen acoustic model. Shared MoE", model.spec, flush=True)
    pairs = RankingBatch(args.pairs, tok, args.seed, device, plain=args.plain, literal=args.literal,
                         gap=args.speech_gap)
    typing = TypingStream(args.typing, seed=args.seed, token_limit=6144, retokenize=(original, tok))
    keys = None
    if args.key_choices:
        keys = KeyRankingBatch(args.key_choices, tok, args.seed, device)
        print("Key choices by layout and edits", dict(keys.counts), flush=True)
    print("Competing choices", len(pairs.examples), round(time.monotonic()-start, 2), flush=True)
    updates = None
    if args.rank:
        updates = shared_updates(model, args.rank, mobile=args.mobile_rank).to(device)
        groups = [dict(params=updates.parameters(), base=args.lr)]
        print("Shared ranking", len(updates.paths), "matrices", updates.n, "parameters", flush=True)
    elif args.mobile_gates:
        updates = gate_updates(model)
        groups = [dict(params=updates.parameters(), base=args.lr)]
        print("Trainable Q8 language gates", sum(p.numel() for p in updates.parameters()),
              "GPU", torch.cuda.mem_get_info(), flush=True)
    elif args.gates_only:
        model.requires_grad_(False)
        live = []
        for layer in model.net.layers:
            gate = layer.moe.language_gate
            if gate is not None:
                gate.requires_grad_(True)
                live.extend(gate.parameters())
        if not live:
            raise ValueError("Select a model with language gates or set --gates")
        groups = [dict(params=live, base=args.lr)]
        print("Training language parameters only", sum(p.numel() for p in live), flush=True)
    else:
        groups = [dict(params=[model.embed.weight], base=args.embedding_lr),
                  dict(params=[p for p in model.parameters() if p is not model.embed.weight], base=args.lr)]
    if args.initial and not args.resume:
        state = torch.load(args.initial, map_location="cpu", weights_only=True)
        if state["spec"] != updates.spec:
            raise ValueError("Select a ranking checkpoint for this keyboard, rank and quantization")
        updates.load_state_dict(state["model"])
        print("Initial ranking", args.initial, state["step"], state["spec"]["decoder"],
              state["spec"].get("quantization"), flush=True)
        del state
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    first = restore(args, updates, opt, pairs, typing) if args.resume else 0
    totals = torch.zeros(6 if keys else 5, device=device)
    start = time.monotonic()
    end = min(args.steps, first+15) if args.preflight else args.steps
    for step in range(first+1, end+1):
        opt.zero_grad(set_to_none=True)
        factor = cosine_warmup_lr_scale(step, args.steps, args.warmup, .1)
        for group in opt.param_groups:
            group["lr"] = group["base"] * factor
        with torch.autocast("cuda", dtype=torch.bfloat16):
            speech, ref, ranking, language = pairs.objectives(model, args)
        speech.backward()
        if keys:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                key_loss = keys.loss(model, step, args.batch, args.key_limit or args.limit,
                                     prefix_weight=args.prefix_weight, risk=args.key_risk)
            (args.key_weight*key_loss).backward()
        text, ce = keyboard_loss(model, typing, args)
        (args.text_weight*text).backward()
        grad = torch.nn.utils.clip_grad_norm_((updates or model).parameters(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        totals[:5] += torch.stack([ref, ranking, language, ce, grad])
        if keys:
            totals[5] += key_loss.detach()
        if step in (first+1, first+15, end) or step % 50 == 0:
            elapsed = time.monotonic() - start
            avg = [round(x, 4) for x in (totals/(step-first)).tolist()]
            report = dict(step=step, elapsed=round(elapsed, 2), step_s=round(elapsed/(step-first), 4),
                          peak_gb=round(torch.cuda.max_memory_allocated()/1.e9, 3),
                          reference=avg[0], ranking=avg[1], language=avg[2], text=avg[3],
                          grad=avg[4], missed=pairs.missed)
            if keys:
                report["key_loss"] = avg[5]
            print(json.dumps(report), flush=True)
            if step in (first+15, end) or step % 300 == 0:
                print("Speech shares", shares(pairs.counts), flush=True)
                print("Typing shares", shares(typing.counts), flush=True)
        if not args.preflight and (step == args.steps or step % args.save_every == 0):
            if updates:
                save_update(args, step, updates, opt)
            else:
                save_keyboard(args.out, step, model, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("keyboard", "source-tokenizer", "typing", "pairs", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--key-choices", type=Path, help="Competing keyboard paths from prepare_key_ranking")
    p.add_argument("--key-weight", type=float, default=.25)
    p.add_argument("--key-limit", type=int, help="Override the candidate count for typed keys only")
    p.add_argument("--prefix-weight", type=float, default=0., help="Protect gold prefixes from early beam pruning")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--lr", type=float, default=.000025)
    p.add_argument("--embedding-lr", type=float, default=.00005)
    p.add_argument("--rank-weight", type=float, default=1.)
    p.add_argument("--key-risk", type=float, default=0., help="Fraction of typing loss on probability of a wrong candidate")
    p.add_argument("--text-weight", type=float, default=.5)
    p.add_argument("--reference-weight", type=float, default=.25)
    p.add_argument("--lm", type=float, default=.15)
    p.add_argument("--bonus", type=float, default=6.)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--speech-gap", type=float, help="Train only on choices within the mobile acoustic cutoff")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--text-batch", type=int, default=176)
    p.add_argument("--rank", type=int, default=0, help="Fit mergeable low-rank changes to attention and shared FFNs")
    p.add_argument("--resume", type=Path, help="Resume a low-rank run, including optimizer and sampler positions")
    p.add_argument("--initial", type=Path, help="Start a new ranking schedule at an existing low-rank update")
    p.add_argument("--gates", type=int, default=0)
    p.add_argument("--mobile-rank", action="store_true",
                   help="Quantize the merged attention and shared FFN weights during ranking training")
    p.add_argument("--mobile-gates", action="store_true",
                   help="Fit only language gates with frozen W8A8 weights and Q8G32 attention caches")
    p.add_argument("--gates-only", action="store_true", help="Keep all existing MoE and embedding weights fixed")
    p.add_argument("--literal", action="store_true", help="Format speech references like literal CTC output")
    p.add_argument("--plain", action="store_true", help="Match the keyboard LM prompt and omit EOS at block boundaries")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--save-every", type=int, default=600)
    p.add_argument("--seed", type=int, default=813039)
    args = p.parse_args()
    if args.initial and not args.rank:
        p.error("Specify --rank when starting from a ranking update")
    if not 0. <= args.key_risk <= 1. or (args.key_risk and not args.key_choices):
        p.error("Use --key-risk between 0 and 1 with --key-choices")
    if args.key_limit is not None and args.key_limit < 2:
        p.error("Keyboard ranking requires at least two candidates")
    if args.prefix_weight < 0 or (args.prefix_weight and not args.key_choices):
        p.error("Use a nonnegative --prefix-weight with --key-choices")
    if args.key_choices and not (args.plain and args.key_weight > 0):
        p.error("Keyboard ranking needs --plain and a positive --key-weight")
    if args.mobile_rank and args.rank < 1:
        p.error("--mobile-rank needs a positive --rank")
    if args.mobile_gates and (args.rank or args.gates_only):
        p.error("Use --mobile-gates on its own to learn a compact routing update")
    if args.rank and (args.gates_only or args.gates):
        p.error("Use the original keyboard gates when folding low-rank changes")
    if args.resume and not (args.rank or args.mobile_gates):
        p.error("--resume requires --rank or --mobile-gates")
    if args.speech_gap is not None and not args.speech_gap > 0:
        p.error("--speech-gap must be positive")
    if args.limit < 2:
        p.error("Ranking requires at least two candidates")
    train(args)
