#!/usr/bin/env python3
"""Train a keyboard-only sequence decoder from the screened typing corpus.

Usage: python scripts/train_key_decoder.py --data training.npz --encoder step_048000.pt \
       --out decoder --preflight
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.key_decoder import KeystrokeDecoder, tap_loss
from songyan_omni.keystrokes import DILATIONS, LAYOUTS
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_keystrokes import Phrases


def build(spec):
    return KeystrokeDecoder(len(spec["chars"]), **spec["dimensions"])


def initialize(model, checkpoint, chars):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["spec"]
    if (cfg["chars"] != chars or cfg["layouts"] != LAYOUTS or cfg["distances"] != DILATIONS
            or cfg["classification"] != "last_key"):
        raise ValueError("Use a keyboard encoder with matching layouts and character rows")
    model.encoder.load_state_dict({k:v for k,v in state["model"].items()
                                   if not k.startswith("classifier.")})
    print("Keyboard encoder", state["step"], len(chars), "characters", flush=True)


@torch.inference_mode()
def validate(model, data, step, count=512):
    model.eval()
    gen = torch.Generator(device=data.device).manual_seed(38015)
    for mode, name in enumerate(LAYOUTS):
        for corruption in (0, None):
            phones, chars = data.get(data.valid[:count], data.width)
            keys, _ = data.channel.draw(mode, phones, chars, gen, tool=corruption)
            predictions = []
            for raw in keys.split(128):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictions.append(model.greedy(raw, data.width+1))
            answers = torch.cat(predictions)
            expected = torch.nn.functional.pad(chars,(0,1))
            wrong = answers != expected
            print("Typed", step, name, "clean" if corruption==0 else "mixed",
                  len(keys), "exact", round(float((~wrong.any(1)).float().mean()), 4),
                  "unclosed", int(answers[:,-1].ne(0).sum()), flush=True)
    model.train()


def train(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    data = Phrases(args.data, device)
    spec = dict(chars=data.chars, layouts=LAYOUTS, seed=args.seed,
                dimensions=dict(width=192, depth=4, heads=3, hidden=512, distances=DILATIONS),
                steps=args.steps, batch=args.batch, lr=args.lr, encoder_lr=args.encoder_lr,
                alignment=args.alignment, encoder=args.encoder.name)
    model = build(spec)
    if not args.resume:
        initialize(model, args.encoder, data.chars)
    model.to(device)
    rest = [v for k, v in model.named_parameters() if not k.startswith("encoder.")]
    opt = torch.optim.AdamW([dict(params=model.encoder.parameters()), dict(params=rest)],
                            lr=args.lr, betas=(.9, .98), weight_decay=.04, fused=True)
    first = 1
    totals = Counter()
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise ValueError("Select the same keyboard vocabulary and training schedule")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        first = state["step"]+1
        totals.update(state["examples"])
    print("Keyboard decoder",sum(t.numel() for t in model.parameters()),"parameters",
          spec["dimensions"], "start", first, "batch", args.batch, flush=True)
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=True)
    until = first+11 if args.preflight else args.steps
    start = monotonic()
    accum = torch.zeros(2,device=device)
    batches = 0
    for step in range(first, until+1):
        (phones, text), gen = data.sample_pairs(step, args.batch, args.seed)
        mode = step % len(LAYOUTS)
        if args.preflight and step == first:
            width, longest = data.buckets[-1]
            ids = torch.arange(args.batch, device=device) % len(longest)
            phones, text = data.get(longest[ids], width)
            mode = 2
        keys, target = data.channel.draw(mode, phones, text, gen)
        totals[LAYOUTS[mode]] += len(keys)
        opt.zero_grad(set_to_none=True)
        scale = cosine_warmup_lr_scale(step, args.steps, min(600,args.steps//5), .06)
        opt.param_groups[0]["lr"] = args.encoder_lr*scale
        opt.param_groups[1]["lr"] = args.lr*scale
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss, ce, cursor = tap_loss(model, keys, target, text, args.alignment)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        accum += torch.stack((ce, cursor))
        batches += 1
        if step % 100 == 0 or step in (first, until):
            if not torch.isfinite(accum).all() or not torch.isfinite(norm):
                raise ValueError("Non-finite keyboard loss")
            print("Typing",step,"CE and position", [round(x,4) for x in (accum/batches).tolist()],
                  "grad",round(float(norm),3),"seconds",round(monotonic()-start,1),
                  "GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
            accum.zero_()
            batches = 0
        if args.preflight:
            if step == until:
                validate(model, data, step, count=16)
        elif step in (1000, until) or step % args.save_every == 0:
            path = args.out/f"step_{step:06d}.pt"
            tmp = path.with_suffix(".partial")
            torch.save(dict(spec=spec,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                            examples=dict(totals)), tmp)
            tmp.replace(path)
            print("Saved", path, path.stat().st_size, dict(totals), flush=True)
            validate(model, data, step)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("data", "encoder", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=36000)
    parser.add_argument("--save-every", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=85351)
    parser.add_argument("--lr", type=float, default=.0012)
    parser.add_argument("--encoder-lr", type=float, default=.00025)
    parser.add_argument("--alignment", type=float, default=.15)
    parser.add_argument("--preflight", action="store_true")
    train(parser.parse_args())

