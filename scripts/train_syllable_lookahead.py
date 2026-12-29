#!/usr/bin/env python3
"""Estimate two future syllables from a frozen mobile keyboard embedding.

Usage: python scripts/train_syllable_lookahead.py --contexts paired/contexts.npz \
    --keyboard pool/keyboard.pt --out lookahead --preflight
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from songyan_omni.phone_context import read_keyboard
from songyan_omni.tokenizer import PHONETIC_START, VOCAB_SIZE


def cooccurrences(words, phones, size, held):
    """Do not treat a blank, ambiguous reading or sentence end as a syllable."""
    inventory, index = np.unique(words, return_inverse=True)
    index = index.reshape(words.shape)
    train, valid = [], []
    for delta in range(3):
        left = index[:, :words.shape[1]-delta]
        right = phones[:, delta:]
        # A two-step prediction can only be used past an intact first syllable.
        live = right > 0
        if delta == 2:
            live &= phones[:, 1:-1] > 0
        for take, outputs in ((~held, train), (held, valid)):
            active = live & take[:, None] & (words[:, :words.shape[1]-delta] != 0)
            pairs = left[active]*size + right[active]
            outputs.append(np.bincount(pairs, minlength=len(inventory)*size).reshape(len(inventory), size))
    return inventory, np.stack(train), np.stack(valid)


def smooth(logits, seen, strength):
    marginal = (seen.sum(0)+.01)
    marginal = marginal/marginal.sum(-1, keepdim=True)
    prediction = (logits+marginal.log()).softmax(-1)
    p = (seen+strength*prediction)/(seen.sum(-1, keepdim=True)+strength)
    return p, marginal


def validate(p, counts):
    return (-(p.log()*counts).sum((0, 2))/counts.sum((0, 2)).clamp_min(1)).tolist()


def run(args):
    start = monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.12)
    embed, cfg, step = read_keyboard(args.keyboard)
    with np.load(args.contexts, allow_pickle=False) as rows:
        words = rows["words"]
        phones = rows["phones"].astype(np.int32)
    if words.shape != phones.shape or embed.shape != (VOCAB_SIZE, cfg["d_model"]):
        raise ValueError("Select the paired text and matching keyboard")
    if args.preflight:
        words, phones = words[:30000], phones[:30000]
    size = int(phones.max())-PHONETIC_START+2
    phones[phones != 0] -= PHONETIC_START-1
    if phones.min() < 0 or size > 512:
        raise ValueError("Unknown phonetic alphabet")
    # Both article and keyboard text contribute whole windows to the held-out set.
    held = np.random.default_rng(args.seed).random(len(words)) < .05
    tokens, train, valid = cooccurrences(words, phones, size, held)
    print("Keyboard", step, cfg["n_layers"], cfg["d_model"], "windows", len(words), "train",
          (~held).sum(), "held", held.sum(), "glyphs", len(tokens), "sounds", size,
          "observations", train.sum((1, 2)).tolist(), flush=True)
    x = F.layer_norm(embed[tokens.astype(np.int64)].float(), (cfg["d_model"],)).to(device)
    seen = torch.tensor(train[1:].transpose(1, 0, 2), dtype=torch.float, device=device)
    test = torch.tensor(valid[1:].transpose(1, 0, 2), dtype=torch.float, device=device)
    projection = nn.Sequential(nn.Linear(cfg["d_model"], args.width), nn.SiLU(),
                               nn.Linear(args.width, 2*size)).to(device)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.lr, weight_decay=.04)
    marginal = (seen.sum(0)+.01)
    marginal = (marginal/marginal.sum(-1, keepdim=True)).log()
    mass = seen.sum(-1, keepdim=True)
    target = seen/mass.clamp_min(1)
    weight = mass.squeeze(-1).pow(.65)
    weight /= weight.sum()
    with torch.no_grad():
        zero = torch.zeros_like(seen)
        print("Marginal", validate(marginal.exp(), test), flush=True)
        for value in (20, 100, 500):
            print("Count prior", value, validate(smooth(zero,seen,value)[0], test), flush=True)
    best = float("inf")
    for i in range(1, 4 if args.preflight else args.steps+1):
        optimizer.zero_grad(set_to_none=True)
        y = projection(x).view(-1, 2, size)
        loss = -(F.log_softmax(y+marginal,-1)*target).sum(-1).mul(weight).sum()
        loss.backward()
        optimizer.step()
        if not (i in (1, args.steps, 3) or i % 40 == 0):
            continue
        with torch.no_grad():
            y = projection(x).view(-1, 2, size)
            scores = []
            for strength in (20, 100, 500):
                p, prior = smooth(y, seen, strength)
                nll = validate(p, test)
                scores.append((strength, np.round(nll, 5).tolist()))
                if sum(nll) < best:
                    best = sum(nll)
                    table = (p.log()-prior.log()).clamp(-4, 6)
                    chosen = (i,strength,table.cpu(),{k:v.detach().cpu().clone() for k,v in projection.state_dict().items()})
            peak = torch.cuda.max_memory_allocated()/2**30 if device.type == "cuda" else 0
            print("Step", i, "loss", round(loss.item(),5), scores, "seconds", round(monotonic()-start,2),
                  "peak GiB", round(peak,3), flush=True)
    if args.preflight:
        return
    at, strength, bonus, params = chosen
    # Polyphones get the most frequent contextual reading. A missing sound is neutral.
    sounds = train[0].argmax(-1).astype("<u2")
    bonus[:, :, 0] = 0
    bonus[train[0].sum(1) == 0] = 0
    lut = np.zeros(VOCAB_SIZE, dtype="<u2")
    lut[tokens] = np.arange(len(tokens), dtype=np.uint16)
    packed = torch.round(bonus*16).to(torch.int8).numpy()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(keyboard_step=step, dim=cfg["d_model"], width=args.width, seed=args.seed,
                  lr=args.lr, steps=args.steps, best_step=at, strength=strength, classes=size,
                  trained=int((~held).sum()), held=int(held.sum()))
    torch.save({"spec":config,"projection":params}, folder/"projection.pt")
    (folder/"config.json").write_text(json.dumps(config, indent=2))
    np.savez_compressed(folder/"lookahead.npz", lut=lut, sounds=sounds, bonus=packed)
    print("Saved", config, flush=True)
    for name in ("config.json", "projection.pt", "lookahead.npz"):
        print("Export",name,(folder/name).stat().st_size,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("keyboard","contexts","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--lr", type=float, default=.008)
    parser.add_argument("--seed", type=int, default=15573)
    run(parser.parse_args())
