#!/usr/bin/env python3
"""Tune the causal MoE with pronunciation alternatives and supervised speech replay.

Usage: python scripts/train_key_contrast.py --keyboard smallTyping --initial longRankS/step_000800.pt \
  --data reviewText --pairs keyboardChoices9 --out soundKeys --preflight
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.ctc_ranking import shared_updates, spoken_reference
from songyan_omni.keyboard_review import Pronunciations
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import BOS_ID, PAD_ID, UNK_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot
from train_spelling_context import TextWindows


NUMBERS = str.maketrans("abcdefghijklmnopqrstuvwxyz", "22233344455566677778889999")


def spelling(sound, mode):
    if mode == "digits":
        return sound.translate(NUMBERS)
    if mode == "fuzzy":
        sound = re.sub(r"^([zcs])h", r"\1", sound)
        return re.sub(r"([aei])ng$", r"\1n", sound)
    return sound


def alternatives(phones, mode):
    # An isolated pronunciation is only an auxiliary contrast. The unrestricted
    # next-token objective still covers polyphones, Latin text and loanwords.
    groups = {}
    pairs = []
    for word, phone in phones:
        code = spelling(phone, mode)
        pairs.append((word, groups.setdefault(code, len(groups)+1)))
    return Pronunciations.build(pairs)


def objective(logits, tokens, inventory):
    scores = logits.flatten(0, 1)
    labels = tokens.flatten()
    active = (labels != PAD_ID) & (labels != UNK_ID)
    full = F.cross_entropy(scores, labels.masked_fill(~active, -100), reduction="sum")
    full = full / active.sum().clamp_min(1)
    options = inventory.candidates[inventory.classes[labels]]
    values = scores.gather(1, inventory.glyphs[options]).masked_fill(options == 0, -1.e4)
    positions = inventory.target[labels]
    contrast = F.cross_entropy(values, positions, reduction="sum")
    return full, contrast / (positions >= 0).sum().clamp_min(1)


def speech_replay(root, tok, width, device):
    rows, languages = [], Counter()
    # The third field contains model predictions for a different experiment.
    # Replay only the human or screened corpus transcripts in the second field.
    with (root / "groups.jsonl").open() as src:
        for group, text, _ in map(json.loads, src):
            ids = tok.encode(spoken_reference(text, group))
            for start in range(0, len(ids), width):
                chunk = ids[start:start+width]
                rows.append(chunk + [PAD_ID]*(width-len(chunk)))
                languages[group] += 1
    print("Speech windows", dict(languages), flush=True)
    return torch.as_tensor(np.asarray(rows, dtype=np.int32), device=device)


def draw(corpus, step, batch, width, lut):
    source = "article" if step % 4 == 0 else "keyboard"
    words = corpus.corpora[source]
    device = words.device
    replay = corpus.corpora["speech"]
    spoken = batch//4
    n = batch-spoken
    data = words[torch.randint(len(words), (n,), device=device)].long()
    length = data[:, 0]
    # Vary the left context while keeping right padding out of the loss.
    starts = (torch.rand(n, device=device)*(length-width+1).clamp_min(1)).long()
    cols = starts[:, None] + torch.arange(width, device=device)
    targets = lut[data.gather(1, cols+1)].masked_fill(cols >= length[:, None], PAD_ID)
    others = replay[torch.randint(len(replay), (spoken,), device=device)]
    return torch.cat((targets, others.long()))


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    model = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt", tok).float().to(device).eval()
    state = torch.load(args.resume or args.initial, weights_only=True, map_location="cpu")
    changes = shared_updates(model, state["spec"]["rank"], mobile=True).to(device)
    if changes.spec != state["spec"]:
        raise ValueError("Select a Q8 ranking update for this keyboard")
    changes.load_state_dict(state["model"])
    print("Keyboard", state["step"], changes.spec["decoder"], changes.n, flush=True)
    opt = torch.optim.AdamW(changes.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    schedule = dict(steps=args.steps, lr=args.lr, warmup=100, width=args.width,
                    initial=str(args.initial), data=str(args.data), pairs=str(args.pairs),
                    contrast=args.contrast)
    ids = sorted(i for c,i in tok.unicode_char_to_id.items() if "一" <= c <= "鿿")
    lut = torch.tensor([UNK_ID, *ids], device=device)
    corpus = TextWindows(args.data, ids, device)
    corpus.corpora["speech"] = speech_replay(args.pairs, tok, args.width, device)
    from pypinyin import lazy_pinyin
    phones = [(i, lazy_pinyin(ch)[0]) for ch,i in tok.unicode_char_to_id.items() if "一" <= ch <= "鿿"]
    tables = [alternatives(phones, mode).to(device) for mode in ("pinyin", "digits", "fuzzy")]
    print("Alternatives", [tuple(t.candidates.shape) for t in tables], flush=True)
    first = 0
    if args.resume:
        if (state["schedule"], state["batch"], state["seed"]) != (schedule, args.batch, args.seed):
            raise ValueError("Restore the original corpus, batch and schedule")
        first = state["step"]
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
    del state
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.resume.parent == args.out))
        (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    started = monotonic()
    last = min(args.steps, first+6) if args.preflight else args.steps
    totals = torch.zeros(4, device=device)
    previous = first
    for step in range(first+1, last+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, schedule["warmup"])
        tokens = draw(corpus, step, args.batch, args.width, lut)
        x = F.pad(tokens[:, :-1], (1, 0), value=BOS_ID)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.net(x, return_logits=False)["hidden"]
            ce, contrast = objective(model.logits(hidden), tokens, tables[(step-1)%3])
            loss = ce + args.contrast*contrast
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(changes.parameters(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        totals += torch.stack([ce.detach(), contrast.detach(), norm, (tokens != PAD_ID).sum()])
        if step in (first+1, last) or step % 100 == 0:
            ce, contrast, grad, count = (totals/(step-previous)).tolist()
            print("Keyboard", step, "loss", round(ce,4), "sound", round(contrast,4),
                  "grad", round(grad,3), "targets", round(count), "seconds", round(monotonic()-started,2),
                  "peak GiB", round(torch.cuda.max_memory_allocated()/2**30,2), flush=True)
            totals.zero_()
            previous = step
        if not args.preflight and (step == 250 or step == last or step % args.save_every == 0):
            snapshot(args, step, changes, opt, changes.spec, schedule)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("keyboard", "initial", "pairs", "data", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--seed", type=int, default=192601)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--width", type=int, choices=range(6,25), default=16)
    p.add_argument("--lr", type=float, default=.00012)
    p.add_argument("--contrast", type=float, default=.65)
    p.add_argument("--save-every", type=int, default=1600)
    p.add_argument("--resume", type=Path)
    p.add_argument("--preflight", action="store_true")
    opts = p.parse_args()
    if opts.batch < 4 or opts.contrast < 0:
        p.error("Use a batch of at least four and a nonnegative contrast weight")
    run(opts)
