#!/usr/bin/env python3
"""Compare dense and language-routed speech residuals with paired real recordings and word-level risk.

Usage: python scripts/train_routed_acoustic.py --speech readSpeech --pool pool --acoustic sense_small \
    --turns shortTurns/readSpeech_turns.jsonl.gz --out turnM --routed --preflight
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
from time import monotonic

import torch

from songyan_omni.eval_isolator import EvalIsolator
from songyan_omni.routed_acoustic import (
    SpeechExperts, acoustic_forward, language_targets, posterior_distance, route_loss, sampled_mer,
)
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.speech_curriculum import SpokenCurriculum
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream, csw_profile
from train_deliberation import load_models
from train_prefix_ctc import draws


def index_turns(root, path, *, whole=False):
    block = EvalIsolator()
    for row in map(json.loads, (root/"dev.jsonl").open()):
        block.add_sample(row["text"], row["member"])
    with gzip.open(path, "rt") as data:
        crops = list(map(json.loads, data))
    requested = {c["line"] for c in crops}
    with (root/"train.jsonl").open() as data:
        source = {i: json.loads(line) for i, line in enumerate(data) if i in requested}
    eligible = []
    for crop in crops:
        r = source[crop["line"]]
        if r["member"] != crop["member"] or r["group"] != "csw" or r["lang"] != "cmn":
            raise ValueError("Switch boundaries belong to another training index")
        if block.is_leaked(crop["text"], audio_id=r["member"])[0]:
            continue
        if whole:
            # Retain the selection frequency of every switch, but never split a word in the waveform.
            eligible.append(dict(r, mix=csw_profile(r["text"])))
            continue
        a, b = crop["start"], crop["end"]
        text = crop["text"]
        eligible.append(dict(r, text=text, mix=csw_profile(text), turn=(a, b),
                             recording_duration=r["duration"], duration=(b-a)/16000))
    print("Eligible complete recordings" if whole else "Eligible turns", len(eligible), "short", sum(r["mix"][0] <= 10 for r in eligible),
          "overlapping hours", round(sum(r["duration"] for r in eligible)/3600, 3), flush=True)
    return eligible


def approved_turns(root, directory):
    block = EvalIsolator()
    for row in map(json.loads, (root/"dev.jsonl").open()):
        block.add_sample(row["text"], row["member"])
    out = []
    with (directory/"train.jsonl").open() as f:
        for rec in map(json.loads, f):
            if not rec["is_csw"] or rec["lang"] != "cmn" or rec.get("val_bucket"):
                raise ValueError("The supplement requires Mandarin and English training speech")
            if block.is_leaked(rec["text"], audio_id=rec["member"])[0]:
                continue
            out.append(dict(rec, mix=csw_profile(rec["text"]),
                            tar=str((directory/rec["tar"]).resolve(strict=True))))
    print("Additional training speech", len(out), "synthetic", sum(bool(r["is_synth"]) for r in out),
          "hours", round(sum(r["duration"] for r in out)/3600, 3), flush=True)
    return out


class TurnStream(SpeechStream):
    def __init__(self, opts):
        self.curriculum = (SpokenCurriculum(opts) if getattr(opts, "dialogue", None)
                           or getattr(opts, "short_captions", None)
                           or getattr(opts, "book_share", None) is not None else None)
        self.short = index_turns(opts.speech, opts.turns, whole=getattr(opts, "whole_turns", False)) if opts.turns else []
        if opts.additional:
            self.short.extend(approved_turns(opts.speech, opts.additional))
        self.turn_rate = getattr(opts, 'turn_rate', .78)
        self.rng_turn = random.Random(opts.seed + 123)
        self.next_turn = 0
        self.used = 0
        self.rng_turn.shuffle(self.short)
        super().__init__(opts.speech, opts.batch, seed=opts.seed, workers=opts.workers, silence=.045,
                         hotwords=0., concat=0., limit_seconds=35., speech_shares=opts.shares)

    def next_items(self):
        if self.curriculum:
            self.curriculum.advance(self)
        records = super().next_items()
        if self.curriculum:
            self.curriculum.include(records)
        return records

    def draw(self, key):
        if self.short and key[1] == "csw" and self.rng_turn.random() < self.turn_rate:
            if self.next_turn == len(self.short):
                self.next_turn = 0
                self.rng_turn.shuffle(self.short)
            row = self.short[self.next_turn]
            self.next_turn += 1
            self.used += 1
            return row
        return super().draw(key)


def save(args, step, model, opt):
    path = args.out/f"step_{step:06d}.pt"
    tmp = path.with_suffix(".part")
    torch.save(dict(model=model.state_dict(), spec=model.spec, step=step, optimizer=opt.state_dict(),
                    schedule=args.steps, seed=args.seed, batch=args.batch, shares=args.shares,
                    rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), tmp)
    tmp.replace(path)
    print("Saved", path, path.stat().st_size, flush=True)


def run(args):
    torch.manual_seed(args.seed)
    draft = load_models(args.pool, args.acoustic)
    stream = TurnStream(args)
    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    model = SpeechExperts(routed=args.routed, width=args.width).cuda()
    surface = SurfaceCTC(draft.speech.pieces) if args.surface_weight else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .97), fused=True, weight_decay=.01)
    print("Run", model.spec, "parameters", sum(p.numel() for p in model.parameters()),
          "frozen encoder and keyboard, attention window full, no LoRA, FFN 2048", flush=True)
    # Draws and training data are paired across arms. Gates have a separate initialization RNG.
    torch.cuda.manual_seed(args.seed+19)
    t0 = monotonic()
    elapsed = 0.
    totals = torch.zeros(8, device="cuda")
    selected = Counter()
    try:
        for step in range(1, args.steps+1):
            waves, texts, langs, _ = stream.batch()
            selected.update("synthetic" if parts and parts[0].get("is_synth") else
                            "turn" if parts and "turn" in parts[0] else "intact" for parts in stream.current_records)
            elapsed += sum(map(len, waves))/16000
            lr = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .1)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                ref, sizes, _, _ = acoustic_forward(draft, waves)
                if args.routed:
                    truth = language_targets(draft.speech, ref, sizes, texts, langs)
            with model.attach(draft.speech.encoder) as routes:
                z, _, _, _ = acoustic_forward(draft, waves)
            if args.preflight and not torch.equal(ref, z):
                raise ValueError("Zero initialization changed the recognition scores")
            mer, expected, spread = sampled_mer(z, sizes, texts, draft.speech.pieces, args.draws, args.temperature)
            trust = posterior_distance(ref, z, sizes)
            gate = route_loss(routes, truth) if args.routed else z.new_zeros(())
            alignment = z.new_zeros(())
            if surface:
                costs = surface.losses(z, sizes, texts)
                units = z.new_tensor([len(tokenize_for_mer(t)) for t in texts])
                valid = (units > 0) & torch.isfinite(costs)
                # A noisy label or an omitted English phrase must not dominate the batch.
                nll = torch.where(valid, costs, 0.)/units.clamp_min(3)
                alignment = nll.log1p().sum()/valid.sum().clamp_min(1)
            loss = mer + args.weight*trust + .035*gate + args.surface_weight*alignment
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if not args.preflight:
                opt.step()
            with torch.no_grad():
                changes = (z.argmax(-1) != ref.argmax(-1)).float().sum()/len(texts)
                totals += torch.stack((mer, expected, spread, trust, gate, norm, changes, alignment)).detach()
            del ref, z, routes, loss
            if step == 1 or step % 100 == 0 or step % args.save_every == 0 or step == args.steps:
                print("Step", step, "LR", round(lr, 7), "risk, sampled MER, sd, KL, gate, norm, flips, alignment",
                      [round(v, 5) for v in (totals/step).tolist()],
                      "hours", round(elapsed/3600, 3), "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                      "seconds", round(monotonic()-t0, 1), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                draws(stream)
                print("Chosen", selected, stream.mix_stats(), flush=True)
                if not args.preflight:
                    save(args, step, model, opt)
    finally:
        stream.close()
        draft.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "speech", "acoustic", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--turns", type=Path)
    p.add_argument("--additional", type=Path, help="Directory holding verified conversation shards")
    p.add_argument("--surface-weight", type=float, default=0.)
    p.add_argument("--routed", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--steps", type=int, default=1400)
    p.add_argument("--save-every", type=int, default=700)
    p.add_argument("--seed", type=int, default=408312)
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--lr", type=float, default=.0006)
    p.add_argument("--weight", type=float, default=.18)
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.25)
    p.add_argument("--warmup", type=int, default=90)
    p.add_argument("--batch", type=int, default=28)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--shares", nargs=5, type=float, default=(15., 52., 14., 6., 13.))
    config = p.parse_args()
    config.shares = dict(zip(("cmn", "csw", "en", "regional_cmn", "yue"), config.shares, strict=True))
    run(config)
