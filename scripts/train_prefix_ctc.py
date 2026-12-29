#!/usr/bin/env python3
"""Train a lexical transducer on transcribed audio, using the same MoE as the keyboard.

Usage: python scripts/train_prefix_ctc.py --pool pool --acoustic sense_small --speech readSpeech \
  --out prefixM --steps 2400 --save-every 800
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.spoken_prefix import SpeechSequence
from songyan_omni.unified_batches import SpeechStream
from train_deliberation import load_models
from train_long_speech import supplement


def draws(stream):
    total = sum(stream.counts.values())
    print("Draws", {k: round(v/total, 4) for k, v in stream.counts.items()},
          "sources", stream.sources, flush=True)
    print("Long", stream.mix["over_22s"], "of", stream.mix["utterances"], flush=True)


def run(args):
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    draft = load_models(args.pool, args.acoustic)
    model = SpeechSequence(draft, args.rank)
    print("Architecture", model.spec, flush=True)
    trainable = model.joiner
    opt = torch.optim.AdamW(trainable.parameters(), lr=args.lr, betas=(.9, .97), weight_decay=.02, fused=True)
    stream = SpeechStream(args.speech, args.batch, seed=args.seed, workers=6, silence=.06, hotwords=0.,
                          concat=.16, long_form=.23, limit_seconds=34., dense_csw=.2, speech_shares=args.shares)
    initial = 0
    try:
        if args.resume:
            state = torch.load(args.resume, weights_only=True, map_location="cpu")
            if (state["spec"], state["seed"], state["batch"], state["schedule"], state["shares"]) != (
                    model.spec, args.seed, args.batch, args.steps, args.shares):
                raise ValueError("Restore the original run settings before resuming.")
            trainable.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            initial = state["step"]
            for _ in range(initial):
                stream.batch()
            torch.set_rng_state(state["rng"])
            torch.cuda.set_rng_state(state["gpu_rng"])
            print("Restored", initial, "Adam states", len(opt.state), flush=True)
        start = monotonic()
        stats = Counter()
        seconds = 0.
        for step in range(initial+1, args.steps+1):
            waves, texts, _, _ = stream.batch()
            supplement(waves, texts, args.seed, step)
            seconds += sum(map(len, waves))/16000
            if step == 1:
                _, passes, _ = model.recognize(waves, verify=True)
                print("Neutral paths match", len(waves), "passes", passes, flush=True)
            opt.zero_grad(set_to_none=True)
            lr = args.lr * min(1., step/args.warmup) * (.10 + .90*math.cos(math.pi/2*step/args.steps)**2)
            opt.param_groups[0]["lr"] = lr
            result = model.loss(waves, texts)
            if result is None:
                raise ValueError("No valid targets in the speech batch")
            loss, total, words, accepted = result
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            stats.update(loss=loss.item(), nll=total.item(), words=words, accepted=accepted, clips=len(texts), n=1)
            if step in (initial+1, 12, args.steps) or step%50 == 0:
                print(json.dumps(dict(step=step, elapsed=round(monotonic()-start, 1), hours=round(seconds/3600, 2),
                      gpu_gib=round(torch.cuda.max_memory_allocated()/2**30, 2), norm=round(norm.item(), 4),
                      loss=round(stats["loss"]/stats["n"], 4), nll=round(stats["nll"]/max(1,stats["words"]), 4),
                      accepted=stats["accepted"], clips=stats["clips"], lr=round(lr, 7),
                      gain=round(float(trainable.native_gain.detach()), 5))), flush=True)
                stats.clear()
            if step in (12, args.steps) or step%args.save_every == 0:
                draws(stream)
            if step%args.save_every and step != args.steps:
                continue
            if args.preflight:
                print("Preflight", len(opt.state), "optimizer tensors finite",
                      all(torch.isfinite(p).all() for v in opt.state.values() for p in v.values()
                          if isinstance(p, torch.Tensor)), flush=True)
                continue
            name = args.out/f"step_{step:06}.pt"
            tmp = name.with_suffix(".partial")
            torch.save(dict(step=step, spec=model.spec, model=trainable.state_dict(), optimizer=opt.state_dict(),
                            schedule=args.steps, seed=args.seed, batch=args.batch, shares=args.shares,
                            rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(name)
            print("Saved", name, name.stat().st_size, flush=True)
    finally:
        stream.close()
        draft.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "speech", "acoustic", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--save-every", type=int, default=800)
    p.add_argument("--batch", type=int, default=30)
    p.add_argument("--seed", type=int, default=195301)
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--lr", type=float, default=.0012)
    p.add_argument("--warmup", type=int, default=90)
    p.add_argument("--shares", nargs=5, type=float, default=[22, 23, 31, 6, 18])
    cfg = p.parse_args()
    cfg.shares = dict(zip(("cmn", "csw", "en", "regional_cmn", "yue"), cfg.shares, strict=True))
    run(cfg)

