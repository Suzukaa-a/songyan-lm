#!/usr/bin/env python3
"""Train a specialist on the top twenty acoustic blocks without modifying the shared base.

Usage: python scripts/train_upper_expert.py --pool pool --speech readSpeech --acoustic sense_small \
    --turns shortTurns/readSpeech_turns.jsonl.gz --base turnRouted/step_001400.pt \
    --additional turnRealPlus --out bilingual --mode mixed
"""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward, sampled_mer
from songyan_omni.speech_mode import UpperExpert, per_utterance_kl, speech_mode
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.speech_coverage import Exposure, replay_turns
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_prefix_ctc import draws
from train_routed_acoustic import TurnStream, save
from songyan_omni.speech_curriculum import curriculum_options
from train_speech_mode import load_trunk


class ContinuingTurns(TurnStream):
    def __init__(self, args, resume_step):
        self.replay = resume_step
        self.exposure = Exposure()
        super().__init__(args)

    def refill(self):
        if self.replay:
            replay_turns(self, self.replay, self.exposure)
            self.replay = 0
        super().refill()

    def batch(self):
        rows = super().batch()
        self.exposure.observe(self.current_records)
        return rows


def continued_lr(step, args, origin):
    if not origin:
        return args.lr*cosine_warmup_lr_scale(step, args.steps, 100, .08)
    anchor, start_lr = origin
    elapsed = step-anchor
    # Restore the optimizer's actual rate, then ease it back up. A long flat phase
    # lets us measure learning before annealing the final quarter.
    if elapsed < 200:
        return start_lr+(args.lr-start_lr)*(.5-.5*math.cos(math.pi*elapsed/200))
    decay = max(0., 4.*elapsed/(args.steps-anchor)-3.)
    return args.lr*(.08+.92*(.5+.5*math.cos(math.pi*decay)))


def train(args):
    torch.manual_seed(args.seed)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    speech = draft.speech
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    first = resume["step"] if resume else 0
    stream = ContinuingTurns(args, first)
    expert = UpperExpert(speech.encoder, args.rank).cuda()
    expert.spec.update(mode=args.mode)
    print("Upper", expert.spec, len(expert.keys), sum(p.numel() for p in expert.parameters()), flush=True)
    graph = SurfaceCTC(speech.pieces)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=args.lr, weight_decay=.02, betas=(.9, .98), fused=True)
    origin = None
    if resume:
        spec = resume["spec"]
        old = json.loads((args.resume.parent/"config.json").read_text())
        for key in ("workers", "speech", "additional", "turns", "base", "acoustic", "pool"):
            if str(getattr(args, key)) != str(old[key]):
                raise ValueError("Changed training input: "+key)
        # A new curriculum may start at this checkpoint. An existing one must replay
        # identically, including each source's completed draws and prefetch.
        if old.get("dialogue") or old.get("book_share") is not None:
            for key in ("dialogue", "book_share", "dialogue_after", "dialogue_mix", "dialogue_en"):
                if str(getattr(args, key)) != str(old[key]):
                    raise ValueError("Changed previous speech sampling: " + key)
        elif stream.curriculum and args.dialogue_after < first:
            raise ValueError("The new speech sources would change already consumed batches")
        if (spec["rank"] != args.rank or spec["mode"] != args.mode or resume["batch"] != args.batch
                or resume["seed"] != args.seed or resume["shares"] != args.shares or first >= args.steps):
            raise ValueError("Incompatible model, stream, or schedule")
        expert.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        start_lr = optimizer.param_groups[0]["lr"]
        origin = spec.get("origin") if resume["schedule"] == args.steps else (first, start_lr)
        expert.spec["origin"] = origin
        torch.set_rng_state(resume["rng"])
        torch.cuda.set_rng_state(resume["gpu_rng"])
        print("Continuing", first, "lr", start_lr, "Adam slots", len(optimizer.state),
              "seen", dict(stream.exposure.seen), "total", sum(stream.exposure.seen.values()), flush=True)
        print("Coverage", first, json.dumps(stream.exposure.summary()), flush=True)
        del resume
    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    target = 1 if args.mode == "mixed" else 2
    totals = torch.zeros(6, device="cuda")
    types = Counter()
    start, seconds = monotonic(), 0.
    try:
        with trunk.attach(speech.encoder) as routes:
            for step in range(first+1, args.steps+1):
                waves, texts, _, _ = stream.batch()
                seconds += sum(map(len, waves))/16000
                types.update(map(speech_mode, texts))
                optimizer.param_groups[0]["lr"] = continued_lr(step, args, origin)
                optimizer.zero_grad(set_to_none=True)
                routes.clear()
                with torch.no_grad():
                    initial, sizes, _, _ = acoustic_forward(draft, waves)
                routes.clear()
                with expert.install(speech.encoder):
                    z, _, _, _ = acoustic_forward(draft, waves)
                if args.preflight and not first and not torch.equal(z, initial):
                    raise ValueError("Zero update changed a frame")
                home = torch.tensor([speech_mode(s) == target for s in texts], device=z.device)
                amount = z.new_tensor([len(tokenize_for_mer(s)) for s in texts])
                nll = graph.losses(z, sizes, texts)
                valid = torch.isfinite(nll) & (amount > 0)
                terms = torch.where(valid, nll, 0.)/amount.clamp_min(3)
                # Train on the matching speech. Keep neighboring modes as explicit negative controls
                # so an unexpected routing error has a limited acoustic effect.
                focus = torch.where(home, 1., .08)*valid
                alignment = (terms.log1p()*focus).sum()/focus.sum().clamp_min(3)
                difference = per_utterance_kl(initial, z, sizes)
                penalty = (torch.where(home, args.weight, .65)*difference).mean()
                risk, error, sd = sampled_mer(z, sizes, texts, speech.pieces, args.draws, args.temperature)
                cost = args.surface_weight*alignment + penalty + risk
                cost.backward()
                norm = torch.nn.utils.clip_grad_norm_(expert.parameters(), 1., error_if_nonfinite=True)
                if not args.preflight:
                    optimizer.step()
                with torch.no_grad():
                    change = (initial.argmax(-1) != z.argmax(-1)).float().sum()/len(waves)
                    totals += torch.stack((error, sd, alignment, difference.mean(), norm, change))
                del z, initial, cost, alignment, penalty, risk
                if step == first+1 or step % 100 == 0 or step == args.steps:
                    print("Step", step, "risk, spread, align, KL, norm, changes",
                          [round(v, 4) for v in (totals/(step-first)).tolist()], "labels", dict(types),
                          "hours", round(seconds/3600, 2), "GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                          "seconds", round(monotonic()-start, 2), flush=True)
                if step % args.save_every == 0 or step == args.steps:
                    draws(stream)
                    if stream.curriculum:
                        print('Dialogue draws including prefetched batches', dict(stream.curriculum.count), flush=True)
                    print("Coverage", step, json.dumps(stream.exposure.summary()), flush=True)
                    if not args.preflight:
                        save(args, step, expert, optimizer)
    finally:
        stream.close()
        draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("pool", "speech", "acoustic", "out", "base", "turns", "additional"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--mode", choices=("mixed", "english"), required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--save-every", type=int, default=900)
    p.add_argument("--seed", type=int, default=38419)
    p.add_argument("--batch", type=int, default=28)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=.00048)
    p.add_argument("--rank", type=int, default=10)
    p.add_argument("--weight", type=float, default=.14)
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.25)
    p.add_argument("--surface-weight", type=float, default=.34)
    curriculum_options(p)
    args = p.parse_args()
    args.shares = (dict(cmn=10., csw=66., en=13., yue=6., regional_cmn=5.) if args.mode == "mixed"
                   else dict(cmn=7., csw=12., en=72., yue=5., regional_cmn=4.))
    train(args)

