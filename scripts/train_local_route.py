#!/usr/bin/env python3
"""Train the local speech router against human transcripts while keeping both acoustic paths fixed.

Usage: python scripts/train_local_route.py --pool pool --acoustic sense_small --speech readSpeech \
    --base turnRouted/step_001400.pt --expert phraseDepth/step_007500.pt \
    --router temporalRoute/step_002000.pt --turns shortTurns/readSpeech_turns.jsonl.gz \
    --additional turnRealPlus --dialogue realDialogue --sustained connectedSeries/combined.jsonl.gz \
    --continuous uncutTraining fastContinuous englishContinuous --narration readConnected --out localFit --preflight
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from songyan_omni.depth_training import perturb_features
from songyan_omni.routed_acoustic import acoustic_forward, language_targets, sampled_mer
from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert, varying_expert
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_prefix_ctc import draws
from train_routed_acoustic import save
from train_shared_speech import LongTurns, restore, supervision
from train_speech_mode import load_trunk


def neighbourhoods(occupancy, sizes, yue, regional):
    """A mixed neighbourhood needs both scripts in the reference, not just one borrowed word far away."""
    # Count CTC occupancy within the same window used by the inference gate.
    mass = F.avg_pool1d(occupancy.transpose(1, 2), 81, stride=1, padding=40)*81
    han, latin = mass.unbind(1)
    valid = (torch.arange(han.size(1), device=han.device)[None] < sizes[:, None]) & (han+latin > .5)
    mixed = (han > .4) & (latin > .4)
    classes = torch.where(latin > han, 2, 1)
    classes = torch.where(mixed | regional[:, None], 0, classes)
    return torch.where(yue[:, None], 3, classes).masked_fill(~valid, -1)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.31)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    speech = draft.speech
    graph = SurfaceCTC(speech.pieces, partial_han=True)
    state = torch.load(args.router, map_location="cpu", weights_only=True)
    gate = EarlySpeechMode.restore(state).train().cuda()
    source = torch.load(args.expert, weights_only=True, map_location="cpu")
    expert = UpperExpert.from_shared(speech.encoder, gate.depth, source).cuda().requires_grad_(False).eval()
    print("Local training starting weights", state["step"], gate.spec, "fixed", source["step"],
          "rank", source["spec"]["rank"], "projections", len(expert.keys),
          "trainable", sum(p.numel() for p in gate.parameters()), flush=True)
    del source, state
    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.02, fused=True)
    first = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        restore(gate, opt, args, saved)
        first = saved["step"]
    stream = LongTurns(args, first)
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=args.resume is not None)
        (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    elapsed = monotonic()
    hours = 0.
    total = torch.zeros(6, device="cuda")
    try:
        with trunk.attach(speech.encoder) as routes, varying_expert(speech.encoder, expert, gate) as bank:
            perturb_features(speech.frontend, args.mask)
            for step in range(first+1, args.steps+1):
                waves, texts, languages, _ = stream.batch()
                hours += sum(map(len, waves))/57600000
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .08)
                routes.clear()
                z, sizes, _, _ = acoustic_forward(draft, waves)
                align, valid = supervision(graph, z, sizes, texts)
                risk, error, _ = sampled_mer(z, sizes, texts, speech.pieces, args.draws, args.temperature)
                truth = language_targets(speech, z.detach(), sizes, texts, languages)
                labels = neighbourhoods(truth, torch.tensor(sizes, device="cuda"),
                                        torch.tensor([lang == "yue" for lang in languages], device="cuda"),
                                        torch.tensor([any(r.get("is_regional", False) for r in group)
                                                      for group in stream.current_records], device="cuda"))
                costs = F.cross_entropy(bank["scores"].transpose(1, 2), labels, ignore_index=-1, reduction="none")
                script = (costs.sum(1)/(labels != -1).sum(1).clamp_min(1)).mean()
                loss = align + args.weight*risk + args.gate_weight*script
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
                with torch.no_grad():
                    total += torch.stack((error, align, valid, script, bank["gain"][:, 0].mean(), norm))
                if not args.preflight:
                    opt.step()
                elif norm.item() == 0:
                    raise RuntimeError("No gradient reached the acoustic router")
                bank.clear()
                del z, loss, risk, script, align, costs, truth
                if step in (first+1, args.steps) or step % 100 == 0:
                    print("Local training step", step, "risk,align,valid,script,gain,norm",
                          [round(v, 5) for v in (total/(step-first)).tolist()], "hours", round(hours, 2),
                          "GiB", round(torch.cuda.max_memory_allocated()/2**30, 3),
                          "elapsed", round(monotonic()-elapsed, 2), flush=True)
                if args.preflight:
                    for _ in range(127):
                        stream.batch()
                    draws(stream)
                    print("Local training exposure", stream.mix["over_22s"], "of", stream.mix["utterances"],
                          dict(stream.sustained.count), flush=True)
                    break
                if step % args.save_every == 0 or step == args.steps:
                    draws(stream)
                    print("Coverage", step, json.dumps(stream.exposure.summary()), flush=True)
                    save(args, step, gate, opt)
    finally:
        stream.close()
        draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "speech", "acoustic", "base", "router", "expert", "turns", "additional", "dialogue",
                "sustained", "narration", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--continuous", metavar="DIR", nargs="+", required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--save-every", type=int, default=900)
    p.add_argument("--lr", type=float, default=.00018)
    p.add_argument("--gate-weight", type=float, default=.025)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--seed", type=int, default=56183)
    p.set_defaults(shares=dict(cmn=27., csw=33., en=16., yue=15., regional_cmn=9.),
                   warmup=140, whole_turns=True, turn_rate=.28, mask=.25, workers=4,
                   dialogue_after=0, dialogue_mix=.08, dialogue_en=.022, book_share=.13,
                   sustained_batch=9, sustained_rate=.25, narration_share=.20,
                   draws=12, temperature=1.25, weight=.22)
    train(p.parse_args())
