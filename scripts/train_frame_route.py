#!/usr/bin/env python3
"""Fit and compare intermediate and last-layer language gates on frozen audio features.

Usage: PYTHONPATH=src python scripts/train_frame_route.py --keyboard DIR --acoustic DIR --speech DIR --out DIR --steps 32 --preflight
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import torch

from songyan_omni.acoustic_alignment import frame_language_loss
from songyan_omni.ctc_equivalence import spoken_word_starts
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps, FrameRoute, pair_loss, target_frames, focus_passages
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream
from train_aligned import shares


def train(args, stream):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.keyboard / "tokenizer.json")
    base = torch.load(args.keyboard/"keyboard.pt", map_location="cpu", weights_only=True)
    print("Frozen keyboard", base["step"], base["spec"])
    del base
    speech = SenseVoiceFeatures(args.acoustic, tok, device, itn=False)
    depth = sum(len(layers) for layers in (speech.encoder.encoders0, speech.encoder.encoders, speech.encoder.tp_encoders))
    print("Frozen SenseVoiceSmall", depth, speech.weight.shape, "full attention, LoRA off, speech_text_ffn_dim 0")
    taps = AcousticTaps(speech.encoder, (16, 32, 50))
    heads = torch.nn.ModuleDict(dict(middle=FrameRoute(), final=FrameRoute((depth,)))).to(device)
    if args.switch_windows:
        heads["whole"] = deepcopy(heads["middle"])
    print("Trainable", {k:sum(p.numel() for p in h.parameters()) for k,h in heads.items()})
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, betas=(.9, .98), fused=True)
    start, seconds = time.monotonic(), 0.
    matched = torch.zeros(2, device=device)
    totals = torch.zeros(len(heads)+4, device=device)
    supervised = torch.zeros(3, device=device)
    for step in range(1, args.steps+1):
        waves, texts, languages, _ = stream.batch()
        seconds += sum(map(len, waves))/16000
        if args.word_starts:
            texts = [spoken_word_starts(s) for s in texts]
        with torch.no_grad():
            hidden, _, sizes, _ = speech.encode(waves)
            taps.states[depth] = hidden
            target, pairs = target_frames(speech, hidden, sizes, texts, languages, contrast=args.contrast)
            whole = target
            if args.switch_windows:
                focus = [items[0].get("focus") for items in stream.current_records]
                target = focus_passages(target, focus, sizes, [len(w) for w in waves])
                selected = torch.tensor([bool(x) for x in focus], device=device)
                supervised += torch.stack([whole[selected,:,1].sum(), target[selected,:,1].sum(), target[selected].sum()])
            if pairs is not None:
                mass = (pairs[3]*(pairs[2].abs() <= 6.)[:, None]).sum(0)
                matched += mass
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, min(60,args.steps//5), .1)
        losses = []
        for name, head in heads.items():
            logits = head(taps.states, sizes)
            loss = frame_language_loss(logits, whole if name == "whole" else target)
            if args.contrast:
                loss = .15*loss + pair_loss(logits, pairs)
            losses.append(loss)
        sum(losses).backward()
        if args.switch_windows:
            # The control never changes the gradient scale of the other gate.
            norm = torch.stack([torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                                for head in heads.values()]).max()
        else:
            norm = torch.nn.utils.clip_grad_norm_(heads.parameters(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        totals += torch.stack([x.detach() for x in losses] + [norm, *target.sum((0,1))])
        if step in (1, 16, args.steps) or step % 100 == 0:
            middle, final, *extra, grad, cmn, en, yue = (totals/step).tolist()
            report = dict(step=step, elapsed=round(time.monotonic()-start,2), peak_gb=round(torch.cuda.max_memory_allocated()/1e9,3),
                          hours=round(seconds/3600,3), middle=round(middle,4), final=round(final,4), grad=round(grad,3),
                          matched=[round(v) for v in matched.tolist()], aligned_per_batch=[round(v,2) for v in (cmn,en,yue)])
            if extra:
                raw, weighted, total = supervised.tolist()
                report["whole"] = round(extra[0], 5)
                report["focused_english_pct"] = [round(100*x/max(total,1.),2) for x in (raw,weighted)]
            print(json.dumps(report), flush=True)
            print("Speech shares", shares(stream.counts), "mixed", stream.mix_stats())
        if not args.preflight and (step == args.steps or step % args.save_every == 0):
            torch.save(dict(step=step, spec={k: h.spec for k,h in heads.items()}, model=heads.state_dict(),
                            info="SenseVoiceSmall, FunASR team at Alibaba, literal text"),
                       args.out / f"route_{step:06d}.pt")
    taps.close()


def main(args):
    args.out.mkdir(parents=True)
    (args.out/"run.json").write_text(json.dumps(vars(args), default=str))
    rates = dict(cmn=22, csw=40, en=20, regional_cmn=5, yue=13)
    stream = SpeechStream(args.speech, args.batch, workers=args.workers, seed=args.seed, silence=0.,
                          concat=0. if args.switch_windows else .1, hotwords=0., dense_csw=.35,
                          limit_seconds=18., speech_shares=rates, switch_windows=args.switch_windows)
    try:
        train(args, stream)
    finally:
        stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("keyboard", "acoustic", "speech", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--switch-windows", type=Path)
    p.add_argument("--word-starts", action="store_true")
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--save-every", type=int, default=600)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--seed", type=int, default=624912)
    main(p.parse_args())
