#!/usr/bin/env python3
"""Train a shared CTC and keyboard model from observed transcripts and keyboard targets.

Usage: PYTHONPATH=src python scripts/train_ctc_refinement.py --keyboard DIR --acoustic DIR \
  --typing DIR --source-tokenizer FILE --speech DIR --out DIR --steps 32 --preflight
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.ctc_refinement import SenseVoiceFeatures, SpeechRefiner, loss_terms, vary_negative
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream, TypingStream
from train_aligned import shares


def save_keyboard(path, step, keyboard, report):
    state = {k: v.detach().to(device="cpu", dtype=torch.bfloat16)
             if v.ndim >= 2 and not k.endswith(("router.weight", "language_gate.weight"))
             else v.detach().cpu() for k, v in keyboard.state_dict().items()}
    torch.save(dict(spec=keyboard.spec, step=step, model=state, metrics=report),
               path / f"step_{step:06d}.pt")


def save(path, step, keyboard, refiner, report):
    save_keyboard(path, step, keyboard, report)
    torch.save(dict(spec=refiner.spec, step=step, model=refiner.state_dict(),
                    acoustic="SenseVoiceSmall", source="FunASR, Alibaba Group", itn=refiner.itn),
               path / f"refiner_{step:06d}.pt")


def keyboard_loss(model, text, args):
    x, pos, labels = text.batch(args.text_batch, torch.device("cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.net(x, valid=x.ne(0), return_logits=False)
        hidden = out["hidden"].flatten(0, 1).index_select(0, pos)
        logits = model.logits(hidden)
    ce = F.cross_entropy(logits, labels)
    z = torch.logsumexp(logits, -1).square().mean()
    return ce + .03*z + .01*out["aux_loss"], ce.detach()


def train(args, tok, text, speech):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    keyboard = MobileModel.from_checkpoint(args.keyboard / "keyboard.pt", tok).float().to(device)
    acoustic = SenseVoiceFeatures(args.acoustic, tok, device, equivalent=args.equivalent, itn=not args.no_itn)
    teacher = None
    if args.speech_aed:
        from clean_and_distill_phase1 import assert_allowed_teacher_model
        from songyan_omni.ctc_teacher import FrameTeacher
        assert_allowed_teacher_model(str(args.speech_aed))
        teacher = FrameTeacher(args.speech_aed, acoustic, device)
    refiner = SpeechRefiner(keyboard.net.cfg.d_model, experts=args.experts, rank=288//args.experts,
                            use_keyboard=not (args.acoustic_only or args.prompt_only),
                            prompt=args.prompt or args.prompt_only, shortlist=args.shortlist).to(device)
    refiner.itn = not args.no_itn
    if args.prompt_only:
        refiner.requires_grad_(False)
        refiner.voice.requires_grad_(True)
        refiner.prompt.requires_grad_(True)
    groups = [dict(params=[p for p in refiner.parameters() if p.requires_grad], base=args.lr)]
    if args.freeze_keyboard:
        keyboard.eval().requires_grad_(False)
    else:
        groups += [dict(params=[keyboard.embed.weight], base=args.embedding_lr),
                   dict(params=[p for p in keyboard.parameters() if p is not keyboard.embed.weight],
                        base=args.keyboard_lr)]
    params = [p for group in groups for p in group["params"]]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    print("SenseVoiceSmall", len(acoustic.destination), "acoustic rows", len(acoustic.encoder.encoders),
          "encoder blocks plus input and TP blocks", "full attention", "LoRA off", "speech_text_ffn_dim 0")
    print("Trainable", sum(p.numel() for p in params), refiner.spec)
    rng = np.random.default_rng(args.seed+103)
    start = time.monotonic()
    elapsed_audio = 0.
    totals = torch.zeros(8, device=device)
    skipped = utterances = 0
    for step in range(1, args.steps+1):
        opt.zero_grad(set_to_none=True)
        factor = cosine_warmup_lr_scale(step, args.steps, args.warmup, .1)
        for group in groups:
            group["lr"] = group["base"] * factor
        waves, texts, languages, _ = speech.batch()
        if not args.white_only:
            waves = [vary_negative(w, rng) if lang == "silence" else w
                     for w, lang in zip(waves, languages, strict=True)]
        elapsed_audio += sum(len(w) for w in waves) / 16000
        ctc, vad, routing, load, prompt, kd, trust, missed = loss_terms(
            acoustic, refiner, keyboard, waves, texts, languages, detach_prompt=args.lid_only, teacher=teacher)
        utterances += len(waves)
        skipped += missed
        loss = ctc + .25*vad + args.language_weight*routing + .005*load + args.prompt_weight*prompt
        loss = loss + args.aed_weight*kd
        loss.backward()
        key_ce = loss.new_zeros(())
        if not args.freeze_keyboard:
            key, key_ce = keyboard_loss(keyboard, text, args)
            (args.text_weight*key).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        totals += torch.stack([ctc.detach(), vad.detach(), routing.detach(), key_ce, norm, prompt.detach(), kd.detach(), trust.detach()])
        if step in (1, 15) or step % 40 == 0 or step == args.steps:
            avg = (totals / step).tolist()
            elapsed = time.monotonic()-start
            report = dict(step=step, elapsed=round(elapsed, 2), step_s=round(elapsed/step, 4),
                          peak_gb=round(torch.cuda.max_memory_allocated()/1.e9, 3),
                          ctc=round(avg[0], 4), vad=round(avg[1], 4), language=round(avg[2], 4),
                          text=round(avg[3], 4), grad=round(avg[4], 4), hours=round(elapsed_audio/3600, 3),
                          skipped=skipped, utterances=utterances, prompt=round(avg[5], 4),
                          teacher_kl=round(avg[6], 4), teacher_trust=round(avg[7], 4))
            print(json.dumps(report), flush=True)
            if step == 15 or step % 400 == 0 or step == args.steps:
                print("Speech shares", shares(speech.counts), "sources", dict(speech.sources), flush=True)
                print("Mixed speech", speech.mix_stats(), flush=True)
                if teacher:
                    print("AED", dict(teacher.stats), flush=True)
                if not args.freeze_keyboard:
                    print("Typing shares", shares(text.counts), flush=True)
        if not args.preflight and (step == args.steps or step % args.save_every == 0):
            save(args.out, step, keyboard, refiner, report)


def main(args):
    print(args, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    tok = SongyanUnifiedTokenizer.load(args.keyboard / "tokenizer.json")
    original = SongyanUnifiedTokenizer.load(args.source_tokenizer)
    text = TypingStream(args.typing, seed=args.seed, token_limit=6144, retokenize=(original, tok))
    mix = dict(zip(("cmn", "csw", "en", "regional_cmn", "yue"), args.speech_shares, strict=True))
    speech = SpeechStream(args.speech, args.batch, seed=args.seed, workers=args.workers, silence=.12,
                          concat=.1, hotwords=0., limit_seconds=18., dense_csw=.4,
                          speech_shares=mix, supplement=args.supplement,
                          supplement_rate=args.supplement_rate, alternates=args.alternates)
    try:
        train(args, tok, text, speech)
    finally:
        speech.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("keyboard", "source-tokenizer", "acoustic", "typing", "speech", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--steps", required=True, type=int)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--experts", type=int, choices=[1, 3], default=3)
    p.add_argument("--acoustic-only", action="store_true")
    p.add_argument("--shortlist", action="store_true", help="Optimize edits over plausible acoustic choices.")
    p.add_argument("--prompt", action="store_true", help="Learn language cues at the encoder input.")
    p.add_argument("--prompt-only", action="store_true", help="Learn the prompt and speech detector with a zero correction.")
    p.add_argument("--lid-only", action="store_true", help="Use only language labels to update the utterance router.")
    p.add_argument("--prompt-weight", type=float, default=.25)
    p.add_argument("--speech-aed", type=Path)
    p.add_argument("--aed-weight", type=float, default=.2)
    p.add_argument("--white-only", action="store_true")
    p.add_argument("--no-itn", action="store_true", help="Train with the literal transcription prompt.")
    p.add_argument("--equivalent", action="store_true", help="Allow equivalent forms in CTC training.")
    p.add_argument("--freeze-keyboard", action="store_true")
    p.add_argument("--lr", type=float, default=.0004)
    p.add_argument("--embedding-lr", type=float, default=.00006)
    p.add_argument("--keyboard-lr", type=float, default=.000012)
    p.add_argument("--language-weight", type=float, default=.08)
    p.add_argument("--text-weight", type=float, default=.35)
    p.add_argument("--speech-shares", type=float, nargs=5, default=[25, 31, 24, 5, 15])
    p.add_argument("--warmup", type=int, default=140)
    p.add_argument("--save-every", type=int, default=1200)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--text-batch", type=int, default=192)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--supplement", type=Path)
    p.add_argument("--supplement-rate", type=float, default=0.)
    p.add_argument("--alternates", type=Path)
    p.add_argument("--seed", type=int, default=764019)
    main(p.parse_args())
