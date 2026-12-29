#!/usr/bin/env python3
"""Train foldable acoustic attention updates on the fixed transcript corpus.

Usage: PYTHONPATH=src python scripts/train_acoustic_adapters.py --speech DIR --keyboard DIR \
    --acoustic DIR --route FILE --out DIR --steps 32 --preflight
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.attention_adaptation import AttentionAdapters, acoustic_layers
from songyan_omni.ctc_equivalence import spoken_word_starts
from songyan_omni.ctc_refinement import SenseVoiceFeatures, correction_loss
from songyan_omni.frame_route import focus_passages
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream
from train_aligned import shares


def train(args, stream):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    for name, path in (("keyboard", args.keyboard/"keyboard.pt"), ("route", args.route)):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        print("Frozen", name, payload["step"], payload["spec"])
        del payload
    speech = SenseVoiceFeatures(args.acoustic, tok, device, equivalent=True, itn=False)
    layers = acoustic_layers(speech.encoder, args.depths)
    updates = AttentionAdapters(speech.encoder, args.rank, args.bayesian, paths=layers).to(device)
    spec = dict(encoder_window_mode="full", encoder_lora_active=True, speech_text_ffn_dim=0,
                depth=1+len(speech.encoder.encoders)+len(speech.encoder.tp_encoders),
                readout=list(speech.weight.shape), rank=args.rank, depths=args.depths,
                bayesian=args.bayesian, parameters=sum(p.numel() for p in updates.parameters()))
    print("SenseVoiceSmall", spec, flush=True)
    opt = torch.optim.AdamW(updates.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    start, seconds, skipped = monotonic(), 0., 0
    totals = torch.zeros(3, device=device)
    for step in range(1, args.steps+1):
        waves, texts, _, _ = stream.batch()
        seconds += sum(map(len, waves))/16000
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, min(100, args.steps//5), .1)
        hidden, _, sizes, _ = speech.encode(waves)
        if args.switch_windows:
            # Keep the exact CTC objective and alignment on the whole transcript.
            # Redistribute its acoustic gradient without dropping either neighbour.
            spans = [parts[0].get("focus") for parts in stream.current_records]
            valid = torch.arange(hidden.size(1), device=device)[None, :] < torch.tensor(sizes, device=device)[:, None]
            gains = focus_passages(valid.float().unsqueeze(-1), spans, sizes, [len(w) for w in waves])
            hidden.register_hook(lambda grad: grad * gains)
        if args.word_starts:
            texts = [spoken_word_starts(s) for s in texts]
        labels, keep = speech.targets(texts, sizes)
        skipped += len(texts)-len(keep)
        logits = speech.logits(hidden[keep])
        hard = correction_loss(logits, labels, [sizes[i] for i in keep], speech.equivalent, robust=True)
        kl = updates.divergence() if args.bayesian else hard.new_zeros(())
        (hard + .01*kl).backward()
        del hidden, logits
        norm = torch.nn.utils.clip_grad_norm_(updates.parameters(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        totals += torch.stack((hard.detach(), norm, kl.detach()))
        if step in (1, 16, args.steps) or not step % 50:
            avg, grad, reg = (totals/step).tolist()
            print(json.dumps(dict(step=step, elapsed=round(monotonic()-start,2), loss=round(avg,5),
                                  grad=round(grad,4), kl=round(reg,6), hours=round(seconds/3600,2),
                                  skipped=skipped, peak_gb=round(torch.cuda.max_memory_allocated()/1.e9,3))),
                  flush=True)
            print("Speech shares", shares(stream.counts), "mixed", stream.mix_stats())
        if not args.preflight and (step == args.steps or not step % args.save_every):
            torch.save(dict(step=step, spec=spec, paths=updates.paths, adapter=updates.state_dict()),
                       args.out / f"attention_{step:06d}.pt")


def main(args):
    args.out.mkdir(parents=True)
    (args.out/"run.json").write_text(json.dumps(vars(args), default=str))
    stream = SpeechStream(args.speech, args.batch, workers=args.workers, seed=args.seed, silence=0.,
                          concat=0. if args.switch_windows else .13, dense_csw=.25,
                          switch_windows=args.switch_windows, edge_jitter=args.edge_jitter, limit_seconds=21.,
                          hotwords=0., speech_shares=dict(cmn=25,csw=35,regional_cmn=6,yue=14,en=20))
    try:
        train(args, stream)
    finally:
        stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("speech", "keyboard", "acoustic", "route", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=list(range(24, 61, 4)))
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=.0003)
    p.add_argument("--edge-jitter", type=float, default=0.)
    p.add_argument("--seed", type=int, default=8372)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--bayesian", action="store_true")
    p.add_argument("--switch-windows", type=Path)
    p.add_argument("--word-starts", action="store_true")
    main(p.parse_args())
