#!/usr/bin/env python3
"""Teach a small projection to use the multilingual speech backbone for English.

Usage: python scripts/train_shared_readout.py --pool pool --acoustic sense_small --source experts/funCTC \
    --base turnRouted/step_001400.pt --frozen-route temporalRoute/step_002000.pt phraseDepth/step_007500.pt \
    --duration activeDepth/step_001000.pt --model experts/cohere2nano --books approvedBooks \
    --speeches vpApproved --data sourceDev --parliament parliament --out sharedEnglish
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic

import torch

from probe_encoder_transfer import Transfer
from profile_conformer_speech import development
from songyan_omni.acoustic_blend import source_weights
from songyan_omni.speech_bridge import SpeechBridge
from songyan_omni.speech_mode import UpperExpert
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import Batches, snapshot
from train_shared_speech import frozen_routing
from train_speech_bridge import REVISION, TranscriptionGuide, feedback, losses, validate
from train_speech_mode import load_trunk


@contextmanager
def speech_routes(args):
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    encoder = draft.speech.encoder
    Transfer(draft.speech, source_weights(args.source)).apply(1, 50, .25)
    extra = torch.load(args.duration, map_location="cpu", weights_only=True, mmap=True)
    duration = UpperExpert.from_shared(encoder, 10, extra).cuda().eval().requires_grad_(False)
    print("Duration", extra["step"], "rank", extra["spec"]["rank"], "transfer 1:50 at 25%", flush=True)
    args.expert_after = 50
    with trunk.attach(encoder) as traces, frozen_routing(encoder, args) as conversation:
        def begin(_, inputs):
            nonlocal gains
            # Native recognition counts speech frames only, excluding the four queries.
            gains = ((inputs[1].float()-4)*.006-1).clamp(0, 1)
            traces.clear()

        gains = None
        handle = encoder.register_forward_pre_hook(begin)
        try:
            with duration.install(encoder, lambda: gains):
                yield draft, duration, conversation
        finally:
            handle.remove()
            draft.close()


@contextmanager
def fixed_speech(args):
    with speech_routes(args) as (draft, _, _):
        yield draft


@torch.no_grad()
def calibrate_channels(bridge, guide, batches):
    def collect():
        for step in (1, 2, 3, 6, 7, 8, 13, 25):
            waves, _, _ = batches.read(step)
            data = guide.inputs(waves)
            target, states = guide.reference(data, bridge.retain)
            mask = target.attention_mask.bool()
            if step in (1, 3):
                replay = guide.complete(states, mask, bridge.retain)
                torch.testing.assert_close(replay[mask], target.last_hidden_state[mask], rtol=.001, atol=1.e-5)
            yield states, mask

    bridge.fit_channels(collect())
    retained = guide.net.model.encoder.layers[-bridge.retain:]
    print("Replayed short and long audio", len(retained), "blocks", sum(p.numel() for p in retained.parameters()),
          "residual scale", bridge.scale.min().item(), bridge.scale.mean().item(), bridge.scale.max().item(),
          flush=True)


def run(args):
    started = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    settings = {k: v for k, v in vars(args).items() if k not in ("resume", "until")}
    if not args.attention_weight:
        del settings["attention_weight"]
    if not args.feedback_every:
        del settings["feedback_every"]
    if not args.retain:
        del settings["retain"]
    if not args.initialize:
        del settings["initialize"]
    cfg = json.dumps(settings, default=str, indent=2)
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out/"config.json"
    if args.resume:
        if json.loads(config.read_text()) != json.loads(cfg):
            raise ValueError("Reuse the original sources, speech backbone and training options.")
    else:
        with config.open("x") as f:
            f.write(cfg)
    batches = Batches(args)
    guide = TranscriptionGuide(args.model)
    with fixed_speech(args) as draft:
        bridge = SpeechBridge(args.width, args.layers, retain=args.retain).cuda()
        if args.retain and not (args.resume or args.initialize):
            calibrate_channels(bridge, guide, batches)
        trainable = sum(p.numel() for p in bridge.parameters())
        spec = dict(**bridge.spec, encoder_window_mode="full", encoder_lora_active=False,
                    speech_text_ffn_dim=0, base_layers=70, revision=REVISION,
                    transfer=(1, 50, .25), input_depths=(16, 32, 50, 70), language="en")
        print("Fixed audio and decoder", spec, "learned", trainable, "free/total", torch.cuda.mem_get_info(), flush=True)
        schedule = dict(steps=args.steps, lr=args.lr, warmup=args.warmup, decoder_weight=args.decoder_weight)
        if args.attention_weight:
            schedule["attention_weight"] = args.attention_weight
        if args.feedback_every:
            schedule["feedback_every"] = args.feedback_every
        if args.initialize and not args.resume:
            initial = torch.load(args.initialize, map_location="cpu", weights_only=True)
            if initial["spec"] != spec:
                raise ValueError("The projection was trained on a different acoustic model")
            bridge.load_state_dict(initial["model"])
            print("Initialized", args.initialize, initial["step"], "fresh optimizer", flush=True)
            del initial
        opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, betas=(.9, .97), weight_decay=.02, fused=True)
        start = 0
        if args.resume:
            z = torch.load(args.resume, weights_only=True, map_location="cpu")
            if (z["spec"], z["schedule"], z["seed"], z["batch"]) != (spec, schedule, args.seed, args.batch):
                raise ValueError("Restore the same projection and training schedule.")
            bridge.load_state_dict(z["model"])
            opt.load_state_dict(z["optimizer"])
            start = z["step"]
            torch.set_rng_state(z["rng"])
            torch.cuda.set_rng_state(z["gpu_rng"])
            print("Restored", start, len(opt.state), flush=True)
        end = args.until or args.steps
        if not start < end <= args.steps:
            raise ValueError("Check initial and final steps.")
        samples = None
        stats = defaultdict(list)
        counts = Counter()
        seconds = 0.
        with ThreadPoolExecutor(3) as workers:
            queue = {s: workers.submit(batches.read, s) for s in range(start+1, min(end, start+3)+1)}
            for step in range(start+1, end+1):
                waves, texts, sources = queue.pop(step).result()
                if step+3 <= end:
                    queue[step+3] = workers.submit(batches.read, step+3)
                counts.update(sources)
                seconds += sum(map(len, waves))/16000
                lr = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                # Exercise decoder gradients before the first checkpoint. Ramp up
                # the text loss as the predicted feature distribution stabilizes.
                weight = min(1., step/args.warmup)*args.decoder_weight
                if args.feedback_every and step % args.feedback_every == 0:
                    align, seq, meters = feedback(bridge, guide, draft, waves,
                                                  attention_weight=args.attention_weight)
                else:
                    align, seq, meters = losses(bridge, guide, draft, waves, texts, True,
                                                attention_weight=args.attention_weight)
                loss = align + weight*seq
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                for k, v in dict(meters, norm=norm, loss=loss).items():
                    stats[k].append(v.detach())
                if step <= start+3 or step % 50 == 0 or step == end:
                    means = {k: round(torch.stack(v).mean().item(), 5) for k,v in stats.items()}
                    stats.clear()
                    print("Step", step, means, "lr", round(lr, 7), "hours", round(seconds/3600, 3),
                          "seen", dict(counts), "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 3),
                          "elapsed", round(monotonic()-started, 2), flush=True)
                if step % args.save_every == 0 or step == end:
                    snapshot(args, step, bridge, opt, spec, schedule)
                if step % args.validate_every == 0 or step == args.steps:
                    if samples is None:
                        samples = [pair for pair,_ in development(args)]
                    validate(bridge, draft, guide, samples, step, check=step == args.validate_every)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "source", "base", "duration", "model", "books", "out", "data", "parliament", "speeches"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--frozen-route", nargs=2, type=Path, required=True)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--retain", type=int, default=0, choices=range(24),
                        help="Keep the last N frozen Conformer blocks between the bridge and decoder")
    parser.add_argument("--attention-weight", type=float, default=0.)
    parser.add_argument("--feedback-every", type=int, default=0,
                        help="Replace every Nth labelled update with independent feedback on generated prefixes")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--until", type=int)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--lr", type=float, default=.0012)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--decoder-weight", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=92114)
    args = parser.parse_args()
    if args.feedback_every and (args.feedback_every < 2 or not args.initialize):
        parser.error("Use labelled batches between feedback steps and supply a trained readout.")
    run(args)
