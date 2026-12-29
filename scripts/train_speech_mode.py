#!/usr/bin/env python3
"""Learn which upper acoustic branch to run. Neither split identity nor text is input at inference.

Usage: python scripts/train_speech_mode.py --pool pool --acoustic sense_small --speech readSpeech \
    --turns shortTurns/readSpeech_turns.jsonl.gz --base turnRouted/step_001400.pt --out speechMode
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from songyan_omni.golden import load_clips
from songyan_omni.routed_acoustic import SpeechExperts
from songyan_omni.speech_mode import SpeechMode, speech_mode
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import read_record
from train_deliberation import load_models, validation
from train_prefix_ctc import draws
from train_routed_acoustic import TurnStream, save
from songyan_omni.speech_curriculum import curriculum_options


def load_trunk(pool, acoustic, checkpoint):
    draft = load_models(pool, acoustic)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    trunk = SpeechExperts(**data["spec"])
    trunk.load_state_dict(data["model"])
    print("Shared trunk", data["step"], trunk.spec, "Adam entries", len(data["optimizer"]["state"]),
          "encoder: full attention, FFN 2048, no LoRA", flush=True)
    return draft, trunk.eval().cuda().requires_grad_(False)


def predict(draft, gate, waves, routes):
    routes.clear()
    with torch.no_grad():
        _, _, sizes, _ = draft.speech.encode(waves)
    return gate(draft.taps.states[50], sizes)


@torch.inference_mode()
def check(rows, draft, gate, routes, load, tag, batch=32):
    confusion = torch.zeros(3, 3, dtype=torch.int64)
    tag_counts = defaultdict(lambda: [0, 0, 0])
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(rows), batch):
            part = rows[i:i+batch]
            waves = list(pool.map(load, part))
            chosen = predict(draft, gate, waves, routes).argmax(-1).tolist()
            for row, choice in zip(part, chosen, strict=True):
                label, group = (row.text, row.split) if hasattr(row, "text") else (row["text"], row["group"])
                confusion[speech_mode(label), choice] += 1
                tag_counts[group][choice] += 1
    recall = confusion.diag()/confusion.sum(1).clamp_min(1)
    precision = confusion.diag()/confusion.sum(0).clamp_min(1)
    print(tag, "confusion", confusion.tolist(), "precision", precision.numpy().round(3).tolist(),
          "recall", recall.numpy().round(3).tolist(), flush=True)
    print(tag, "choices", dict(tag_counts), flush=True)


def run(args):
    torch.manual_seed(args.seed)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    samples = TurnStream(args)
    gate = SpeechMode().cuda()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=.02, fused=True)
    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps({k: v for k, v in vars(args).items() if k != "golden"}, default=str, indent=2))
    print("Mode parameters", sum(p.numel() for p in gate.parameters()), flush=True)
    start = monotonic()
    metrics = torch.zeros(2, device="cuda")
    target = Counter()
    try:
        with trunk.attach(draft.speech.encoder) as routes:
            for step in range(1, args.steps+1):
                waves, texts, _, _ = samples.batch()
                classes = [speech_mode(t) for t in texts]
                target.update(classes)
                y = torch.as_tensor(classes, device="cuda")
                logits = predict(draft, gate, waves, routes)
                cost = F.cross_entropy(logits, y)
                optimizer.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, 35, .12)
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
                if not args.preflight:
                    optimizer.step()
                metrics += torch.stack((cost.detach(), (logits.argmax(1)==y).float().mean()))
                if step in (1, args.steps) or step%200 == 0:
                    print("Step", step, "cost, accuracy", (metrics/step).tolist(), "counts", target,
                          "GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                          "seconds", round(monotonic()-start, 2), flush=True)
            draws(samples)
            if not args.preflight:
                save(args, step, gate, optimizer)
                gate.eval()
                dev = validation(args.speech, 2000)
                check(dev, draft, gate, routes, lambda r: read_record(args.speech, r), "dev")
                if args.golden:
                    clips = load_clips(args.golden)
                    check(clips, draft, gate, routes, lambda c: c.load(), "evaluation")
    finally:
        samples.close()
        draft.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "speech", "acoustic", "out", "base", "turns"):
        p.add_argument("--"+name, type=Path, required=True)
    curriculum_options(p)
    p.add_argument("--golden", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=48261)
    p.add_argument("--batch", type=int, default=36)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=.002)
    p.set_defaults(additional=None, shares=dict(cmn=22., csw=35., en=24., regional_cmn=6., yue=13.))
    run(p.parse_args())

