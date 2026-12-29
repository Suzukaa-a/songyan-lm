#!/usr/bin/env python3
"""Use acoustic summaries to predict which expert will reduce edits.

Usage: python scripts/train_expert_utility.py --pairs acousticUtility --out utilityGate \
    --experiment lectureTransfer --data sourceDev --dev /dev/shm/songyan/zhValidation \
    --golden public_eval --fleurs /dev/shm/songyan/fleurs --until 24
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from audit_expert_value import controlled_route, corpus, evaluate, fixed
from prepare_expert_utility import BRANCHES
from songyan_omni.expert_utility import ExpertUtility, learned_policy, paired_objective
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot


def observations(args):
    directory = args.pairs
    info = json.loads((directory/"config.json").read_text())
    if tuple(info["paths"]) != BRANCHES or info["experiment"] != str(args.experiment):
        raise ValueError("Measurements must use the same experts and recording pool")
    blocks = []
    for start in range(0, info["batches"], 32):
        with np.load(directory/f"part_{start:06d}.npz", allow_pickle=False) as data:
            blocks.append(dict(data))
    joined = {k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    print("Inputs", len(joined["features"]), "languages", dict(Counter(joined["group"].tolist())), flush=True)
    diff = joined["errors"][:, 1:]-joined["errors"][:, :1]
    print("Alternatives", BRANCHES[1:], "improve", (diff < 0).sum(0).tolist(),
          "worsen", (diff > 0).sum(0).tolist(), "edit changes", diff.sum(0).tolist(), flush=True)
    return joined["group"], [torch.as_tensor(joined[key], device="cuda") for key in ("features", "errors", "units")]


def validate(args, checkpoints):
    cfg, cases = corpus(args)
    with controlled_route(cfg) as (draft, state, gate):
        before = evaluate(draft, state, cases, fixed, 24)
        np.savez(args.out/"dev_000000.npz", **before)
        for path in checkpoints:
            data = torch.load(path, map_location="cpu", weights_only=True)
            model = ExpertUtility(**data["spec"]["net"]).cuda().eval()
            model.load_state_dict(data["model"])
            policy = learned_policy(model, gate, args.margin)
            updated = evaluate(draft, state, cases, policy, 24)
            step = data["step"]
            np.savez(args.out/f"dev_{step:06d}.npz", **updated)
            delta = {k:round(float((v-before[k]).mean()), 4) for k,v in updated.items()}
            print("Development changes", step, delta, flush=True)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.18)
    start = monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    labels, (features, errors, units) = observations(args)
    net = ExpertUtility(hidden=args.hidden).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.04, fused=True)
    first = 0
    last = args.until or args.steps
    spec = dict(net=net.spec, parent=str(args.experiment), input_depth=10, paths=list(BRANCHES),
                encoder_window_mode="full", encoder_lora_active=True, speech_text_ffn_dim=0,
                frozen_experts=True, version=1)
    plan = dict(lr=args.lr, steps=args.steps, warmup=args.warmup, batch=args.batch, margin=args.margin)
    config = args.out/"config.json"
    settings = dict(schedule=plan, spec=spec, pairs=str(args.pairs), seed=args.seed,
                    count=len(labels), save_every=args.save_every)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (settings != json.loads(config.read_text()) or spec != saved["spec"]
                or saved["schedule"] != plan or saved["seed"] != args.seed):
            raise ValueError("Resume with the original acoustic features and optimizer schedule")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"])
        first = saved["step"]
        print("Restored", first, len(opt.state), "Adam states", flush=True)
    else:
        with config.open("x") as f:
            json.dump(settings, f, indent=2)
        net.center.copy_(features.mean(0))
        net.scale.copy_(features.std(0).clamp_min(.01).reciprocal())
    if not first < last <= args.steps:
        raise ValueError("Choose a later step")
    reports, selected, observed = [], [], Counter()
    for step in range(first+1, last+1):
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .1)
        index = torch.randint(len(labels), (args.batch,), device="cuda")
        if step <= first+24:
            observed.update(labels[index.cpu().numpy()].tolist())
        opt.zero_grad(set_to_none=True)
        loss = paired_objective(net(features[index]), errors[index], units[index])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        reports.append(torch.stack((loss.detach(), norm)))
        if step == last or step % 200 == 0 or step == first+24:
            print("Utility step", step, torch.stack(reports).mean(0).tolist(), "initial draws", dict(observed),
                  "peak", round(torch.cuda.max_memory_allocated()/2**30, 4),
                  "seconds", round(monotonic()-start, 2), flush=True)
            reports.clear()
        if step % args.save_every == 0 or step == last:
            snapshot(args, step, net, opt, spec, plan)
            if step % args.save_every == 0 or step == args.steps:
                selected.append(args.out/f"step_{step:06d}.pt")
    if selected:
        validate(args, selected)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pairs", "out", "experiment", "data", "dev", "golden", "fleurs"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--until", type=int)
    p.add_argument("--lr", type=float, default=.0015)
    p.add_argument("--margin", type=float, default=.1)
    for key, value in (("seed", 5724), ("hidden", 32), ("batch", 256), ("steps", 2400), ("warmup", 80),
                       ("save-every", 800), ("limit", 320)):
        p.add_argument("--"+key, type=int, default=value)
    run(p.parse_args())
