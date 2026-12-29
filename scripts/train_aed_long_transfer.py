#!/usr/bin/env python3
"""Compare labelled, two-teacher and three-teacher W4 speech training.

Usage: python scripts/train_aed_long_transfer.py --root restored --data features --out experiment --arm gold

The restored layout contains public/model.pth.tar, pool/{trainer.zip,calEnc24.pt,
step_001600.pt,batchNNN.zip} and checkpoints/routedRisk384.pt. --data contains
only supervised training shards. The two distillation arms also read teacher
tokens matched by sample ID. All three arms use the same recordings and order.
With --contrasts, every arm anchors the frozen recognizer. Gold uses all labelled
confusions, duo keeps those confirmed by the long-form teacher and trio accepts
either long-form or English confirmation. With --balanced-contrast, average
each recording's selected mistakes by their weight and retain a small full
transcript loss. Short replay is unchanged. Use --fused for CUDA with Triton.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import io
import json
import math
from pathlib import Path
import random
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


LANGS = ("csw", "cmn", "en", "yue", "regional_cmn")


def read_features(z):
    frames = torch.from_numpy(z["features"]).view(torch.bfloat16)
    sizes = torch.from_numpy(z["lengths"]).long()
    waves = frames.split(sizes.tolist())
    labels = torch.from_numpy(z["tokens"]).long()
    return waves, labels, z["group"]


def long_shard(path):
    with np.load(io.BytesIO(path.read_bytes())) as z:
        frames, labels, tags = read_features(z)
        return [(x, y[y != -100], int(t), key)
                for key, t, x, y in zip(z["ids"].tolist(), tags, frames, labels, strict=True)]


def long_batches(directory, rng, batch_size, readers):
    groups = {}
    keys = set()
    # Keep the order independent of remote file latency.
    for shard in readers.map(long_shard, sorted(directory.glob("*.npz"))):
        for row in shard:
            if row[3] in keys:
                raise ValueError("Duplicate recording in training pool")
            keys.add(row[3])
            groups.setdefault(row[2], []).append(row)
    batches = []
    for pool in groups.values():
        rng.shuffle(pool)
        for i in range(0, len(pool), batch_size):
            batches.append(pool[i:i + batch_size])
    rng.shuffle(batches)
    return batches


def read_replay(pool, group, indices):
    batches = {}
    with zipfile.ZipFile(pool / f"batch{group:03d}.zip") as f:
        for index in indices:
            with np.load(io.BytesIO(f.read(f"{index:04d}.npz"))) as z:
                frames, labels, tags = read_features(z)
            # Each clean example precedes its channel-augmented copy by half a batch.
            batches[index] = [(x, y[y != -100], int(t), None)
                              for x, y, t in zip(frames, labels.repeat(2, 1), np.tile(tags, 2), strict=True)]
    return batches


def schedule(data, pool, seed, size, limit, workers=6):
    rng = random.Random(seed)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as readers:
        batches = long_batches(data, rng, size, readers)
        if not batches:
            raise ValueError("No supervised long recordings")
        loaded = time.monotonic()
        replay_ids = list(range(1, 1153))
        rng.shuffle(replay_ids)
        plan = []
        groups = {}
        for index, batch in enumerate(batches):
            plan.append(batch)
            if index % 3 == 2 and (not limit or len(plan) < limit):
                key = replay_ids[index // 3]
                plan.append(key)
                groups.setdefault((key - 1) // 24 + 1, []).append(key)
            if limit and len(plan) >= limit:
                break
        parts = [readers.submit(read_replay, pool, group, ids) for group, ids in groups.items()]
        replay = {key: row for part in parts for key, row in part.result().items()}
    print("Training data seconds", round(loaded - start, 2), "replay seconds",
          round(time.monotonic() - loaded, 2), flush=True)
    return [replay[item] if isinstance(item, int) else item for item in plan]


def padded(batch, padding):
    return nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=padding)


def batch_tensors(batch):
    features, targets, groups, keys = zip(*batch, strict=True)
    sizes = torch.tensor(list(map(len, features)), dtype=torch.long)
    cpu = (padded(features, 0), sizes, padded(targets, -100))
    return tuple(t.pin_memory() for t in cpu), groups, keys, int(sizes.sum())


def prepared_batches(plan):
    """Overlap host padding and the next pinned transfer with training, one batch ahead."""
    if not plan:
        return
    upload = torch.cuda.Stream()
    compute = torch.cuda.current_stream()
    with ThreadPoolExecutor(max_workers=1) as worker:
        def copy(batch):
            tensors, groups, keys, frames = batch_tensors(batch)
            with torch.cuda.stream(upload):
                data = tuple(t.to("cuda", non_blocking=True) for t in tensors)
            return data, groups, keys, frames

        pending = worker.submit(copy, plan[0])
        for i in range(len(plan)):
            data, groups, keys, frames = pending.result()
            compute.wait_stream(upload)
            for tensor in data:
                tensor.record_stream(compute)
            if i + 1 < len(plan):
                pending = worker.submit(copy, plan[i + 1])
            yield (*data, groups, keys, frames)


def acoustic_tail(encoder, hidden, mask):
    pos = encoder.positional_encoding(hidden)
    for block in encoder.layer_stack[-4:]:
        hidden = block(hidden, pos, slf_attn_mask=mask, pad_mask=mask)
    return hidden


@torch.no_grad()
def acoustic_front(encoder, x, sizes):
    # Both routes have the same frozen acoustic prefix. The last four blocks diverge.
    x = F.pad(x, (0, 0, 0, encoder.input_preprocessor.context - 1))
    valid = torch.arange(x.size(1), device=x.device)[None, :] < sizes[:, None]
    hidden, _, mask = encoder.input_preprocessor(x, valid[:, None].to(torch.uint8))
    pos = encoder.positional_encoding(hidden)
    for block in encoder.layer_stack[:-4]:
        hidden = block(hidden, pos, slf_attn_mask=mask, pad_mask=mask)
    return hidden, mask


def predict(net, memory, mask, tokens):
    d = net.decoder
    x = F.pad(tokens[:, :-1], (1, 0), value=d.sos_id)
    x.masked_fill_(tokens.eq(-100), d.pad_id)
    causal = d.ignored_target_position_is_0(x, d.pad_id)
    h = d.tgt_word_emb(x) * d.scale + d.positional_encoding(x)
    for layer in d.layer_stack:
        h = layer(h, memory, causal, mask)
    return d.tgt_word_prj(d.layer_norm_out(h))


def token_loss(logits, labels):
    return F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")


def retention(student, reference, y, temperature=1.5):
    # Reduce over actual target positions so a different padding length has no effect.
    pos = y.ne(-100)
    s = student[pos].float() / temperature
    t = reference[pos].float() / temperature
    return F.kl_div(s.log_softmax(-1), t.softmax(-1), reduction="batchmean") * temperature**2


def speech_targets(teachers, keys, names):
    rows = []
    for owner, key in enumerate(keys):
        accepted = {}
        for name in names:
            if name not in teachers[key]:
                continue
            sample = teachers[key][name]
            if not sample:
                continue
            # Identical transcriptions are one path even when several teachers agree.
            seq = tuple(sample["ids"])
            accepted[seq] = sample
        total = sum(row["quality"] for row in accepted.values())
        for seq, row in accepted.items():
            rows.append((owner, torch.tensor(seq), torch.tensor(row["keep"], dtype=torch.bool),
                         row["quality"] / total))
    return rows


def transfer_loss(net, memory, mask, base, y, paths):
    """Train on the teachers' own prefixes, with wrong token positions excluded."""
    if not paths:
        return base, 0
    owners, ids, valid, mixing = zip(*paths, strict=True)
    ix = torch.tensor(owners, device=memory.device)
    target = padded(ids, -100).to(memory.device)
    keep = padded(valid, False).to(memory.device)
    logits = predict(net, memory.index_select(0, ix), mask.index_select(0, ix), target)
    costs = token_loss(logits, target)
    per_path = (costs * keep).sum(-1) / keep.sum(-1)
    mix = torch.tensor(mixing, device=memory.device)
    by_source = base.new_zeros(len(y)).scatter_add_(0, ix, mix * per_path)
    active = torch.zeros(len(y), device=memory.device, dtype=torch.bool)
    active[ix] = True
    return torch.where(active, .65 * base + .35 * by_source, base), len(set(owners))


def contrast_loss(logits, y, keys, contrasts, arm, *, balanced=False, stats=None):
    """Compare the correct next piece and the student's own mistake after the same prefix."""
    events = []
    active = 0
    for owner, key in enumerate(keys):
        before = len(events)
        for index, wrong, votes, rank in contrasts[key]:
            if arm == "duo" and not (votes & 1):
                continue
            if arm == "trio" and not votes:
                continue
            # Lower beams are useful for uncertain words but should not outweigh an actual error.
            events.append((owner, index, wrong, 1 if rank else 4))
        active += int(len(events) > before)
    if stats is not None:
        stats["long_samples"] += len(keys)
        stats["active_samples"] += active
        stats["pairs"] += len(events)
    if not events:
        return logits.new_zeros(len(keys), dtype=torch.float32), 0
    owner, pos, wrong, weight = torch.tensor(events, device=logits.device).unbind(1)
    right = y[owner, pos]
    margin = logits[owner, pos, right].float() - logits[owner, pos, wrong].float()
    if stats is not None:
        stats["margin_sum"] += margin.detach().sum()
    correct = F.cross_entropy(logits[owner, pos].float(), right, reduction="none")
    cost = (F.softplus(1. - margin) + .25 * correct) * weight
    total = cost.new_zeros(len(keys)).scatter_add_(0, owner, cost)
    if balanced:
        # Preserve 4:1 ranking within a recording without diluting a lone error in a long sentence.
        denom = weight.new_zeros(len(keys)).scatter_add_(0, owner, weight).clamp_min_(1)
    else:
        denom = y.ne(-100).sum(1)
    return total / denom, active


def contrast_objective(logits, frozen, y, base, keys, contrasts, arm, *, balanced, stats):
    anchor = .7 * retention(logits, frozen, y)
    if keys[0] is None:
        return anchor + .15 * base.mean(), 0
    pair, active = contrast_loss(logits, y, keys, contrasts, arm, balanced=balanced, stats=stats)
    loss = anchor + pair.mean()
    return (loss + .1 * base.mean() if balanced else loss), active


def training_metrics(stats):
    # Count each selected pair once, excluding short replay from the coverage denominator.
    return dict(measured_steps=stats["steps"], objective_loss=stats["loss"] / stats["steps"],
                ce=stats["ce"] / stats["steps"], pairs=stats["pairs"],
                mean_margin=float(stats["margin_sum"]) / stats["pairs"] if stats["pairs"] else None,
                long_samples=stats["long_samples"], active_samples=stats["active_samples"],
                active_rate=stats["active_samples"] / stats["long_samples"] if stats["long_samples"] else None)


def initialize(root, with_teacher, fused):
    start = time.monotonic()
    pool = root / "pool"
    sys.path.append(str(pool / "trainer.zip"))
    from models.fireredasr_aed import FireRedAsrAed
    from songyan_omni.aed_quant import (
        enable_aed_activation8, load_projection_codes, quantize_aed, restore_aed_vectors,
    )
    from updates import train_scales, initialize_gains

    # This is the original trusted model archive. Its training arguments are an argparse Namespace.
    src = torch.load(root / "public/model.pth.tar", map_location="cpu", weights_only=False)
    read = time.monotonic()
    net = FireRedAsrAed.from_args(src["args"])
    diff = net.load_state_dict(src["model_state_dict"], strict=False)
    if diff.missing_keys:
        raise ValueError(f"Missing source tensors {diff.missing_keys[:4]}")
    del src
    gc.collect()
    net.eval().requires_grad_(False).bfloat16().cuda()
    calibration = pool / "calEnc24.pt"
    quantize_aed(net, calibration=calibration)
    stock = restore_aed_vectors(net, pool / "step_001600.pt", calibration)
    enable_aed_activation8(net, fused=fused)
    routed_path = root / "checkpoints/routedRisk384.pt"
    route = torch.load(routed_path, map_location="cpu", weights_only=True, mmap=True)
    if stock["step"] != 1600 or route["step"] != 384 or not route["spec"].get("switch_tail"):
        raise ValueError("Load the frozen speech recognizer and its existing code-switch route")
    prior = copy.deepcopy(net) if with_teacher else None
    mixed = copy.deepcopy(net) if with_teacher else None
    if mixed is not None:
        restore_aed_vectors(mixed, routed_path, calibration)
    calibrated = load_projection_codes(calibration)
    tuned = {k: calibrated[k] for k in route["base_tail"]}
    tuned.update(route["cross_projections"])
    gains = train_scales(net, calibration, cross=tuned)
    initialize_gains({k: gains[k] for k in route["base_tail"]}, stock["gains"])
    torch.cuda.synchronize()
    print("Weight read seconds", round(read - start, 2), "model setup seconds",
          round(time.monotonic() - read, 2), flush=True)
    print("Frozen blocks", len(net.encoder.layer_stack) - 4, "trainable scales",
          sum(p.numel() for p in gains.values()), "matrices", len(gains), flush=True)
    return net, prior, mixed, gains


def train(args, persist=lambda: None):
    if args.balanced_contrast and not args.contrasts:
        raise ValueError("--balanced-contrast requires --contrasts")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    contrasts = json.loads(args.contrasts.read_text()) if args.contrasts else None
    names = {"gold": (), "duo": ("long",), "trio": ("long", "english")}[args.arm]
    if contrasts is not None:
        names = ()
    teachers = json.loads(args.teachers.read_text()) if names else {}
    with ThreadPoolExecutor(max_workers=1) as host:
        batches = host.submit(schedule, args.data, args.root / "pool", args.seed, args.batch, args.steps,
                              args.readers)
        net, prior, mixed, gains = initialize(args.root, bool(names) or contrasts is not None, args.fused)
        plan = batches.result()
    print("Training ready seconds", round(time.monotonic() - start, 2), flush=True)
    seen = Counter()
    coverage = Counter()
    for batch in plan:
        for _, _, tag, key in batch:
            seen[LANGS[tag]] += 1
            if key is not None:
                if contrasts is not None:
                    coverage["contrasts"] += int(bool(contrasts[key]))
                for name in names:
                    if name == "english" and tag != 2:
                        continue
                    if name not in teachers.get(key, {}):
                        raise ValueError(f"Missing {name} prediction in training pool")
                    coverage[name] += int(bool(teachers[key][name]))
    print("Arm", args.arm, "batches", len(plan), "languages", dict(seen), "teachers", dict(coverage),
          "GPU", torch.cuda.get_device_name(), "free/total", torch.cuda.mem_get_info(), flush=True)
    params = list(gains.values())
    optimizer = torch.optim.AdamW(params, lr=args.rate, betas=(.9, .98), weight_decay=0, fused=True)
    begin = 0
    last = out / "resume.pt"
    objective = "contrast" if contrasts is not None else "transcript"
    if args.balanced_contrast:
        objective = "balanced_contrast"
    stats = Counter()
    history = []
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if (state["arm"] != args.arm or state.get("objective", "transcript") != objective
                or state["schedule"] != (len(plan), args.seed, args.batch, args.rate)):
            raise ValueError("Resume requires the original arm and schedule")
        begin = state["step"]
        with torch.no_grad():
            for key, p in gains.items():
                p.copy_(state["gains"][key])
        optimizer.load_state_dict(state["optimizer"])
        stats.update(state.get("training_stats", {}))
        history = state.get("training_history", [])
        del state
    for step, batch in enumerate(prepared_batches(plan[begin:]), begin + 1):
        warm = min(1., step / 32)
        optimizer.param_groups[0]["lr"] = args.rate * warm * (.65 + .35 * math.cos(math.pi * step / len(plan)))
        optimizer.zero_grad(set_to_none=True)
        x, sizes, y, groups, keys, frames = batch
        replay = keys[0] is None
        batch_stats = Counter()
        hidden, mask = acoustic_front(net.encoder, x, sizes)
        with torch.no_grad():
            if prior is not None:
                teacher = mixed if groups[0] == 0 else prior
                t = acoustic_tail(teacher.encoder, hidden, mask)
                frozen = predict(teacher, t, mask, y)
        with parametrize.cached():
            mem = acoustic_tail(net.encoder, hidden, mask)
            logits = predict(net, mem, mask, y)
            base = token_loss(logits, y).sum(-1) / y.ne(-100).sum(-1)
            if contrasts is not None:
                loss, n = contrast_objective(logits, frozen, y, base, keys, contrasts, args.arm,
                                             balanced=args.balanced_contrast, stats=batch_stats)
            else:
                paths = speech_targets(teachers, keys, names) if names and not replay else ()
                costs, n = transfer_loss(net, mem, mask, base, y, paths)
                loss = costs.mean()
                if prior is not None:
                    loss = loss + (.65 if replay else .06) * retention(logits, frozen, y)
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True, foreach=False)
        optimizer.step()
        stats["duration"] += frames / 100.
        batch_stats.update(steps=1, ce=float(base.detach().mean()), loss=float(loss.detach()))
        if contrasts is not None:
            batch_stats["margin_sum"] = float(batch_stats["margin_sum"])
            history.append(dict(step=step, replay=replay, **training_metrics(batch_stats)))
        stats.update(batch_stats)
        stats["distilled"] += n
        if step <= 3 or step % 16 == 0 or step == len(plan):
            print("Progress", step, "of", len(plan), "metrics", json.dumps(training_metrics(stats)),
                  "transfer examples", stats["distilled"], "grad", round(float(norm), 3),
                  "peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "elapsed", round(time.monotonic() - start, 1), flush=True)
        if step % 96 == 0 or step == len(plan):
            state = dict(step=step, arm=args.arm, objective=objective, schedule=(len(plan), args.seed, args.batch, args.rate),
                         gains={k: p.detach().cpu() for k, p in gains.items()})
            name = out / f"scales_{step:04}.pt"
            torch.save(state, name.with_suffix(".partial"))
            name.with_suffix(".partial").replace(name)
            if history:
                # Flush once per checkpoint, never in the per-batch path on the remote volume.
                (out / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
            if step < len(plan):
                state["optimizer"] = optimizer.state_dict()
                state["training_stats"] = dict(stats)
                state["training_history"] = history
                torch.save(state, last.with_suffix(".partial"))
                last.with_suffix(".partial").replace(last)
            persist()
    return {"arm": args.arm, "batches": len(plan), "seconds": round(time.monotonic() - start, 2),
            "transferred": int(stats["distilled"]), "objective": objective, **training_metrics(stats)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "data", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--arm", choices=["gold", "duo", "trio"], required=True)
    p.add_argument("--teachers", type=Path)
    p.add_argument("--contrasts", type=Path, help="Train on original labels and student confusions")
    p.add_argument("--balanced-contrast", action="store_true",
                   help="Normalize long-form contrasts by active weight and add 0.1 transcript CE")
    p.add_argument("--rate", type=float, default=.00038)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=293105)
    p.add_argument("--readers", type=int, default=6)
    p.add_argument("--fused", action="store_true", help="Use Triton for row-wise A8 fake quantization")
    p.add_argument("--steps", type=int)
    return p


if __name__ == "__main__":
    options = parser().parse_args()
    train(options)
