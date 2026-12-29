"""Train a short-dictation adapter on frozen Qwen3-ASR encoder outputs.

Each cache shard holds the unpadded features before proj1, the official prompt
on either side of the audio, and the full language/transcription target + EOS.
Run train_asr_short_adapter.py --help for the two controlled training arms.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F


# Give short Cantonese and accented speech a fair share without duplicating clips.
MIX = {"csw": .40, "en": .20, "cmn": .18, "regional_cmn": .06, "yue": .16}


class Update(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer
        self.a = nn.Parameter(torch.empty(rank, layer.in_features, device=layer.weight.device))
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.layer(x) + 2 * F.linear(F.linear(x, self.a), self.b)

    @torch.no_grad()
    def fold(self):
        self.layer.weight.copy_(torch.addmm(self.layer.weight.float(), self.b.float(), self.a.float(), alpha=2))
        return self.layer


def attach(thinker, wide):
    thinker.requires_grad_(False)
    rank = 32 if wide else 8
    updates = []
    for block in thinker.model.layers:
        modules = [(block.self_attn, ("q_proj", "v_proj"))]
        if wide:
            modules.extend([(block.self_attn, ("k_proj", "o_proj")),
                            (block.mlp, ("gate_proj", "up_proj", "down_proj"))])
        for parent, names in modules:
            for name in names:
                wrapped = Update(getattr(parent, name), rank)
                setattr(parent, name, wrapped)
                updates.extend([wrapped.a, wrapped.b])
    project = []
    if wide:
        for m in (thinker.audio_tower.proj1, thinker.audio_tower.proj2):
            project.extend(m.float().requires_grad_(True).parameters())
    return updates, project


def load_adapter(thinker, path, *, fold=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    attach(thinker, state["spec"]["wide"])
    fitted = {k: v for k, v in thinker.named_parameters() if v.requires_grad}
    if fitted.keys() != state["weights"].keys():
        raise ValueError("Adapter does not match this ASR model")
    with torch.no_grad():
        for k, v in fitted.items():
            v.copy_(state["weights"][k])
    if fold:
        for block in thinker.model.layers:
            for module in (block.self_attn, block.mlp):
                for name, child in list(module.named_children()):
                    if isinstance(child, Update):
                        setattr(module, name, child.fold())
    thinker.to(dtype=thinker.model.embed_tokens.weight.dtype).requires_grad_(False).eval()
    return state["spec"]


def read_bank(directory):
    rows = []
    shards = sorted(directory.glob("batch_*.pt"))
    if not shards:
        raise ValueError(f"No cached speech in {directory}")
    for path in shards:
        data = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if data["start"] != len(rows):
            raise ValueError(f"Missing cache before {path}")
        if not rows:
            head, tail = data["head"], data["tail"]
        if not torch.equal(head, data["head"]) or not torch.equal(tail, data["tail"]):
            raise ValueError("The prompt changes between cache shards")
        rows.extend(data["row"])
    return rows, head, tail


def schedule(bank, args):
    rows, head, tail = bank
    rng = random.Random(args.seed)
    length = [len(x) + len(y) + len(head) + len(tail) - 1 for x, y, *_ in rows]
    order = list(range(len(rows)))
    plan = []
    for _ in range(args.epochs):
        rng.shuffle(order)
        order.sort(key=lambda i: length[i] + rng.randrange(12))
        epoch, pack = [], []
        frames = words = 0
        for i in order:
            n = (length[i] + 7) // 8 * 8
            w = len(rows[i][1])
            if pack and (max(n, frames) * (len(pack) + 1) > args.frames or
                         len(pack) == args.batch or words + w > args.labels):
                epoch.append(pack)
                frames = words = 0
                pack = []
            pack.append(i)
            frames = max(frames, n)
            words += w
        if pack:
            epoch.append(pack)
        rng.shuffle(epoch)
        plan.extend(epoch)
    return plan


def collate(bank, indices, weights, *, pin=False):
    rows, head, tail = bank
    batch = [rows[i] for i in indices]
    n = max(len(x) + len(y) for x, y, *_ in batch) + len(head) + len(tail) - 1
    width = (n + 7) // 8 * 8
    tokens = torch.zeros((len(batch), width), dtype=torch.long)
    features, target, audio_ids, label_ids, scales = [], [], [], [], []
    tokens[:, :len(head)] = head
    for j, (audio, text, lang, _, _) in enumerate(batch):
        end = len(head) + len(audio)
        start = end + len(tail)
        tokens[j, end:start] = tail
        tokens[j, start:start+len(text)-1] = text[:-1]
        features.append(audio)
        target.append(text)
        # At the last prompt position the next label is the language tag.
        off = j * width
        audio_ids.append(torch.arange(off + len(head), off + end))
        label_ids.append(torch.arange(off + start - 1, off + start - 1 + len(text)))
        scales.append(torch.full((len(text),), weights[lang] / len(text)))
    data = (tokens, torch.cat(features), torch.cat(audio_ids), torch.cat(label_ids),
            torch.cat(target), torch.cat(scales))
    return tuple(t.pin_memory() for t in data) if pin else data


def feed(bank, plan, weights):
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()

    def preload(ids):
        batch = collate(bank, ids, weights, pin=True)
        with torch.cuda.stream(stream):
            ready = [x.to("cuda", non_blocking=True) for x in batch]
            return ready, stream.record_event()

    # The training stream can run the preceding backward pass during host staging.
    with ThreadPoolExecutor(1) as pool:
        iterator = iter(plan)
        pending = pool.submit(preload, next(iterator))
        for _ in plan:
            ready, event = pending.result()
            ids = next(iterator, None)
            if ids is not None:
                pending = pool.submit(preload, ids)
            current.wait_event(event)
            for x in ready:
                x.record_stream(current)
            yield ready


def logits(thinker, batch):
    tokens, features, audio_ids, label_ids = batch[:4]
    tower = thinker.audio_tower
    projected = tower.proj2(tower.act(tower.proj1(features)))
    text = thinker.model.embed_tokens(tokens)
    combined = text.flatten(0, 1).index_copy(0, audio_ids, projected).view_as(text)
    # Only right padding follows the last label. The causal mask already hides it.
    # As in single-clip inference, an all-valid mask selects the causal SDPA path.
    h = thinker.model(inputs_embeds=combined, attention_mask=torch.ones_like(tokens),
                      use_cache=False).last_hidden_state
    return thinker.lm_head(h.flatten(0, 1).index_select(0, label_ids))


def save(path, payload):
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def train(args):
    from qwen_asr import Qwen3ASRModel

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    bank = read_bank(args.features)
    rows = bank[0]
    counts = Counter(x[2] for x in rows)
    if not args.probe and len(rows) != args.expected:
        raise ValueError(f"Expected {args.expected} utterances, found {len(rows)}")
    weights = {k: w * len(rows) / counts[k] for k, w in MIX.items()}
    plan = schedule(bank, args)
    engine = Qwen3ASRModel.from_pretrained(str(args.base), dtype=torch.bfloat16, device_map="cuda:0")
    thinker = engine.model.thinker
    thinker.eval()
    updates, project = attach(thinker, args.wide)
    groups = [{"params": updates, "initial": args.lr}]
    if project:
        groups.append({"params": project, "initial": args.proj_lr})
    opt = torch.optim.AdamW(groups, betas=(.9, .98), weight_decay=.01, fused=True)
    fit = {k: v for k, v in thinker.named_parameters() if v.requires_grad}
    flat = list(fit.values())
    spec = {k: getattr(args, k) for k in ("seed", "frames", "batch", "labels", "epochs", "lr", "proj_lr", "wide")}
    spec.update(steps=len(plan), clips=len(rows), vocab=thinker.lm_head.out_features, mixture=MIX)
    print("plan", spec, "languages", dict(counts), "trainable", sum(p.numel() for p in flat), flush=True)
    dest = args.output
    start = 0
    if not args.probe:
        dest.mkdir(parents=True, exist_ok=True)
        resume = dest / "resume.pt"
        if resume.is_file():
            prev = torch.load(resume, map_location="cpu", weights_only=True)
            if prev["spec"] != spec:
                raise ValueError("Checkpoint and data schedule do not agree")
            with torch.no_grad():
                for k, p in fit.items():
                    p.copy_(prev["weights"][k])
            opt.load_state_dict(prev["optimizer"])
            start = prev["step"]
            del prev
    stop = min(len(plan), args.probe) if args.probe else len(plan)
    if start >= stop:
        return
    if args.probe:
        # Include the largest allowed shape in the memory trial.
        lengths = [len(x) + len(y) for x, y, *_ in rows]
        largest = max(plan, key=lambda idx: len(idx) * max(lengths[i] for i in idx))
        plan = [largest, *plan[:-1]]
    phase = time.monotonic()
    tally = torch.zeros(4, device="cuda")
    warm = math.ceil(len(plan) * .05)
    for step, batch in enumerate(feed(bank, plan[start:stop], weights), start + 1):
        scale = min(step / warm, 1.) * (.55 + .45 * math.cos(
            math.pi * max(0, step - warm) / max(1, len(plan) - warm)))
        for g in opt.param_groups:
            g["lr"] = g["initial"] * scale
        opt.zero_grad(set_to_none=True)
        target, weight = batch[-2:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = logits(thinker, batch)
            losses = F.cross_entropy(scores, target, reduction="none")
            loss = torch.dot(losses, weight) / args.batch
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(flat, 1.)
        opt.step()
        with torch.no_grad():
            tally[0] += losses.sum()
            tally[1] += (scores.argmax(-1) != target).sum()
            tally[2] += len(target)
            tally[3] += len(batch[0])
        del scores, losses, loss
        if step == start + 1 or step % 40 == 0 or step == stop:
            ce, err, words, clips = tally.tolist()
            if not math.isfinite(ce) or not torch.isfinite(norm):
                raise ArithmeticError("Non-finite training objective")
            elapsed = time.monotonic() - phase
            print("step", step, "seconds", round(elapsed, 2), "clips/s", round(clips / elapsed, 1),
                  "CE", round(ce / words, 4), "token_err", round(err / words, 4),
                  "norm", round(float(norm), 3), "peak_GiB", round(torch.cuda.max_memory_allocated()/2**30, 3),
                  flush=True)
        if not args.probe and (step % args.save_every == 0 or step == stop):
            state = {"step": step, "spec": spec, "weights": {k: v.detach().cpu() for k, v in fit.items()}}
            save(dest / "resume.pt", {**state, "optimizer": opt.state_dict()})
            if step == stop:
                save(dest / "short.pt", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--wide", action="store_true", help="Rank 32 across attention and MLP plus both audio projections")
    parser.add_argument("--seed", type=int, default=35271)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--frames", type=int, default=3072)
    parser.add_argument("--labels", type=int, default=720)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--lr", type=float, default=.00012)
    parser.add_argument("--proj-lr", type=float, default=.000025)
    parser.add_argument("--save-every", type=int, default=120)
    parser.add_argument("--probe", type=int, default=0, help="Only benchmark this many steps; do not save weights")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
