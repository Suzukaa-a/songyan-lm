#!/usr/bin/env python3
"""Compare identical speech updates with and without keyboard replay.

Usage: python scripts/train_keyboard_audio_prefix.py --frames frames --keyboard pool \
    --initial alignedM/step_001600.pt --out voice --steps 3200 --preflight
For the paired experiment add --replay paired --typing sharedText and change --out.
The W8 tower is frozen. Typing never needs the two audio projection matrices.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_homophone_pairs import checkpoint, keyboard, restore
from train_prompt_ranking import likelihood
from train_shared_text import CYCLE, Corpus
from songyan_omni.ctc_ranking import shared_updates
from songyan_omni.mobile import speech_prompt
from songyan_omni.mobile_qat import row8
from songyan_omni.tokenizer import AUDIO_START_ID, EOS_ID
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import collate_text


class Recordings:
    def __init__(self, root, keyboard_path):
        with np.load(root/"segments.npz") as data:
            self.table, self.lang = data["table"], data["languages"]
            self.width, self.reader = int(data["width"]), str(data["model"])
            if str(data["keyboard"]) != str(keyboard_path):
                raise ValueError("Frame targets use a different vocabulary")
        self.frames = np.memmap(root/"audio.f16", "<f2", "r").reshape(-1, self.width)
        self.ids = np.memmap(root/"targets.u16", "<u2", "r")
        # Hold out complete recording families, including every aligned crop.
        family = self.table[:, 4]
        unique = np.random.default_rng(87259).permutation(np.unique(family))
        held = np.isin(family, unique[:max(1, len(unique)//50)])
        self.training = np.flatnonzero(~held)
        self.validation = np.flatnonzero(held)
        print("Train", dict(Counter(self.lang[self.training].tolist())),
              "held out", dict(Counter(self.lang[self.validation].tolist())), flush=True)

    def plan(self, steps, batch, seed):
        rng = np.random.default_rng(seed)
        batches = []
        while len(batches) < steps:
            order = rng.permutation(self.training)
            # Limit time spent projecting silence on the right of short clips.
            order = order[np.argsort(self.table[order, 1]//12, kind="stable")]
            epoch = [order[i:i+batch] for i in range(0, len(order), batch)]
            rng.shuffle(epoch)
            batches.extend(epoch)
        return batches[:steps]

    def load(self, indices, device):
        entries = self.table[indices]
        values = np.zeros((len(entries), max(entries[:,1]), self.width), np.float16)
        targets = []
        for i,(f,n,t,k,_) in enumerate(entries):
            values[i,:n] = self.frames[f:f+n]
            targets.append(self.ids[t:t+k].tolist())
        return torch.from_numpy(values).to(device).float(), entries[:,1].tolist(), targets


class SpeechPrefix(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.norm = nn.LayerNorm(source)
        self.first = nn.Linear(source, 2*target, bias=False)
        self.second = nn.Linear(2*target, target, bias=False)
        self.output = nn.LayerNorm(target)

    def forward(self, frames, scale):
        # Match the scale of embedded keyboard tokens at the residual input.
        x = F.linear(row8(self.norm(frames)), row8(self.first.weight))
        x = F.linear(row8(F.gelu(x)), row8(self.second.weight))
        return self.output(x.float())*scale


def create(config, device):
    net = keyboard(Path(config["keyboard"]), Path(config["initial"])).float().eval().to(device)
    adapter = shared_updates(net, config["rank"], mobile=True).to(device)
    prefix = SpeechPrefix(config["width"], net.net.cfg.d_model).to(device)
    scale = net.embed.weight.detach().float().square().mean().sqrt()
    return net, adapter, prefix, scale


def embed_audio(net, prefix, scale, frames, lengths, answers=None):
    # Speech control tokens are identical to the original cross-attention model.
    prompt = speech_prompt(net.tok, "")
    split = prompt.index(AUDIO_START_ID)+1
    projected = prefix(frames, scale)
    sequences = [prompt[:split]+[0]*n+prompt[split:] for n in lengths]
    device = frames.device
    if answers is None:
        width = max(map(len, sequences))
        starts = [width-len(s)+split for s in sequences]
        ids = torch.tensor([[0]*(width-len(s))+s for s in sequences], device=device)
        valid = torch.arange(width, device=device)[None,:] >= torch.tensor(starts, device=device)[:,None]-split
        extra = (valid,)
    else:
        starts = [split]*len(lengths)
        ids, pos, gold = collate_text([(s+answer+[EOS_ID], len(s)) for s,answer in
                                       zip(sequences, answers, strict=True)], device)
        extra = (pos, gold)
    offsets = torch.arange(ids.size(1), device=device)[None,:]-torch.tensor(starts, device=device)[:,None]
    use = (offsets >= 0) & (offsets < torch.tensor(lengths, device=device)[:,None])
    slots = offsets.clamp(0, projected.size(1)-1)
    hidden = projected.gather(1, slots[:,:,None].expand(-1, -1, projected.size(-1)))
    return (torch.where(use[:,:,None], hidden, net.embed(ids)), *extra)


def objective(net, prefix, scale, batch):
    x, positions, gold = embed_audio(net, prefix, scale, *batch)
    logits = net.supervised(x, positions)
    ce = F.cross_entropy(logits, gold)
    return ce, (logits.detach().argmax(-1)!=gold).float().mean()


@torch.no_grad()
def validate(net, prefix, scale, corpus, device, step, batch, limit=256):
    valid = np.random.default_rng(12635).permutation(corpus.validation)[:limit]
    valid = valid[np.argsort(corpus.table[valid,1])]
    summary = torch.zeros(2, device=device)
    tokens = 0
    for start in range(0, len(valid), batch):
        current = corpus.load(valid[start:start+batch], device)
        n = sum(len(t)+1 for t in current[2])
        with torch.autocast("cuda", torch.bfloat16):
            summary += n*torch.stack(objective(net, prefix, scale, current))
        tokens += n
    print("Held CE and token error", step, [round(v,5) for v in (summary/tokens).tolist()],
          "tokens", tokens, flush=True)


def train(args):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.26)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    corpus = Recordings(args.frames, args.keyboard)
    replay = Corpus(args.replay, args.typing) if args.replay else None
    # The control must see exactly the same transcribed speech. Exclude the
    # separate oral-transcript stream from the extra keyboard replay.
    typing_steps = [i+1 for i, name in enumerate(CYCLE) if name!="speech"]
    order = corpus.plan(args.steps, args.batch, args.seed)
    selected = np.concatenate(order)
    print("Schedule", len(selected), round(corpus.table[selected,1].sum()/12.5/3600,3), "frame hours",
          dict(Counter(corpus.lang[selected].tolist())), flush=True)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
              if k not in {"out", "preflight", "resume", "save_every", "until"}}
    config.update(width=corpus.width, reader=corpus.reader, objective="speech_prefix_ce")
    net, adapter, prefix, scale = create(config, device)
    config.update(adapter=adapter.spec, decoder=net.spec["decoder"])
    params = dict(adapter.named_parameters())
    params.update({"prefix."+k:v for k,v in prefix.named_parameters()})
    opt = torch.optim.AdamW([dict(params=adapter.parameters()), dict(params=prefix.parameters())],
                            lr=args.lr, betas=(.9,.98), weight_decay=.01, fused=True)
    print("Speech adapters", adapter.n, "projection", sum(p.numel() for p in prefix.parameters()),
          "rms", float(scale), "decoder", net.spec["decoder"], flush=True)
    start = restore(args.resume, config, params, opt) if args.resume else 0
    end = min(args.steps, start+args.until) if args.until else args.steps
    if args.preflight:
        order = [order[start], order[start+1], max(order,key=lambda x:max(corpus.table[x,1]))]
        start, end = 0, len(order)
    else:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.out == args.resume.parent))
        (args.out/"config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    stamp = monotonic()
    stats = torch.zeros(4, device=device)
    last = start
    for step in range(start+1, end+1):
        opt.zero_grad(set_to_none=True)
        rate = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .10)
        opt.param_groups[0]["lr"] = rate
        opt.param_groups[1]["lr"] = 2*rate
        batch = corpus.load(order[step-1], device)
        with torch.autocast("cuda", torch.bfloat16):
            ce, errors = objective(net, prefix, scale, batch)
        ce.backward()
        penalty = ce.new_zeros(())
        if replay is not None:
            epoch, slot = divmod(step-1, len(typing_steps))
            words = replay.sample(epoch*len(CYCLE)+typing_steps[slot], args.replay_tokens, args.seed)
            with torch.autocast("cuda", torch.bfloat16):
                penalty = likelihood(net, words, device)[1].mean()
            (args.replay_weight*penalty).backward()
        grad = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        opt.step()
        stats += torch.stack((ce.detach(), errors, penalty.detach(), grad))
        if args.preflight or step == start+1 or step%100 == 0 or step == end:
            print("Prefix", step, "ce error replay grad", [round(v,5) for v in (stats/(step-last)).tolist()],
                  "elapsed", round(monotonic()-stamp,1), "peak GiB",
                  round(torch.cuda.max_memory_allocated()/2**30,3), flush=True)
            last = step
            stats.zero_()
        if args.preflight:
            if step == end:
                validate(net, prefix, scale, corpus, device, step, args.batch, limit=24)
        elif step == 250 or step%args.save_every == 0 or step == end:
            checkpoint(args.out, step, config, params, opt)
            validate(net, prefix, scale, corpus, device, step, args.batch)
    if replay is not None:
        print("Additional replay tokens", dict(replay.tokens), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    for name in ("frames", "keyboard", "initial", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("replay", "typing", "resume"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--steps", type=int, default=3200)
    p.add_argument("--until", type=int)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=.0008)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--replay-tokens", type=int, default=512)
    p.add_argument("--replay-weight", type=float, default=.25)
    p.add_argument("--seed", type=int, default=81863)
    p.add_argument("--save-every", type=int, default=800)
    p.add_argument("--preflight", action="store_true")
    train(p.parse_args())
