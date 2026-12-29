#!/usr/bin/env python3
"""Learn to distinguish plausible character sequences in an isolated keyboard corpus.

Usage: python scripts/train_phrase_scorer.py --data keySequences/training.npz \
    --out keySequences/fluency --preflight
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.keystrokes import PHRASE_DISTANCES, TO_NINE, PhraseScorer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_keystrokes import Phrases


class Substitutions:
    """Draw competitors with the same spelling or the same sequence of nine-key taps."""
    def __init__(self, counts, sounds, device):
        digits = [s.translate(TO_NINE) for s in sounds]
        _, ids = np.unique(["", *digits], return_inverse=True)
        grouped = np.zeros_like(counts)
        np.add.at(grouped, ids, counts)
        merged = np.stack([counts, grouped[ids]]).astype(np.float64)**.6
        # Store only observed readings, so sampling a short phrase never
        # materializes a batch times vocabulary table.
        width = int(np.count_nonzero(merged, axis=2).max())
        order = np.argsort(-merged, axis=2)[:, :, :width]
        cdf = np.take_along_axis(merged, order, axis=2).cumsum(-1)
        cdf /= cdf[:, :, -1:].clip(min=1)
        cdf[:, :, -1] = 1.
        self.cdf = torch.tensor(cdf, device=device, dtype=torch.float32)
        self.glyph = torch.tensor(order, device=device)
        self.ambiguous = torch.tensor((merged>0).sum(-1)>1, device=device)

    @classmethod
    def from_data(cls, data):
        n = len(data.chars) + 1
        counts = np.zeros((len(data.sounds)+1, n), np.int64)
        omit = np.zeros(len(data.tokens), bool)
        for offset, length in data.valid.cpu().tolist():
            omit[offset:offset+length] = True
        tokens = data.tokens.cpu().numpy()
        for start in range(0, len(tokens), 1<<20):
            block = tokens[start:start+(1<<20)]
            p, g = block[~omit[start:start+len(block)]].T
            counts += np.bincount(p*n+g, minlength=counts.size).reshape(counts.shape)
        return cls(counts, data.sounds, data.device)

    def draw(self, mode, phones, text, rng, negatives):
        batch, size = phones.shape
        device = text.device
        allowed = self.ambiguous[mode, phones] & text.ne(0)
        weights = torch.rand((batch, size), generator=rng, device=device)
        position = (weights*allowed).argmax(1,keepdim=True)
        phone = phones.gather(1, position).squeeze(1)
        p = torch.rand((batch, negatives), generator=rng, device=device)
        alt = self.glyph[mode, phone].gather(1, torch.searchsorted(self.cdf[mode, phone], p, right=True))
        # A draw of the labelled character is not a negative. Keep duplicate
        # proposals in the sampling denominator, but drop the label itself.
        target = text.gather(1, position)
        mask = (alt != target) & allowed.any(1,keepdim=True)
        choices = text[:, None].expand(batch, negatives+1, size).clone()
        choices[:,1:].scatter_(2, position[:,None].expand(batch, negatives, 1), alt.unsqueeze(-1))
        return choices, mask


def objective(model, batch):
    candidates, mask = batch
    scores = model(candidates)
    gap = (scores[:,1:]-scores[:,:1]).masked_fill(~mask,-torch.inf)
    loss = torch.logsumexp(F.pad(gap, (1,0)), dim=1)
    count = mask.any(1).sum()
    clean = scores[:,0].square().mean()
    best = ((gap.max(1).values<0) & mask.any(1)).sum()
    return loss.sum()/count.clamp_min(1) + .0005*clean, best, count


@torch.no_grad()
def validate(model, data, noise, step):
    model.eval()
    for mode, title in enumerate(("homophones", "nine")):
        gen = torch.Generator(device=data.device).manual_seed(4972)
        totals = torch.zeros(2,device=data.device,dtype=torch.long)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for rows in data.valid[:4096].split(256):
                phones, text = data.get(rows, data.width)
                batch = noise.draw(mode, phones, text, gen, 5)
                _, good, n = objective(model, batch)
                totals += torch.stack([good,n])
        correct, count = totals.tolist()
        print("Reserved", step, title, correct, count, round(correct/max(1,count),4), flush=True)
    model.train()


def fit(opts):
    torch.manual_seed(opts.seed)
    torch.set_num_threads(1)
    data = Phrases(opts.data, "cuda")
    noise = Substitutions.from_data(data)
    spec = dict(chars=data.chars, width=opts.width, distances=PHRASE_DISTANCES,
                seed=opts.seed, steps=opts.steps, batch=opts.batch, lr=opts.lr, negatives=opts.negatives,
                task="keyboard_contrast")
    model = PhraseScorer(len(data.chars),opts.width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=opts.lr, betas=(.9,.98), weight_decay=.06, fused=True)
    first = 1
    if opts.resume:
        saved = torch.load(opts.resume,map_location="cpu",weights_only=True)
        if saved["spec"]!=spec:
            raise ValueError("Resume with the original schedule and keyboard vocabulary")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        first = saved["step"]+1
    print("Phrase scorer", sum(p.numel() for p in model.parameters()), spec["width"],
          spec["distances"], "batch", opts.batch, "resume",first-1,flush=True)
    if not opts.preflight:
        opts.out.mkdir(parents=True,exist_ok=True)
    validate(model,data,noise,first-1)
    until = first+11 if opts.preflight else opts.steps
    timer = monotonic()
    report = torch.zeros(4,device=data.device)
    for step in range(first,until+1):
        (phones, text), gen = data.sample_pairs(step, opts.batch, opts.seed)
        mode = int(step % 4 == 0)
        batch = noise.draw(mode, phones, text, gen, opts.negatives)
        lr = opts.lr*cosine_warmup_lr_scale(step,opts.steps,900,.07)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss, correct, count = objective(model,batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        report[0] += loss.detach()
        report[1] += correct
        report[2] += count
        report[3] += 1
        if step%200==0 or step in (first,until):
            if not torch.isfinite(report).all() or not torch.isfinite(norm):
                raise FloatingPointError(f"Non-finite loss or gradient at step {step}")
            total,hits,n,k = report.tolist()
            print("Phrases",step,"loss",round(total/k,4),"correct",round(hits/max(1,n),4),
                  "samples",int(n),"norm",round(norm.item(),3),"peak GiB",
                  round(torch.cuda.max_memory_allocated()/2**30,2),"time",
                  round(monotonic()-timer,2),flush=True)
            report.zero_()
        if step%opts.save_every==0 or step in (1000,until):
            validate(model,data,noise,step)
            if opts.preflight:
                continue
            path = opts.out/f"step_{step:06d}.pt"
            tmp = path.with_suffix(".partial")
            torch.save(dict(spec=spec,step=step,model=model.state_dict(),optimizer=opt.state_dict()),tmp)
            tmp.replace(path)
            print("Saved",path,path.stat().st_size,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--width",type=int,default=128)
    parser.add_argument("--steps",type=int,default=32000)
    parser.add_argument("--save-every",type=int,default=4000)
    parser.add_argument("--batch",type=int,default=512)
    parser.add_argument("--negatives",type=int,default=4)
    parser.add_argument("--lr",type=float,default=.002)
    parser.add_argument("--seed",type=int,default=8214)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--preflight",action="store_true")
    fit(parser.parse_args())
