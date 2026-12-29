#!/usr/bin/env python3
"""Fit a speech-presence probe on frozen mobile encoder states.

Usage: python scripts/train_aed_presence.py --source FireRedASR2-AED --calibration cal.pt \
    --vectors step_001000.pt --out voice.pt fit --train review --noise roomBank
Use the score subcommand with the same acoustic weights and the fitted probe.
The fit command never opens a recognition evaluation panel.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from prepare_commute_audio import excerpts
from songyan_omni.acoustic_channel import MobileChannel
from songyan_omni.aed_quant import quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide
from train_mobile_aed_qat import Recordings, attach, audio_samples, background


def presence(memory, lengths, weight):
    """A short spoken phrase may occupy only a few frames of a long window."""
    scores = memory.float() @ weight
    valid = torch.arange(memory.size(1), device=memory.device) < lengths[:, None]
    return scores.masked_fill(~valid, -torch.inf).logsumexp(1) - lengths.float().log()


def brief_pair(clip, bank, rng, seed, j):
    # Locate an active syllable without asking a recognizer what it said.
    width = min(len(clip), int(rng.integers(3200, 16001)))
    energy = np.square(clip[:len(clip)//320*320].reshape(-1, 320)).sum(1)
    center = int(np.argmax(energy))*320+160
    start = min(max(0, center-width//2), len(clip)-width)
    voice = clip[start:start+width]
    # Match duration and background on both sides of each example pair.
    samples = width if rng.random() < .5 else width+int(rng.integers(1, 64001))
    noise, = background(bank, samples/16000, 1, seed+17, j)
    noise = np.resize(noise, samples)
    pos = int(rng.integers(samples-width+1))
    gain = np.sqrt(np.mean(noise**2)/max(np.mean(voice**2), 1.e-10))
    mixed = noise.copy()
    mixed[pos:pos+width] += voice*np.float32(gain*10.**rng.uniform(-.15, 1.2))
    return (mixed/np.float32(max(1., abs(mixed).max()/.98)), 1), (noise, 0)


def examples(clips, ids, bank, seed, *, stress, fragments):
    rng = np.random.default_rng(seed)
    data = []
    for j, i in enumerate(ids):
        clip = clips[i]
        noise, = background(bank, len(clip)/16000, 1, seed, j)
        data.extend(((clip, 1), (noise, 0)))
        if fragments:
            data.extend(brief_pair(clip, bank, rng, seed, j))
        if stress or rng.random() < .33:
            wet = np.resize(noise, len(clip))
            level = np.sqrt(np.mean(clip**2)/max(1.e-10, np.mean(wet**2)))
            snr = rng.uniform(0, 12)
            mixed = clip + wet*np.float32(level*10.**(-snr/20.))
            data.append((mixed/np.float32(max(1., abs(mixed).max()/.98)), 1))
    return data


@torch.no_grad()
def encoded(guide, rows, batch):
    rows = sorted(rows, key=lambda pair: len(pair[0]))
    for start in range(0, len(rows), batch):
        audio, indices = zip(*rows[start:start+batch])
        memory, lengths, _ = guide.encode([audio_samples(clip) for clip in audio])
        yield memory, lengths.flatten().long(), indices


def fit(guide, args, spec):
    records = Recordings(args.train, args.extension)
    bank = MobileChannel.load(args.noise, "train").ambient
    rng = np.random.default_rng(args.seed)
    ids = rng.choice(records.train, size=min(args.size, len(records.train)), replace=False)
    order = rng.permutation(len(bank))
    cut = len(bank)*4//5
    pos = [bank[i] for i in order[:cut]]
    dev = [bank[i] for i in order[cut:]]
    t = monotonic()
    fit_rows = examples(records.pcm, ids, pos, args.seed, stress=False, fragments=args.fragments)
    dev_rows = examples(records.pcm, records.held, dev, args.seed+1, stress=True, fragments=args.fragments)
    print("Sources", len(pos), len(dev), "windows", len(fit_rows), len(dev_rows), flush=True)

    def extract(rows):
        result = []
        for ix, (x, n, y) in enumerate(encoded(guide, rows, args.batch)):
            result.append((x.contiguous(), n, torch.tensor(y, dtype=torch.float, device=guide.device)))
            if ix % 80 == 0:
                print("Encoded", ix*args.batch+len(y), len(rows), round(monotonic()-t, 1), flush=True)
        return result

    train = extract(fit_rows)
    held = extract(dev_rows)
    w = torch.zeros(train[0][0].size(-1), device=guide.device, requires_grad=True)
    b = torch.zeros((), device=guide.device, requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=.003, weight_decay=.05)
    for epoch in range(1, args.epochs+1):
        for j in rng.permutation(len(train)):
            x, n, y = train[j]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(presence(x, n, w)+b, y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = torch.cat([presence(x, n, w)+b for x,n,_ in held])
            truth = torch.cat([y for _,_,y in held]).bool()
            # Calibrate exclusively on held speech, including quiet and noisy speech.
            bound = logits[truth].quantile(.001, interpolation="lower")
            keep = logits >= bound
            print("Held", epoch, "reject-speech", int((truth & ~keep).sum()), int(truth.sum()),
                  "accept-background", int((~truth & keep).sum()), int((~truth).sum()),
                  "threshold", round(float(bound-b), 4), flush=True)
    state = {"spec": spec, "weight": w.detach().cpu(), "threshold": float(bound-b),
             "train": args.train.name, "extension": args.extension.name if args.extension else None,
             "seed": args.seed, "epochs": args.epochs, "size": len(ids), "noise": args.noise.name,
             "batch": args.batch, "fragments": args.fragments}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.save(state, args.out)
    print("Saved", args.out, args.out.stat().st_size, flush=True)


@torch.no_grad()
def score(guide, args, spec):
    state = torch.load(args.out, map_location="cpu", weights_only=True)
    if state["spec"] != spec:
        raise ValueError("Recalibrate for the selected acoustic model")
    w = state["weight"].to(guide.device)
    t = monotonic()
    for cond in args.conditions:
        audio = excerpts(args.root, cond)
        result = np.empty(len(audio), np.float32)
        for x, n, ids in encoded(guide, list(zip(audio, range(len(audio)))), args.batch):
            result[list(ids)] = (presence(x, n, w)-state["threshold"]).cpu().numpy()
        np.save(args.root/f"{args.out.stem}_{cond}.npy", result)
        print("Scored", args.root.name, cond, len(audio), "rejected", int((result < 0).sum()),
              "seconds", round(monotonic()-t, 1), flush=True)


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    guide = AedGuide(args.source, torch.device("cuda"))
    quantize_aed(guide.model, calibration=args.calibration)
    restore_aed_vectors(guide.model, args.vectors, args.calibration)
    if args.layers < 16:
        guide.model.encoder.layer_stack = guide.model.encoder.layer_stack[:args.layers]
    attach(guide, True)
    spec = {"source": args.source.name, "calibration": args.calibration.name,
            "vectors": "/".join(args.vectors.parts[-2:]), "activation8": True}
    if args.layers < 16:
        spec["layers"] = args.layers
    (fit if args.command == "fit" else score)(guide, args, spec)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("source", "calibration", "vectors", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--layers", type=int, choices=range(1, 17), default=16)
    p.add_argument("--seed", type=int, default=53701)
    cmd = p.add_subparsers(dest="command", required=True)
    f = cmd.add_parser("fit")
    f.add_argument("--train", type=Path, required=True)
    f.add_argument("--noise", type=Path, required=True)
    f.add_argument("--extension", type=Path)
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--size", type=int, default=4096)
    f.add_argument("--fragments", action="store_true")
    s = cmd.add_parser("score")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--conditions", nargs="+", required=True)
    run(p.parse_args())
