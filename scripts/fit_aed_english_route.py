#!/usr/bin/env python3
"""Test early English-only routing from the frozen speech encoder.

Usage: python scripts/fit_aed_english_route.py --source FireRedASR2-AED --train review \
    --extension more --calibration cal.pt --vectors step_001000.pt --out route.pt
To evaluate without refitting, use --panels DIR instead of --train and --extension.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import numpy as np
import soundfile as sf
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from train_aed_presence import encoded
from train_mobile_aed_qat import Recordings, attach
from songyan_omni.aed_quant import quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide


def pool(memory, lengths):
    valid = torch.arange(memory.shape[1], device=memory.device) < lengths[:, None]
    x = memory.float().masked_fill(~valid.unsqueeze(-1), 0.)
    mean = x.sum(1)/lengths[:, None]
    var = (x.square().sum(1)/lengths[:, None]-mean.square()).clamp_min(0)
    return torch.cat((mean, var.sqrt()), 1)


def features(guide, recordings, batch):
    result = torch.zeros((len(recordings), 2560), device=guide.device)
    for x, n, ids in encoded(guide, list(zip(recordings, range(len(recordings)))), batch):
        result[list(ids)] = pool(x, n)
    return result


def fit(guide, args, spec):
    t = monotonic()
    rng = np.random.default_rng(args.seed)
    corpus = Recordings(args.train, args.extension)
    train, held = [], list(corpus.held)
    for group, limit in [("cmn", 1800), ("csw", 2200), ("yue", 750), ("regional_cmn", 400), ("en", 1800)]:
        ids = rng.permutation([i for i in corpus.train if corpus.labels[i][2] == group])[:limit]
        cut = len(ids)//6
        held.extend(ids[:cut])
        train.extend(ids[cut:])

    def representations(indices):
        y = torch.tensor([corpus.labels[i][2]=="en" for i in indices], device=guide.device)
        x = features(guide, [corpus.pcm[i] for i in indices], args.batch)
        print("Pooled", len(y), "english", int(y.sum()), "seconds", round(monotonic()-t,1), flush=True)
        return x, y

    x, y = representations(train)
    dev, english = representations(held)
    scale, center = torch.std_mean(x, dim=0)
    x = (x-center)/scale.clamp_min(.001)
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros((), device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w,b], lr=1., max_iter=80, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad(set_to_none=True)
        obj = binary_cross_entropy_with_logits(x@w+b, y.float())+.02*w.square().sum()
        obj.backward()
        return obj

    opt.step(loss)
    with torch.no_grad():
        w = w/scale.clamp_min(.001)
        b = b-center@w
        score = dev@w+b
        # A false English decision on mixed speech loses every Han character.
        threshold = score[~english].max().clamp_min(0)
        keep = score > threshold
        print("Held English", int(keep[english].sum()), int(english.sum()), "other",
              int(keep[~english].sum()), int((~english).sum()), "threshold", float(threshold), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(weight=w.cpu(), bias=float(b-threshold), spec=spec, seed=args.seed,
                        train=args.train.name, extension=args.extension.name), args.out)
        print("Saved", args.out, args.out.stat().st_size, flush=True)


def long_form(root):
    english = root/"naturalEnglish"
    yield "en", [(i,english/name,n) for i,(name,_,n) in enumerate(json.loads((english/"selected.json").read_text()))]
    dialogue = root/"csd_dev"
    sizes = json.loads((dialogue/"sizes.json").read_text())
    yield "dialogue", [(int(i), dialogue/f"clip_{int(i):05d}.wav", n)
                       for i,n in sorted(sizes.items(), key=lambda it:int(it[0])) if n>=15*16000]


def measure(guide, args, spec):
    start = monotonic()
    params = torch.load(args.out, map_location=guide.device, weights_only=True)
    if params["spec"] != spec:
        raise ValueError("Recalibrate English routing for these encoder weights")
    for name, files in long_form(args.panels):
        data, ids = [], []
        for i, path, n in files:
            x, rate = sf.read(path, dtype="float32")
            if rate!=16000 or x.ndim!=1 or len(x)!=n:
                raise ValueError("Expected original mono speech")
            for part in np.array_split(x, (n+30*rate-1)//(30*rate)):
                if len(part)>=15*rate:
                    data.append(part)
                    ids.append(i)
        x = features(guide, data, min(8, args.batch))
        margin = (x@params["weight"]+params["bias"]).cpu().numpy()
        np.savez(args.panels/f"{args.out.stem}_{name}.npz", ids=np.array(ids), margin=margin)
        print("Scored", name, "segments", len(margin), "routed", int((margin>0).sum()),
              "seconds", round(monotonic()-start,1), flush=True)


def run(args):
    torch.set_num_threads(1)
    guide = AedGuide(args.source, torch.device("cuda"))
    quantize_aed(guide.model, calibration=args.calibration)
    restore_aed_vectors(guide.model, args.vectors, args.calibration)
    guide.model.encoder.layer_stack = guide.model.encoder.layer_stack[:args.layers]
    attach(guide, True)
    spec = dict(layers=args.layers, calibration=args.calibration.name,
                vectors="/".join(args.vectors.parts[-2:]), source=args.source.name, activation8=True)
    (measure if args.panels else fit)(guide, args, spec)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("source","calibration","vectors","out"):
        p.add_argument("--"+key, type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--panels", type=Path)
    mode.add_argument("--train", type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seed", type=int, default=423679)
    opts = p.parse_args()
    if opts.train and not opts.extension:
        p.error("--train needs --extension with English speech")
    run(opts)
