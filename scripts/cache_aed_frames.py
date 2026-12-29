#!/usr/bin/env python3
"""Cache frozen speech frames and corpus labels for decoder-only experiments on the same GPU.

Usage: python scripts/cache_aed_frames.py --source FireRedASR2-AED --vectors step_001000.pt \
    --calibration calEnc24.pt --roots reviewAudio24 acousticMix24 --out frozenAudio
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from prepare_commute_audio import excerpts
from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide, aed_labels


@torch.inference_mode()
def encode(guide, chunks, texts):
    features, frame_counts, mask = guide.encode(chunks)
    prefix, target = aed_labels(guide.tokenizer, texts, guide.device)
    logits = guide.predict(features, mask, prefix)
    good = target != -100
    total = good.sum(1)
    costs = F.cross_entropy(logits.flatten(0,1).float(),target.flatten(),reduction="none").view_as(target)
    errors = ((logits.argmax(-1) != target) & good).sum(1)
    # These two diagnostics never replace the original label, even when a
    # model assigns much higher probability to a different transcript.
    stats = torch.stack((frame_counts, total, costs.sum(1)/total, errors/total),1).tolist()
    values = features.half().cpu().numpy()
    truth = target.cpu().numpy()
    for j,(frames,n,ce,err) in enumerate(stats):
        yield values[j,:int(frames)], truth[j,:int(n)].astype("<i2"), ce,err


def cache(guide, args, base, cfg):
    waves = excerpts(base,"original")
    with gzip.open(base/"references.jsonl.gz","rt")as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows)!=len(waves) or len(set(r[1]for r in rows))!=len(rows):
        raise ValueError("Incomplete or repeated recording list")
    dst = args.out/base.name
    dst.mkdir(exist_ok=True,parents=True)
    plan = {**cfg,"corpus":base.name,"count":len(rows),"batch":args.batch}
    path = dst/"config.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Use a fresh frame cache for this configuration")
    path.write_text(json.dumps(plan))
    order = sorted(range(len(rows)),key=lambda i:len(waves[i]))
    if args.preflight:
        order = order[:args.batch]+order[-args.batch:]
    start = monotonic()
    print("Cache",base.name,len(order),Counter(rows[k][2] for k in order),flush=True)
    # Store independent chunks so a partial cache can be continued after an interruption.
    for first in range(0,len(order),512):
        dest = dst/f"frames_{first:06d}.npz"
        if dest.exists() and not args.preflight:
            continue
        indices = order[first:first+512]
        x, y, scores = [], [], []
        for j in range(0,len(indices),args.batch):
            ids = indices[j:j+args.batch]
            inputs = [waves[i] for i in ids]
            texts = [rows[i][3] for i in ids]
            for data, tags, ce, err in encode(guide, inputs, texts):
                x.append(data)
                y.append(tags)
                scores.append((ce,err))
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite validation loss in speech cache")
        if not args.preflight:
            tmp = dest.with_suffix(".partial")
            with tmp.open("wb")as f:
                np.savez(f,ids=indices,features=np.concatenate(x),labels=np.concatenate(y),
                         frames=list(map(len,x)),tokens=list(map(len,y)),quality=np.asarray(scores,dtype=np.float32))
            tmp.replace(dest)
        print("Cached",base.name,first+len(x),len(order),"frames",sum(map(len,x)),
              "conditional CE, error",np.mean(scores,0).round(4).tolist(),
              "seconds",round(monotonic()-start,1),"peak GiB",
              round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)


def run(args):
    torch.set_num_threads(1)
    guide = AedGuide(args.source,torch.device("cuda"))
    quantize_aed(guide.model,calibration=args.calibration)
    state = restore_aed_vectors(guide.model,args.vectors,args.calibration)
    enable_aed_activation8(guide.model)
    cfg = dict(encoder="/".join(args.vectors.parts[-2:]),calibration=args.calibration.name,
               step=state["step"],activation8=True)
    for root in args.roots:
        cache(guide,args,root,cfg)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("source","vectors","calibration","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--roots",type=Path,nargs="+",required=True)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--preflight",action="store_true")
    run(p.parse_args())

