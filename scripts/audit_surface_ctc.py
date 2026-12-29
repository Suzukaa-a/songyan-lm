#!/usr/bin/env python3
"""Measure canonical CTC and boundary-preserving CTC on the same held-out audio.

Usage: python scripts/audit_surface_ctc.py --pool pool --speech readSpeech --acoustic sense_small
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.ctc_equivalence import EquivalentCTC, spoken_word_starts, transcript
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.unified_batches import read_record
from train_deliberation import load_models, validation


@torch.no_grad()
def run(args):
    draft = load_models(args.pool, args.acoustic)
    speech = draft.speech
    surface = SurfaceCTC(speech.pieces)
    equiv = EquivalentCTC(speech.pieces, "cuda")
    rows = validation(args.speech, args.count)
    groups = defaultdict(list)
    missing = Counter()
    start = monotonic()
    with ThreadPoolExecutor(5) as pool:
        for first in range(0, len(rows), args.batch):
            batch = rows[first:first+args.batch]
            waves = list(pool.map(lambda r: read_record(args.speech, r), batch))
            z, sizes, _, _ = acoustic_forward(draft, waves)
            texts = [r["text"] for r in batch]
            raw = speech.decode(z, sizes)
            loss = surface.losses(z, sizes, texts).tolist()
            labels, keep = speech.targets([spoken_word_starts(transcript(t)) for t in texts], sizes)
            seq = [equiv.targets(s) for s in labels]
            old = {}
            if seq:
                logp = equiv.merge(z[keep]).log_softmax(-1).transpose(0,1).contiguous()
                ids = torch.tensor([t for s in seq for t in s], device=logp.device, dtype=torch.long)
                costs = F.ctc_loss(logp, ids, [sizes[i] for i in keep], list(map(len, seq)), reduction="none")
                old.update(zip(keep, costs.tolist(), strict=True))
            for i, r in enumerate(batch):
                ref, hyp = map(tokenize_for_mer, (texts[i], raw[i]))
                tag = r["group"]
                missing["total"] += 1
                if not np.isfinite(loss[i]):
                    missing["graph"] += 1
                if i not in old or not np.isfinite(old[i]):
                    missing["fixed"] += 1
                    continue
                if not ref or not np.isfinite(loss[i]):
                    continue
                metrics = [old[i]/len(ref), loss[i]/len(ref), (old[i]-loss[i])>2., (old[i]-loss[i])< -2.]
                groups[tag].append(metrics)
                if ref == hyp:
                    groups[tag+"_exact"].append(metrics)
            if not first or (first//args.batch)%20 == 0:
                print(first+len(batch), "of", len(rows), "seconds", round(monotonic()-start, 2), flush=True)
    draft.close()
    print("Unalignable", dict(missing), "canonical, surface, P(diff>2), P(diff<-2)")
    for tag, vals in sorted(groups.items()):
        print(tag, len(vals), np.mean(vals, axis=0).round(4).tolist())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "speech"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--count", type=int, default=384)
    run(parser.parse_args())

