#!/usr/bin/env python3
"""Compare the training batch readout against unpadded, single-recording decoding.

Usage: python scripts/audit_continuous_batches.py --pool pool --acoustic sense_small \
    --base turnRouted/step_001400.pt --speech fastContinuous --narration readConnected
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from train_speech_mode import load_trunk
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.unified_batches import read_record


def selections(roots, readings, size):
    rng = random.Random(19603)
    groups = defaultdict(list)
    for root in [*roots, readings]:
        with (root/"train.jsonl").open() as rows:
            for r in map(json.loads, rows):
                if root == readings and (not r["group"].startswith("narrated_") or r["duration"] < 22):
                    continue
                if r["duration"] >= 22 and not r.get("val_bucket"):
                    groups[r["group"]].append((root, r))
    chosen = []
    for passages in groups.values():
        chosen.extend(rng.sample(passages, min(size, len(passages))))
    rng.shuffle(chosen)
    return chosen


@torch.inference_mode()
def audit(args):
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(3)
    chosen = selections(args.speech, args.narration, args.limit)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    surface = SurfaceCTC(draft.speech.pieces, partial_han=args.partial_han)
    reports = defaultdict(list)
    with trunk.attach(draft.speech.encoder) as routes:
        def run(waves, texts):
            routes.clear()
            z, n, *_ = acoustic_forward(draft, waves)
            nll = surface.losses(z, n, texts)
            return draft.speech.decode(z, n), nll.tolist(), [s[:length].argmax(-1).cpu() for s, length in zip(z, n)]
        for start in range(0, len(chosen), 8):
            rows = chosen[start:start+8]
            waves = [read_record(root, r) for root, r in rows]
            labels = [r["text"] for _, r in rows]
            joint, loss, ids = run(waves, labels)
            phase, _, _ = run([np.pad(w, (2400, 0)) for w in waves], labels)
            for i, ((_, r), w, text) in enumerate(zip(rows, waves, labels, strict=True)):
                solo, raw, one = run([w], [text])
                if one[0].shape != ids[i].shape:
                    raise ValueError("Batch size changed the valid speech length")
                count = len(tokenize_for_mer(text))
                difference = (abs(raw[0]-loss[i])/max(count, 1) if np.isfinite(raw[0]) else float("nan"))
                def mer(hyp):
                    return 100*compute_normalized_mer(text, hyp, lang=r["lang"])
                plain, batched, second = mer(solo[0]), mer(joint[i]), mer(phase[i])
                reports[r["group"]].append([len(w)/16000, plain, batched, second, min(plain, second),
                                           (one[0]!=ids[i]).sum().item(), difference, raw[0]/max(count, 1)])
            if start % 32 == 0:
                print("Checked batches", start+len(rows), "of", len(chosen), flush=True)
    draft.close()
    print("Speech consistency columns seconds, single, grouped, phase, best single view, altered frames, nll gap, nll")
    for name, values in sorted(reports.items()):
        values = np.array(values)
        infeasible = int(np.isinf(values[:, -1]).sum())
        values[~np.isfinite(values)] = np.nan
        print("Speech consistency", name, len(values), np.nanmean(values, axis=0).round(5).tolist(),
              "worst altered frames", int(values[:, 5].max()), "infeasible", infeasible, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("pool", "acoustic", "base", "narration"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--speech", type=Path, nargs="+", required=True)
    p.add_argument("--partial-han", action="store_true")
    p.add_argument("--limit", type=int, default=32)
    audit(p.parse_args())
