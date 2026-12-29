#!/usr/bin/env python3
"""Check how often the model already prefers the correct side of a training pair.

Usage: python scripts/audit_matched_speech.py --pool pool --acoustic sense_small \
    --base turnRouted/step_001400.pt --shared sharedDepth/step_002500.pt \
    --speech readSpeech --source-dev sourceDev --paired switchPairs/readSpeech_pairs.jsonl.gz
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
import torch

from eval_upper_expert import load_evaluation_trunk
from songyan_omni.matched_speech import PairedTurns
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.unified_batches import read_record


def report(name, margins):
    both = np.asarray(margins)
    valid = np.isfinite(both).all(axis=1)
    x = both[valid]
    print("Margin", name, len(x), "of", len(both), "full, cut",
          "errors", (x <= 0).sum(0).tolist(), "within 2", (x < 2).sum(0).tolist(),
          "within 6", (x < 6).sum(0).tolist(), "q10, median",
          np.round(np.quantile(x, [.1, .5], axis=0), 2).tolist(), flush=True)


@torch.no_grad()
def run(args):
    pairs = PairedTurns(args.speech, args.paired, 46314, args.batch, source_dev=args.source_dev)
    print("Isolated pairs", len(pairs.items), Counter(row["kind"] for _, row in pairs.items), flush=True)
    selected = random.Random(379).sample(pairs.items, min(args.count, len(pairs.items)))
    selected.sort(key=lambda item: item[1]["full"]["end"]-item[1]["full"]["start"])
    draft, trunk = load_evaluation_trunk(args)
    graph = SurfaceCTC(draft.speech.pieces)
    groups = defaultdict(list)
    try:
        with trunk.attach(draft.speech.encoder) as routes:
            for i in range(0, len(selected), args.batch):
                block = selected[i:i+args.batch]
                waves, texts = [], []
                for source, row in block:
                    audio = read_record(args.speech, source)
                    for crop in (row["full"], row["cut"]):
                        waves.append(audio[crop["start"]:crop["end"]])
                        texts.append(crop["text"])
                routes.clear()
                z, sizes, _, _ = acoustic_forward(draft, waves)
                positive = graph.losses(z, sizes, texts)
                negative = graph.losses(z, sizes, [texts[j ^ 1] for j in range(len(texts))])
                margins = (negative-positive).view(-1, 2).cpu().tolist()
                for (_, row), delta in zip(block, margins, strict=True):
                    for key in ("all", row["kind"], row["side"]):
                        groups[key].append(delta)
                del z
    finally:
        draft.close()
    for key in sorted(groups):
        report(key, groups[key])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "base", "shared", "speech", "source-dev", "paired"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--count", type=int, default=1200)
    run(p.parse_args())
