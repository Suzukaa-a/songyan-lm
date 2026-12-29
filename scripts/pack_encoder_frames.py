#!/usr/bin/env python3
"""Cache continuous W8 encoder outputs for matched speech and keyboard experiments.

Usage: python scripts/pack_encoder_frames.py --reader bilingualReader --keyboard pool \
    --packed training/packed/manifest.json --eligible selected/eligible.jsonl.gz \
    --turns cropped/short.jsonl.gz cropped/medium.jsonl.gz --out frames
Only approved training utterances enter these files. Evaluation uses separate PCM.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from speech_training_audio import read, sources
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from train_microphone_encoder import setup


@torch.inference_mode()
def pack(args):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.23)
    net = setup(args.reader).eval()
    mel = MelExtractor(torch.device("cuda"))
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    rows = sources(args)
    groups = [rows[j:j+args.batch] for j in range(0, len(rows), args.batch)]
    if args.preflight:
        groups = [groups[0], groups[len(groups)//2], groups[-2], groups[-1]]
    start = monotonic()
    def load(group):
        waves, text = read([(t, part) for t,part,_,_ in group])
        return waves, [tok.encode(v) for v in text]

    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/"segments.npz").exists():
        raise ValueError("Choose an unused feature directory")
    index = []
    nf = nt = 0
    with (args.out/"audio.f16").open("wb") as fa, (args.out/"targets.u16").open("wb") as ft, \
            ThreadPoolExecutor(max_workers=1) as p:
        future = p.submit(load, groups[0])
        for step, group in enumerate(groups, 1):
            waves, targets = future.result()
            if step < len(groups):
                future = p.submit(load, groups[step])
            with torch.autocast("cuda", torch.bfloat16):
                frames, sizes = net.features(waves, mel)
            active = torch.cat([f[:n] for f, n in zip(frames, sizes, strict=True)])
            values = active.half().cpu().numpy()
            if not np.isfinite(values).all() or len(values) != sum(sizes):
                raise ValueError("Invalid projection output")
            values.tofile(fa)
            np.asarray([t for target in targets for t in target], dtype="<u2").tofile(ft)
            for (_, _, parent, lang), n, ids in zip(group, sizes, targets, strict=True):
                index.append((nf, n, nt, len(ids), parent, lang))
                nf += n
                nt += len(ids)
            if step in (1, len(groups)) or step%100 == 0 or args.preflight:
                print("Frames", step, len(groups), "rows", len(index), "shape", tuple(values.shape),
                      "seconds", round(monotonic()-start,1), "peak GiB",
                      round(torch.cuda.max_memory_allocated()/2**30, 3), flush=True)
    table = np.array([r[:5] for r in index], dtype="<i8")
    print("Units", nt, "frames", nf, "ctc shortfall", int((table[:,1] < table[:,3]).sum()), flush=True)
    with (args.out/"segments.tmp").open("wb") as f:
        np.savez(f, table=table, languages=[r[-1] for r in index], width=values.shape[1],
                 model=str(args.reader), keyboard=str(args.keyboard))
    (args.out/"segments.tmp").replace(args.out/"segments.npz")


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("reader", "keyboard", "packed", "eligible", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--turns", nargs="*", type=Path, default=[])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--preflight", action="store_true")
    pack(parser.parse_args())
