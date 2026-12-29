#!/usr/bin/env python3
"""Score Hojo-ASR on unprompted recordings without exposing file names or context.

Usage: python scripts/eval_hojo_speech.py --model experts/hojo_asr --golden public_eval --out verdict/hojo
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.golden import load_clips, score


@torch.inference_mode()
def recognize(args):
    from hojo_asr import HOJO_ASR

    clips = load_clips(args.golden, per_split=args.per_split)
    model = HOJO_ASR.load_model(str(args.model), device="cuda:0", local_files_only=True)
    model.config.generate.num_beams = args.beam
    model.config.generate.max_new_tokens = args.limit
    params = sum(t.numel() for t in model.parameters())
    print("Parameters", params, "package", version("hojo-asr"), model.config.generate, flush=True)
    start = monotonic()
    args.out.mkdir(exist_ok=True, parents=True)
    hyp = []
    with (args.out / "predictions.jsonl").open("w") as out:
        for i in range(0, len(clips), args.batch):
            batch = clips[i:i+args.batch]
            raw = [c.path.read_bytes() for c in batch]
            rows = model.run_infer(raw, batch_size=len(batch))
            for clip, row in zip(batch, rows, strict=True):
                text = row["text"].strip()
                hyp.append(text)
                print(json.dumps(dict(split=clip.split, id=clip.uid, hyp=text), ensure_ascii=False), file=out)
            out.flush()
            if not i or len(hyp) % (args.batch*4) == 0 or len(hyp) == len(clips):
                print("Evaluated", len(hyp), "of", len(clips), "seconds", round(monotonic()-start, 1),
                      "GPU GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    elapsed = monotonic() - start
    metrics = score(clips, hyp)
    metrics.update(model="HojoAI/Hojo-ASR-V1", package=version("hojo-asr"), parameters=params,
                   seconds=elapsed, beam=args.beam, max_new_tokens=args.limit, context=False,
                   rtf=elapsed/sum(c.seconds for c in clips), per_split=args.per_split)
    (args.out/"metrics.json").write_text(json.dumps(metrics, indent=2))
    print("MER", metrics.get("clean7_mer_pct"), "nonempty",
          sum(v.get("nonempty", 0) for v in metrics["splits"].values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("golden", "model", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--per-split", type=int, default=0)
    recognize(p.parse_args())

