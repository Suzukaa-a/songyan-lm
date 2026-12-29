#!/usr/bin/env python3
"""Separate the independently loadable keyboard and optional acoustic weights.

Usage: PYTHONPATH=src python scripts/split_unified_weights.py --model PATH --tokenizer FILE --out DIR
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def split(source: Path, tokenizer: Path, out: Path):
    payload = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    spec = payload["spec"]
    if spec.get("temporary_tokens") or spec.get("native_control"):
        raise ValueError("Choose a final 24,576-row checkpoint before splitting the keyboard and audio weights")
    out.mkdir(parents=True, exist_ok=False)
    weights = payload["model"]
    shared, acoustic = {}, {}
    for name, tensor in weights.items():
        if name.startswith(("encoder.", "net.audio_frontend.", "acoustic.", "cross_attention.")):
            acoustic[name] = tensor
        else:
            shared[name] = tensor
    if not acoustic:
        raise ValueError("This checkpoint has no audio component")
    keyboard_spec = dict(spec, indices=[]) if spec.get("kind") == "mobile" else dict(spec, tier="")
    keyboard_spec.pop("ctc_classes", None)
    keyboard_spec.pop("acoustic_experts", None)
    common = dict(step=payload["step"], spec=keyboard_spec)
    torch.save(dict(**common, model=shared), out / "keyboard.pt")
    torch.save(dict(step=payload["step"], spec=spec, model=acoustic), out / "audio.pt")
    SongyanUnifiedTokenizer.load(tokenizer).save(out / "tokenizer.json")
    report = dict(step=payload["step"], keyboard_params=sum(p.numel() for p in shared.values()),
                  audio_params=sum(p.numel() for p in acoustic.values()),
                  keyboard_bytes=(out/"keyboard.pt").stat().st_size,
                  audio_bytes=(out/"audio.pt").stat().st_size)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    for name in ("model", "tokenizer", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    split(args.model, args.tokenizer, args.out)
