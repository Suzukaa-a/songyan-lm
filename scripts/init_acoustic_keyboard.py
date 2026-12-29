#!/usr/bin/env python3
"""Keep the trained MoE keyboard when introducing CTC word boundaries.

Usage: PYTHONPATH=src python scripts/init_acoustic_keyboard.py --model FILE \
    --tokenizer FILE --labels FILE --counts FILE --out DIR
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from songyan_omni.acoustic_vocabulary import fit_vocabulary, retained, source_pieces
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def warm_start(checkpoint, old, new):
    spec = checkpoint["spec"]
    weights = {k: v for k, v in checkpoint["model"].items()
               if k.startswith("net.") and not k.startswith("net.audio_frontend.")}
    name = "net.embed_tokens.weight"
    embedding = weights[name]
    changed = []
    pieces, offsets = [], []
    for i, (a, b) in enumerate(zip(old.id_to_bytes, new.id_to_bytes, strict=True)):
        if a != b:
            changed.append(i)
            offsets.append(len(pieces))
            pieces.extend(old.encode_bytes(b))
    if changed:
        initial = F.embedding_bag(torch.tensor(pieces), embedding.float(), torch.tensor(offsets), mode="mean")
        weights[name] = embedding.index_copy(0, torch.tensor(changed), initial.to(embedding.dtype))
    return dict(step=checkpoint["step"], spec=dict(kind="mobile", decoder=spec["decoder"], indices=[]),
                model=weights)


def main(args):
    old = SongyanUnifiedTokenizer.load(args.tokenizer)
    pieces = source_pieces(json.loads(args.labels.read_text()))
    counts = json.loads(args.counts.read_text())
    tok = fit_vocabulary(old, pieces, counts, args.weight, mixed=True, cover=args.cover)
    print(retained(old, tok, pieces, counts))
    state = torch.load(args.model, map_location="cpu", weights_only=True, mmap=True)
    print("Initial model", state["step"], state["spec"], state.get("encoder_window_mode"),
          state.get("encoder_lora_active"), state.get("speech_text_ffn_dim"))
    key = warm_start(state, old, tok)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(key, args.out / "keyboard.pt")
    tok.save(args.out / "tokenizer.json")
    print("Keyboard parameters", sum(p.numel() for p in key["model"].values()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("model", "tokenizer", "labels", "counts", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--weight", type=float, default=1.)
    ap.add_argument("--cover", action="store_true", help="Keep all Chinese and English acoustic pieces")
    main(ap.parse_args())
