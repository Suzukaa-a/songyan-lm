#!/usr/bin/env python3
"""Export SongyanOmni v10 checkpoints (or synthetic benchmark models) to .sybase / .sypack / .syasr.

Usage:
  # Export from a trained checkpoint
  .venv/bin/python scripts/export_v10_binaries.py \
      --checkpoint path/to/ckpt.pt \
      --tokenizer artifacts/v10/tokenizer_v10.json \
      --out-dir .scratch/v10_export \
      --embedded-packs cmn,en

  # Export synthetic random weights for a preset tier (benchmarking / integration testing)
  .venv/bin/python scripts/export_v10_binaries.py \
      --tier v10_s --packs cmn,en,yue --embedded-packs cmn,en \
      --tokenizer artifacts/v10/tokenizer_v10.json \
      --out-dir .scratch/v10_s_bench
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.config import SongyanOmniConfig, preset_v10_l, preset_v10_m, preset_v10_s
from songyan_omni.export_v10 import export_v10_bundle
from songyan_omni.model import SongyanOmniV10
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def _load_or_build_model(args: argparse.Namespace) -> SongyanOmniV10:
    packs = tuple(p.strip() for p in args.packs.split(",") if p.strip())
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "config" in ckpt:
            cfg_d = dict(ckpt["config"])
            if "pack_names" in cfg_d:
                cfg_d["pack_names"] = tuple(cfg_d["pack_names"])
            if "engram_layers" in cfg_d:
                cfg_d["engram_layers"] = tuple(cfg_d["engram_layers"])
            if "audio_fusion_layers" in cfg_d:
                cfg_d["audio_fusion_layers"] = tuple(cfg_d["audio_fusion_layers"])
            cfg = SongyanOmniConfig(**cfg_d)
        else:
            cfg = _preset(args.tier, packs)
        state = ckpt.get("model_state_dict", ckpt.get("model", ckpt.get("state_dict", ckpt)))
        has_speech = any(k.startswith("speech_adapter.") or ".speech_ffn." in k for k in state.keys())
        model = SongyanOmniV10(cfg, with_speech_adapter=has_speech)
        # Ensure any extra language packs present in checkpoint are registered before load.
        for k in state.keys():
            if ".pack_ffns." in k:
                pname = k.split(".pack_ffns.", 1)[1].split(".", 1)[0]
                if pname not in model.cfg.pack_names:
                    model.add_language_pack(pname)
        model.load_state_dict(state, strict=True)
        model.eval()
        return model

    torch.manual_seed(args.seed)
    cfg = _preset(args.tier, packs)
    model = SongyanOmniV10(cfg, with_speech_adapter=args.with_speech).eval()
    return model


def _preset(tier: str, packs: tuple[str, ...]) -> SongyanOmniConfig:
    if tier == "v10_l":
        return preset_v10_l(packs=packs)
    if tier == "v10_m":
        return preset_v10_m(packs=packs)
    if tier == "v10_s":
        return preset_v10_s(packs=packs)
    raise ValueError(f"Unknown tier: {tier}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export SongyanOmni v10 binary artifacts (.sybase/.sypack/.syasr)")
    ap.add_argument("--checkpoint", type=str, default="", help="Optional PyTorch checkpoint path")
    ap.add_argument("--tier", type=str, default="v10_s", choices=["v10_s", "v10_m", "v10_l"])
    ap.add_argument("--packs", type=str, default="cmn,en", help="Comma-separated language packs for synthetic export")
    ap.add_argument("--embedded-packs", type=str, default="", help="Comma-separated packs embedded inside .sybase")
    ap.add_argument("--tokenizer", type=str, default=str(ROOT / "artifacts" / "v10" / "tokenizer_v10.json"))
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--embed-dtype", type=str, default="q8_row", choices=["q8_row", "q8_g32", "f16", "f32"])
    ap.add_argument("--engram-dtype", type=str, default="q8_row", choices=["q8_row", "q8_g32", "f16", "f32"])
    ap.add_argument("--bits", type=int, default=None, choices=[3, 4], help="Override QuEST quantization bits (3 or 4)")
    ap.add_argument("--with-speech", action="store_true", help="Include speech adapter (.syasr) in synthetic export")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tokenizer = SongyanUnifiedTokenizer.load(args.tokenizer)
    model = _load_or_build_model(args)
    embedded = tuple(p.strip() for p in args.embedded_packs.split(",") if p.strip())

    report = export_v10_bundle(
        model,
        tokenizer,
        args.out_dir,
        embedded_packs=embedded,
        export_speech=True,
        embed_dtype=args.embed_dtype,
        engram_table_dtype=args.engram_dtype,
        bits_override=args.bits,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
