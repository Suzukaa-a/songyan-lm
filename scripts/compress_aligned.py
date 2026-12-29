#!/usr/bin/env python3
"""Construct a smaller ASR and keyboard decoder from training activation statistics.

Usage: PYTHONPATH=src python scripts/compress_aligned.py --model FILE --tokenizer FILE \
  --typing DIR --typing-tokenizer FILE --speech DIR --plan layers.json --drop 4 --kv 6 --mlp 2560 --out FILE
"""
import argparse
import json
from pathlib import Path

import torch

from profile_aligned_decoder import calibration, observed_loss
from songyan_omni.aligned import AlignedModel
from songyan_omni.structured import ActivationMoments, compress_layer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream


def compress(model, keep, audio, text, opts):
    cfg = model.spec["decoder"].copy()
    ratio = cfg["num_attention_heads"] // cfg["num_key_value_heads"]
    cfg.update(num_hidden_layers=len(keep), num_key_value_heads=opts.kv, num_attention_heads=ratio*opts.kv,
               intermediate_size=opts.mlp)
    layers = [model.decoder.layers[j] for j in keep]
    ranking = (torch.load(opts.ffn_ranking, weights_only=True, map_location=model.embed.weight.device)
               if opts.ffn_ranking else None)
    stats = ActivationMoments(layers)
    try:
        for x, ix, _, speech_labels in audio + text:
            if model.response is not None:
                model.response.supervise(ix, speech_labels)
            stats.batch(x, ix)
            model.decoder(inputs_embeds=x, use_cache=False)
    finally:
        stats.close()
    state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith(("decoder.layers.", "response.layers."))}
    for i, layer in enumerate(layers):
        if model.response is not None:
            branch = model.response.layers[keep[i]]
            state.update({f"response.layers.{i}."+k: w.cpu() for k, w in branch.state_dict().items()})
        weights = compress_layer(layer, stats.stats, i, kv=opts.kv, ratio=ratio, dim=cfg["head_dim"],
                                 mlp=opts.mlp, ridge=opts.ridge,
                                 priority=ranking[keep[i]] if ranking is not None else None)
        state.update({f"decoder.layers.{i}."+k: w.cpu() for k, w in weights.items()})
    return dict(model=state, spec=dict(model.spec, decoder=cfg), step=0, encoder_top=0, encoder_lora_active=False,
                speech_text_ffn_dim=0, encoder_window_mode="noncausal_104")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    for name in ("model", "tokenizer", "typing", "speech", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--typing-tokenizer", type=Path)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--ffn-ranking", type=Path, help="Per-layer scores from profile_ffn.py")
    ap.add_argument("--drop", type=int, default=0)
    ap.add_argument("--kv", type=int, required=True)
    ap.add_argument("--mlp", type=int, required=True)
    ap.add_argument("--ridge", type=float, default=.12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--batches", type=int, default=24)
    ap.add_argument("--seed", type=int, default=73098)
    opts = ap.parse_args()
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    speech = SpeechStream(opts.speech, opts.batch, seed=opts.seed, hotwords=0., workers=4, dense_csw=.65,
                          speech_shares=dict(cmn=27, csw=25, en=25, regional_cmn=8, yue=15))
    try:
        model = AlignedModel.from_checkpoint(opts.model, tok).eval().bfloat16().cuda()
        audio, text = calibration(model, opts, speech)
    finally:
        speech.close()
    if opts.drop:
        keep = json.loads(opts.plan.read_text())["rounds"][opts.drop-1]["retained"]
    else:
        keep = list(range(len(model.decoder.layers)))
    print("Before", observed_loss(model, audio), observed_loss(model, text), flush=True)
    result = compress(model, keep, audio, text, opts)
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    partial = opts.out.with_suffix(".partial")
    torch.save(result, partial)
    smaller = AlignedModel.from_checkpoint(partial, tok).eval().bfloat16().cuda()
    print("Compressed", observed_loss(smaller, audio), observed_loss(smaller, text))
    print("Keyboard", sum(p.numel() for name, p in smaller.named_parameters() if not name.startswith("encoder.")),
          "acoustic", sum(p.numel() for p in smaller.encoder.parameters()))
    partial.replace(opts.out)


if __name__ == "__main__":
    main()
