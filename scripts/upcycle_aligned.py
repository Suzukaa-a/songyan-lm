#!/usr/bin/env python3
"""Create sparse experts from dense layers using only training inputs for calibration.

Usage: PYTHONPATH=src python scripts/upcycle_aligned.py --model FILE --tokenizer FILE \
  --typing DIR --typing-tokenizer FILE --speech DIR --shared 1024 --experts 8 --active 2 --out FILE
"""
import argparse
from pathlib import Path

import torch

from profile_aligned_decoder import calibration, observed_loss
from songyan_omni.aligned import AlignedModel
from songyan_omni.aligned_experts import upcycle
from songyan_omni.structured import live_positions
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream


def collect(model, batches, per_batch):
    inputs = [[] for _ in model.decoder.layers]
    handles = []

    def record(rows):
        def save(module, args):
            x = args[0]
            rows.append(x.reshape(-1, x.size(-1)).index_select(0, selected))
        return save

    try:
        for layer, rows in zip(model.decoder.layers, inputs, strict=True):
            handles.append(layer.mlp.register_forward_pre_hook(record(rows)))
        for x, index, _, speech_labels in batches:
            if model.response is not None:
                model.response.supervise(index, speech_labels)
            live = live_positions(x, index).flatten().nonzero().flatten()
            selected = live[torch.randperm(len(live), device=x.device)[:per_batch]]
            model.decoder(inputs_embeds=x, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return inputs


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    for name in ("model", "tokenizer", "typing", "speech", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--typing-tokenizer", type=Path)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--batches", type=int, default=24)
    ap.add_argument("--per-batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=684192)
    ap.add_argument("--shared", type=int, required=True)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--active", type=int, default=2)
    opts = ap.parse_args()
    if not 0 < opts.active < opts.experts:
        ap.error("Choose a positive number of active experts below the total")
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    speech = SpeechStream(opts.speech, opts.batch, seed=opts.seed, workers=4, dense_csw=.65,
                          speech_shares=dict(cmn=27, csw=25, en=25, regional_cmn=8, yue=15))
    try:
        torch.manual_seed(opts.seed)
        model = AlignedModel.from_checkpoint(opts.model, tok).eval().bfloat16().cuda()
        if "experts" in model.spec:
            ap.error("Select a dense checkpoint")
        size = model.spec["decoder"]["intermediate_size"]
        width, remainder = divmod(size - opts.shared, opts.experts)
        if width <= 0 or remainder or width % 16:
            ap.error("Each routed group needs an equal positive multiple of 16 channels")
        config = dict(shared=opts.shared, width=width, experts=opts.experts, active=opts.active)
        audio, text = calibration(model, opts, speech)
        # These disjoint batches are for checking the conversion, never for routing.
        held_audio, held_text = [], []
        for batches, check in ((audio, held_audio), (text, held_text)):
            for _ in range(max(1, opts.batches // 5)):
                check.append(batches.pop())
    finally:
        speech.close()
    print("Dense", observed_loss(model, held_audio), observed_loss(model, held_text), flush=True)
    samples = collect(model, audio + text, opts.per_batch)
    print("Split", config, "tokens", sum(map(len, samples[0])), flush=True)
    ratios = []
    for layer, batch in zip(model.decoder.layers, samples, strict=True):
        layer.mlp, capture = upcycle(layer.mlp, torch.cat(batch), config)
        ratios.append(capture.item())
        batch.clear()
    model.spec["experts"] = config
    model.eval()
    print("Channel contribution retained", [round(x, 3) for x in ratios], flush=True)
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    partial = opts.out.with_suffix(".partial")
    state = {k: w.cpu() for k, w in model.state_dict().items()}
    torch.save(dict(model=state, spec=model.spec, step=0, encoder_top=0, encoder_lora_active=False,
                    speech_text_ffn_dim=0, encoder_window_mode="noncausal_104"), partial)
    sparse = AlignedModel.from_checkpoint(partial, tok).eval().bfloat16().cuda()
    print("Sparse", observed_loss(sparse, held_audio), observed_loss(sparse, held_text), flush=True)
    total = sum(p.numel() for name, p in sparse.named_parameters() if not name.startswith("encoder."))
    skip = (opts.experts - opts.active) * 3 * width * model.embed.embedding_dim * len(model.decoder.layers)
    print("Keyboard", total, "active", total-skip, "audio", sum(p.numel() for p in model.encoder.parameters()))
    partial.replace(opts.out)


if __name__ == "__main__":
    main()
