#!/usr/bin/env python3
"""Measure Ming-ASR without any file, language or topic hints.

Usage: python scripts/eval_ming_speech.py --model experts/ming_asr --golden public_eval \
    --out verdict/ming --batch 32 --grouped
"""
import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import sys
from time import monotonic

import torch
from torch.nn import functional as F

from songyan_omni.golden import load_clips, score


def grouped_moe(w_in, w_out, limit, x, ids, prob):
    # Sort once for both projections. Empty experts have repeated offsets.
    flat = ids.flatten()
    weights = torch.zeros(len(w_in), device=x.device, dtype=torch.int32)
    weights.scatter_add_(0, flat, torch.ones_like(flat, dtype=weights.dtype))
    ends = weights.cumsum(0, dtype=torch.int32)
    order = flat.argsort()
    u = x[order // ids.shape[-1]]
    gate, up = torch._grouped_mm(u, w_in, offs=ends).chunk(2, -1)
    if limit is None:
        hidden = (F.silu(gate.float()) * up.float()).to(gate.dtype)
    else:
        hidden = F.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)
    values = torch._grouped_mm(hidden, w_out, offs=ends)
    original = torch.empty_like(values)
    original[order] = values
    return (original.view(*ids.shape, -1).to(prob.dtype) * prob[..., None]).sum(1).to(x.dtype)


def pack_experts(net):
    # Stock inference synchronizes with the host once per layer per token.
    # Verify on fixed activations before replacing its loop with grouped GEMM.
    rng = torch.Generator(device=net.device).manual_seed(17)
    checked = []
    for m in net.modules():
        if not hasattr(m, "moe_infer"):
            continue
        layers = m.experts
        a = torch.stack([torch.cat((e.gate_proj.weight, e.up_proj.weight)) for e in layers]).mT
        b = torch.stack([e.down_proj.weight for e in layers]).mT
        fn = partial(grouped_moe, a, b, layers[0].swiglu_limit)
        xs = torch.randn(1, 43, a.shape[-2], device=a.device, dtype=a.dtype, generator=rng)
        ids, weights, _ = m.gate(xs)
        ref = m.moe_infer(xs[0], ids, weights)
        fast = fn(xs[0], ids, weights)
        err = (fast.float() - ref.float()).norm() / ref.float().norm()
        checked.append(float(err))
        m.moe_infer = fn
    print("Checked expert layers", len(checked), "peak relative difference", max(checked), flush=True)
    if not all(v < .008 for v in checked):
        raise ValueError("Grouped and ungrouped expert outputs disagree")


def build_inputs(processor, request, batch, frames, eos):
    signals = [request(processor, (clip.load()[None, :], 16000), audio_chunk_frames=frames) for clip in batch]
    ids = [s.input_ids[0] for s in signals]
    pad = torch.nn.utils.rnn.pad_sequence
    return dict(
        input_ids=pad(ids, batch_first=True, padding_side="left", padding_value=eos),
        attention_mask=pad([s.attention_mask[0] for s in signals], batch_first=True, padding_side="left"),
        audio_feats=pad([s.audio_feats[0] for s in signals], batch_first=True),
        audio_feats_lengths=torch.cat([s.audio_feats_lengths for s in signals]),
        audio_num_clips=torch.ones(len(signals), dtype=torch.long),
    )


@torch.inference_mode()
def evaluate(args):
    from transformers import AutoModelForCausalLM, AutoProcessor, __version__

    sys.path.insert(0, str(args.model.resolve()))
    from asr_request import context_chunk_frames, decode_transcript, prepare_asr_request

    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    eos = model.config.text_config.eos_token_id
    size = sum(t.numel() for t in model.parameters())
    print("Parameters", size, "transformers", __version__, "EOS", eos, flush=True)
    if args.grouped:
        pack_experts(model)
    clips = load_clips(args.golden, per_split=args.per_split)
    # Process clips over 30 seconds separately so short recordings use the default encoder window.
    groups = defaultdict(list)
    for clip in clips:
        groups[context_chunk_frames(clip.seconds)].append(clip)
    args.out.mkdir(exist_ok=True, parents=True)
    transcript = {}
    t0 = monotonic()
    with (args.out / "predictions.jsonl").open("w") as out:
        for frames, rows in groups.items():
            model.config.audio_config.chunk_frames = frames
            for i in range(0, len(rows), args.batch):
                batch = rows[i:i+args.batch]
                inputs = build_inputs(processor, prepare_asr_request, batch, frames, eos)
                inputs = {key: val.to(model.device) for key, val in inputs.items()}
                outputs = model.generate(**inputs, max_new_tokens=args.limit, do_sample=False,
                                         eos_token_id=eos, pad_token_id=eos, no_repeat_ngram_size=10)
                generated = outputs[:, inputs["input_ids"].shape[1]:]
                for clip, ids in zip(batch, generated.tolist(), strict=True):
                    text = decode_transcript(processor.tokenizer, ids)
                    transcript[clip.split, clip.uid] = text
                    print(json.dumps(dict(split=clip.split, id=clip.uid, hyp=text), ensure_ascii=False), file=out)
                out.flush()
                print("Evaluated", len(transcript), "of", len(clips), "tokens", generated.shape[1],
                      "seconds", round(monotonic()-t0, 1),
                      "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    elapsed = monotonic() - t0
    metrics = score(clips, [transcript[c.split, c.uid] for c in clips])
    metrics.update(model="inclusionAI/Ming-3.0-asr-tiny", parameters=size, seconds=elapsed,
                   transformers=__version__, grouped=args.grouped, batch=args.batch, tokens=args.limit,
                   context=False, rtf=elapsed/sum(c.seconds for c in clips), per_split=args.per_split)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("MER", metrics["clean7_mer_pct"], "negatives",
          sum(v.get("nonempty", 0) for v in metrics["splits"].values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "golden", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--per-split", type=int, default=0)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--grouped", action="store_true")
    evaluate(p.parse_args())
