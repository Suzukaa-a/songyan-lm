#!/usr/bin/env python3
"""Localize interference between two complete utterances in same-speaker validation pairs.

Usage: python scripts/audit_switch_attention.py --pool pool --acoustic sense_small \
    --data sourceDev --golden public_eval --base turnRouted/step_001400.pt \
    --shared wholeDepth/step_002500.pt
The splice time is known for this controlled diagnostic. No cuts or labels are passed to
the recognizer in normal validation or deployment.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
import math
from pathlib import Path

import torch

from analyze_unified_csw import errors
from audit_whole_switches import pairs
from eval_upper_expert import load_evaluation_trunk
from songyan_omni.acoustic_prompt import block
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from train_long_speech import load_detector, detect
from validate_source_speech import conversation


def attention_window(t, ends):
    # Keep the four original prompt queries and the SANM convolution untouched.
    positions = torch.arange(t, device=ends.device)
    first = positions[None] < ends[:, None]
    prompt = positions < 4
    return (first[:, :, None] == first[:, None, :]) | prompt[None, :, None] | prompt[None, None, :]


def intervene(stack, encoder, start, end):
    state = {}

    def limit(module, inputs, kwargs):
        frames = inputs[0]
        if "window" not in state:
            state["window"] = attention_window(frames.shape[1], state["ends"])
        kwargs["mask_att_chunk_encoder"] = state["window"]
        return inputs, kwargs
    for i in range(start, end+1):
        hook = block(encoder, i).self_attn.register_forward_pre_hook(limit, with_kwargs=True)
        stack.callback(hook.remove)
    return state


@torch.inference_mode()
def run(args):
    draft, trunk = load_evaluation_trunk(args)
    detector = load_detector(args.pool/"voice.pt")
    examples, _, merged = pairs(list(conversation(args.data, args.golden)))
    merged.sort(key=lambda ids: len(examples[ids[-1]][0]))
    truth = [tokenize_for_mer(row[1]) for row in examples]
    baseline = {}
    for start, end in [(1, 0), (1, 70), (1, 35), (36, 70)]:
        results = defaultdict(Counter)
        with ExitStack() as stack:
            routes = stack.enter_context(trunk.attach(draft.speech.encoder))
            intervention = intervene(stack, draft.speech.encoder, start, end)
            for i in range(0, len(merged), args.batch):
                batch = merged[i:i+args.batch]
                waves = [examples[k][0] for _, _, k in batch]
                # The 100 ms gap sits between two unmodified waveforms. LFR advances by 60 ms.
                splits = [4 + round((len(examples[a][0]) + 800) / 960) for a, _, _ in batch]
                intervention.clear()
                intervention["ends"] = torch.tensor(splits, device="cuda")
                routes.clear()
                z, sizes, h, q = acoustic_forward(draft, waves)
                voice = detect(detector, h, q, sizes) >= math.log(.0001/.9999)
                outputs = draft.speech.decode(z, sizes)
                for (a, b, k), output, valid in zip(batch, outputs, voice.tolist(), strict=True):
                    kind = "same" if truth[a][0].isascii() == truth[b][0].isascii() else "different"
                    stats = errors(truth[a]+truth[b], tokenize_for_mer(output) if valid else [])
                    results[kind].update(stats)
                    delta = stats["edits"] - baseline.setdefault(k, stats["edits"])
                    results[kind].update(better=int(delta < 0), worse=int(delta > 0))
                del z, h, q
        for key, r in results.items():
            def pct(x, total):
                return round(100*r[x]/max(1, r[total]), 3)
            print("Attention", (start, end), key, r["clips"], "micro", pct("edits", "units"),
                  "en_del", pct("en_deleted", "en"), "zh_del", pct("zh_deleted", "zh"),
                  "switch", pct("joined_correct", "transitions") if r["transitions"] else None,
                  "better", r["better"], "worse", r["worse"], flush=True)
    print("Peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
    draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "data", "golden", "base", "shared"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    run(p.parse_args())
