#!/usr/bin/env python3
"""Test language-conditioned alternatives at stable CTC peaks.

Usage: PYTHONPATH=src python scripts/eval_prompt_peaks.py --route FILE \
    --tokenizer FILE --acoustic DIR --validation DIR --out DIR
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import torch

from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps, FrameRoute, reweight
from songyan_omni.golden import load_clips
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def language_choices(raw, route, languages, sizes):
    valid = torch.arange(raw.size(1), device=raw.device)[None] < torch.tensor(sizes, device=raw.device)[:, None]
    script = languages[raw.argmax(-1)]
    words = (script >= 0) & valid
    p = (route.softmax(-1) * words[:, :, None]).sum(1) / words.sum(1, keepdim=True).clamp_min(1)
    # Retain automatic recognition whenever the same segment contains audible English.
    pure = ~((script == 1) & valid).any(1)
    return torch.where(pure & (p[:, 0] > .8), 1, torch.where(pure & (p[:, 2] > .8), 3, 0))


def blend_peaks(raw, other, languages, sizes, fraction):
    top = raw.argmax(-1)
    mask = torch.arange(raw.size(1), device=raw.device)[None] < torch.tensor(sizes, device=raw.device)[:, None]
    han = (languages[top] == 0) & mask
    han_other = (languages[other.argmax(-1)] == 0) & mask
    valid = han & han_other
    # A different number of CTC events often indicates an unstable prompt.
    same = han.sum(1) == han_other.sum(1)
    selected = raw[valid].lerp(other[valid], fraction)
    update = selected.argmax(-1)
    result = top.clone()
    result[valid] = torch.where(languages[update] == 0, update, top[valid])
    return result, torch.where(same[:, None], result, top)


@torch.inference_mode()
def run(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    payload = torch.load(args.route, map_location="cpu", weights_only=True)
    spec = payload["spec"]["middle"]
    head = FrameRoute(**spec)
    head.load_state_dict({k[7:]: v for k, v in payload["model"].items() if k.startswith("middle.")})
    head.cuda().eval()
    print("Loaded", payload["step"], spec, flush=True)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    taps = AcousticTaps(speech.encoder, spec["depths"])
    clips = validation_clips(args.validation) if args.validation else load_clips(args.golden)
    start = monotonic()
    results, picks, details = defaultdict(list), Counter(), []
    extra = 0.
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        waves = [s.load() for s in batch]
        h, _, sizes, _ = speech.encode(waves)
        route = head(taps.states, sizes)
        raw = reweight(speech.logits(h), speech.languages, route)
        prompts = language_choices(raw, route, speech.languages, sizes)
        values = speech.decode(raw, sizes)
        alt = {k: values.copy() for k in ("full", "blend", "stable")}
        ids = prompts.tolist()
        picks.update(ids)
        details.extend(dict(prompt=p) for p in ids)
        keep = [j for j, p in enumerate(ids) if p]
        if keep:
            extra += sum(batch[j].seconds for j in keep)
            # Same padded batch shape keeps CTC time axes aligned.
            changed, _, _, _ = speech.encode(waves, language_ids=prompts)
            other = speech.logits(changed)[keep]
            old = raw[keep]
            sizes_sel = [sizes[j] for j in keep]
            selection = speech.decode(other, sizes_sel)
            blend, stable = blend_peaks(old, other, speech.languages, sizes_sel, args.fraction)
            for idx, j in enumerate(keep):
                alt["full"][j] = selection[idx]
            for name, path in (("blend", blend), ("stable", stable)):
                for j, row in zip(keep, path.tolist(), strict=True):
                    alt[name][j] = tok.decode(collapse_path(row[:sizes[j]], speech.destination)).strip()
            del other, old
        results["auto"].extend(values)
        for name, texts in alt.items():
            results[name].extend(texts)
        if i % (25*args.batch) == 0:
            print(i, "seconds", round(monotonic()-start, 1), flush=True)
    taps.close()
    print("Prompts", picks, "speech fraction", round(extra/sum(c.seconds for c in clips), 3))
    for name, texts in results.items():
        write_predictions(args.out / name, clips, texts, details, monotonic()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("acoustic", "route", "tokenizer", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    src = parser.add_mutually_exclusive_group(required=True)
    for key in ("validation", "golden"):
        src.add_argument("--"+key, type=Path)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--fraction", type=float, default=.5)
    run(parser.parse_args())
