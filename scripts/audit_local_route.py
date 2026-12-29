#!/usr/bin/env python3
"""Compare word- and frame-local speech routing on development audio, with fixed acoustic weights.

Usage: python scripts/audit_local_route.py --pool pool --acoustic sense_small --speech readSpeech \
    --base turnRouted/step_001400.pt --expert phraseDepth/step_007500.pt \
    --router temporalRoute/step_002000.pt --data sourceDev --golden public_eval --narration spokenR4
"""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.acoustic_prompt import block
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert
from train_long_speech import heldout, detect, load_detector
from train_speech_mode import load_trunk
from validate_source_speech import conversation
from validate_shared_speech import narration


def prepared(args):
    samples = []
    if args.meeting:
        from validate_meeting_duration import recordings
        samples.extend((wave, target, "cmn", "far_field") for _, wave, _, target, _ in recordings(args.meeting))
        if not args.include_speech:
            return samples
    samples.extend(r for r, _ in conversation(args.data, args.golden))
    samples.extend(x for x in heldout(args.speech, 96, join_limit=32*16000) if x[-1] != "quiet")
    samples.extend(narration(args.narration))
    return samples


def local_words(peaks, lengths, languages):
    """Estimate switch neighbourhoods using a first decoding pass, without transcripts."""
    lang = languages[peaks].masked_fill(peaks == 0, -1)
    valid = torch.arange(lang.size(1), device=lang.device)[None] < torch.as_tensor(lengths, device=lang.device)[:, None]
    labels = torch.stack([valid & (lang == i) for i in (0, 1)], 1)
    evidence = F.max_pool1d(labels.float(), 51, stride=1, padding=25)
    both = evidence.amin(1, keepdim=True)
    # Smooth at either end so the local change does not switch off halfway through a phoneme.
    return F.avg_pool1d(both, 17, stride=1, padding=8, count_include_pad=False).squeeze(1)


def weights(router, h, mask, words):
    valid = mask[:, 0, 4:].bool()
    whole = (router.decide(h, mask).argmax(-1) == 1)
    local = router.local_scores(h, mask, radius=40)
    use = local.argmax(-1) == 0
    confidence = local.softmax(-1)[..., 0]

    def expand(x):
        x = x * valid
        query = x.sum(1, keepdim=True)/valid.sum(1, keepdim=True).clamp_min(1)
        return torch.cat((query.expand(-1, 4), x), 1)

    return dict(global_gate=whole.float(), forced=torch.ones_like(whole).float(),
                half=torch.full_like(whole, .5, dtype=torch.float),
                local=expand(use.float()), soft=expand(confidence), switch=expand(words),
                bilingual=expand(torch.maximum(words, .5*confidence)))


@contextmanager
def prefix(draft, depth):
    state = []

    def save(_layer, _args, outputs):
        state.extend(outputs[:2])

    hook = block(draft.speech.encoder, depth).register_forward_hook(save)
    try:
        yield state
    finally:
        hook.remove()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.20)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    if args.adapter and not args.conditional:
        from songyan_omni.depth_training import merge_shared
        merge_shared(draft.speech.encoder, torch.load(args.adapter, weights_only=True, map_location="cpu"))
    voice = load_detector(args.pool/"voice.pt")
    gate_state = torch.load(args.router, map_location="cpu", weights_only=True)
    router = EarlySpeechMode.restore(gate_state).eval().cuda()
    state = torch.load(args.expert, weights_only=True, map_location="cpu")
    expert = UpperExpert.from_shared(draft.speech.encoder, router.depth, state).eval().cuda()
    print("Local route setup", state["step"], state["spec"]["rank"], gate_state["step"], router.spec, flush=True)
    if args.conditional:
        update = torch.load(args.adapter, weights_only=True, map_location="cpu")
        if update["spec"].get("after") != router.depth:
            raise ValueError("Use an update trained above this route")
        continuous = UpperExpert.from_shared(draft.speech.encoder, router.depth, update).eval().cuda()
        print("Local route update", update["step"], continuous.spec, flush=True)
    samples = sorted(prepared(args), key=lambda row: len(row[0]))
    table = defaultdict(list)
    begin = monotonic()
    with trunk.attach(draft.speech.encoder) as routes:
        for i in range(0, len(samples), args.batch):
            part = samples[i:i+args.batch]
            waves = [r[0] for r in part]

            def predict():
                routes.clear()
                z, sizes, h, q = acoustic_forward(draft, waves)
                keep = (detect(voice, h, q, sizes) >= math.log(.0001/.9999)).tolist()
                text = draft.speech.decode(z, sizes)
                return [t if k else "" for t, k in zip(text, keep, strict=True)], z.argmax(-1), sizes

            if args.conditional:
                from songyan_omni.speech_mode import varying_expert
                # Use only the available waveform and the unchanged local detector.
                duration = torch.tensor([len(w)/16000 for w in waves], device="cuda")
                scale = ((duration-10)*.1).clamp(0., 1.)[:, None]
                with varying_expert(draft.speech.encoder, expert, router) as gate:
                    predictions = {"original": predict()[0]}
                    complement = 1-gate["gain"]
                    for name, factor in (("all", None), ("complement", complement),
                                         ("long", scale), ("long_complement", scale*complement)):
                        if factor is not None and not factor.any():
                            predictions[name] = predictions["original"]
                        else:
                            with continuous.install(draft.speech.encoder, factor):
                                predictions[name] = predict()[0]
            elif args.only_local:
                from songyan_omni.speech_mode import varying_expert
                with varying_expert(draft.speech.encoder, expert, router):
                    predictions = {"soft": predict()[0]}
            else:
                with prefix(draft, router.depth) as stored:
                    first, peaks, sizes = predict()
                words = local_words(peaks, sizes, draft.speech.languages)
                choices = weights(router, *stored, words)
                predictions = {"shared": first}
                for name, coeff in choices.items():
                    with expert.install(draft.speech.encoder, coeff):
                        predictions[name] = predict()[0]
            for k, (_, target, lang, group) in enumerate(part):
                errors = [100*compute_normalized_mer(target, row[k], lang=lang, yue_semantic_parity=False)
                          for row in predictions.values()]
                table[group].append(errors)
            if not i or i % (args.batch*20) == 0:
                print("Local route progress", i+len(waves), "of", len(samples), round(monotonic()-begin,1),
                      "GiB", round(torch.cuda.max_memory_allocated()/2**30,2), flush=True)
    print("Local route columns", *predictions, flush=True)
    for group, values in table.items():
        print("Local route scores", group, len(values), np.round(np.mean(values, axis=0), 3).tolist(), flush=True)
    draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("pool", "acoustic", "base", "router", "expert"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("speech", "data", "golden", "narration", "meeting"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--adapter", type=Path, help="Merge a shared acoustic update under the frozen route")
    p.add_argument("--batch", type=int, default=22)
    p.add_argument("--only-local", action="store_true")
    p.add_argument("--conditional", action="store_true", help="Compare duration and gate-conditioned updates")
    p.add_argument("--include-speech", action="store_true")
    args = p.parse_args()
    if args.conditional and not args.adapter:
        p.error("Provide --adapter to compare conditional routing")
    if (not args.meeting or args.include_speech) and not all((args.speech, args.data, args.golden, args.narration)):
        p.error("Provide a meeting directory or all development splits")
    run(args)
