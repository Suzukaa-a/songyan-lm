#!/usr/bin/env python3
"""Test whether routing English to a dedicated transducer pays for its extra weights.

Usage: PYTHONPATH=src python scripts/eval_english_specialist.py --acoustic DIR --tokenizer FILE \
    --expert DIR --probes FILE --validation DIR --golden DIR --out DIR
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
import sherpa_onnx

from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.acoustic_prompt import block, statistics
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.golden import load_clips
from songyan_omni.prompt_router import route_label
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def margin(observed, probe):
    scores = observed[:, (0, 4)].flatten(1) @ probe[:-1] + probe[-1]
    return (scores[:, 2]-scores[:, [0, 1, 3]].amax(1)).tolist()


def limit(scores, english):
    """At most one in 200 non-English development clips may leave the multilingual encoder."""
    trials = [0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.5, 2.]
    selected = next((v for v in trials if np.mean(scores[~english] > v) <= .005), None)
    if selected is None:
        raise ValueError("No language threshold meets the development condition")
    return dict(margin=selected, english=int(english.sum()), other=int((~english).sum()),
                true_positive=int((scores[english] > selected).sum()),
                false_positive=int((scores[~english] > selected).sum()))


@torch.inference_mode()
def run(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    bank = torch.load(args.probes, map_location="cuda", weights_only=True)
    depths = [26, 70]
    results = {depth: [] for depth in depths}

    def observe(depth):
        def capture(_m, _x, out):
            results[depth].extend(margin(statistics(*out[:2]), bank[depth]))
        return capture

    for depth in depths:
        block(speech.encoder, depth).register_forward_hook(observe(depth))
    valid = validation_clips(args.validation)
    for i in range(0, len(valid), args.batch):
        speech.encode([c.load() for c in valid[i:i+args.batch]])
    labels = np.array([route_label(c.text, c.lang) == 2 for c in valid])
    parameters = {d: limit(np.array(results[d]), labels) for d in depths}
    print("Calibration", parameters, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"calibration.json").write_text(json.dumps(parameters, indent=2))
    for row in results.values():
        row.clear()
    expert = sherpa_onnx.OfflineRecognizer.from_transducer(
        **{k: str(args.expert/(k+".int8.onnx")) for k in ("encoder", "decoder", "joiner")},
        tokens=str(args.expert/"tokens.txt"), model_type="nemo_transducer", num_threads=args.threads)
    clips = load_clips(args.golden)
    auto = []
    start = time.monotonic()
    for i in range(0, len(clips), args.batch):
        frames, _, lengths, _ = speech.encode([c.load() for c in clips[i:i+args.batch]])
        auto.extend(speech.decode(speech.logits(frames), lengths))
    base_time = time.monotonic()-start
    write_predictions(args.out/"auto", clips, auto, [{}]*len(clips), base_time)
    early, late = [np.asarray(results[d]) > parameters[d]["margin"] for d in depths]
    # The late veto can read the complete automatic transcript. The early path cannot.
    conservative = np.array([e and bool(re.search("[A-Za-z]", text)) and not re.search("[\u3400-\u9fff]", text)
                             for text, e in zip(auto, late, strict=True)], dtype=bool)
    selected, elapsed = {}, {}
    for i in np.flatnonzero(early | late):
        stream = expert.create_stream()
        stream.accept_waveform(16000, clips[i].load())
        start = time.monotonic()
        expert.decode_stream(stream)
        elapsed[i] = time.monotonic()-start
        selected[i] = stream.result.text.strip()
        if len(selected) % 100 == 0:
            print(len(selected), "of", int((early | late).sum()), "specialist decodes", flush=True)
    for name, use in (("early", early), ("late", late), ("conservative", conservative)):
        text = [selected[i] if take else auto[i] for i, take in enumerate(use)]
        extra = sum(elapsed[i] for i in np.flatnonzero(use))
        routed = [c for c, y in zip(clips, use, strict=True) if y]
        print(name, dict(Counter(c.split for c in routed)), "s", round(sum(c.seconds for c in routed)),
              "CPU s", round(extra, 2), flush=True)
        write_predictions(args.out/name, clips, text, [dict(english=bool(v)) for v in use], base_time+extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for opt in ("acoustic", "expert", "probes", "tokenizer", "validation", "golden", "out"):
        p.add_argument("--"+opt, type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
