#!/usr/bin/env python3
"""Measure routing headroom on development audio using distinct existing experts.

Usage: python scripts/audit_expert_range.py --pool pool --acoustic sense_small --speech readSpeech \
    --router styleCue/probe.pt --base turnRouted/step_001400.pt --experts wholeDepth/step_002500.pt \
    phraseDepth/step_007500.pt --data sourceDev --golden public_eval --narration spokenR4
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from eval_upper_expert import route_at_trunk
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert
from train_long_speech import heldout, detect, load_detector
from train_speech_mode import load_trunk
from validate_source_speech import conversation
from validate_shared_speech import narration


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.34)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    voice = load_detector(args.pool/"voice.pt")
    saved = torch.load(args.router, map_location="cpu", weights_only=True)
    router = EarlySpeechMode.restore(saved).eval().cuda()
    branches = []
    for path in args.experts:
        state = torch.load(path, weights_only=True, map_location="cpu")
        branches.append(UpperExpert.from_shared(draft.speech.encoder, router.depth, state).eval().cuda())
        print("Existing expert", path.parent, state["step"], router.depth, state["spec"]["rank"], flush=True)
    samples = [r for r, _ in conversation(args.data, args.golden)]
    samples.extend(x for x in heldout(args.speech, 96, join_limit=32*16000) if x[-1] != "quiet")
    samples.extend(narration(args.narration))
    samples.sort(key=lambda x: len(x[0]))
    table = defaultdict(list)
    decisions = Counter()
    begin = monotonic()
    with trunk.attach(draft.speech.encoder) as routes:
        for i in range(0, len(samples), 24):
            subset = samples[i:i+24]
            waves = [r[0] for r in subset]
            paths, gates = [], []
            for expert in (None, *branches):
                routes.clear()
                with route_at_trunk(draft, router, {1: expert} if expert else {},
                                    "always-mixed" if expert else "normal") as info:
                    z, sizes, h, q = acoustic_forward(draft, waves)
                    if not expert:
                        selection = (info["choice"] == 1).tolist()
                gates.append((detect(voice, h, q, sizes) >= math.log(.0001/.9999)).tolist())
                paths.append(z)
            predictions = []
            for z, can_speak in zip(paths, gates, strict=True):
                words = draft.speech.decode(z, sizes)
                predictions.append([w if allowed else "" for w, allowed in zip(words, can_speak, strict=True)])
            both = draft.speech.decode((paths[0]+paths[1])*.5, sizes)
            alt = draft.speech.decode((paths[1]+paths[2])*.5, sizes)
            for k, (_, ref, lang, group) in enumerate(subset):
                chosen = int(selection[k])
                decisions[group] += chosen
                outputs = [line[k] for line in predictions]
                mix = [both[k] if gates[chosen][k] else "", alt[k] if gates[chosen][k] else ""]
                errors = [100*compute_normalized_mer(ref, text, lang=lang, yue_semantic_parity=False)
                          for text in outputs+mix]
                table[group].append([errors[chosen], *errors, min(errors[:2]), min(errors[:len(branches)+1])])
            del paths, z
            if i % 480 == 0:
                print("Expert comparison", i+len(subset), round(monotonic()-begin, 1), flush=True)
    print("Routing columns", "selected", "shared", *[p.parent.name for p in args.experts],
          "shared_plus_first", "both_experts", "oracle_two", "oracle_all", flush=True)
    for group, values in table.items():
        print("Routing range", group, len(values), "special", decisions[group],
              np.round(np.mean(values, axis=0), 3).tolist(), flush=True)
    draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "speech", "base", "router", "data", "golden", "narration"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--experts", type=Path, nargs="+", required=True)
    args = p.parse_args()
    if len(args.experts) < 2:
        p.error("Specify both conversational alternatives")
    run(args)

