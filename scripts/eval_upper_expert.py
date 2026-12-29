#!/usr/bin/env python3
"""Apply the language decision to a shared utterance at the end of block fifty.

Usage: python scripts/eval_upper_expert.py --pool pool --acoustic sense_small --base turnRouted/step_001400.pt \
    --router speechMode/step_000800.pt --mixed topMix/step_001800.pt --english topEnglish/step_001800.pt \
    --golden public_eval --out verdict/topPair
"""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
from time import monotonic

import torch

from analyze_unified_csw import analyze
from eval_ctc_refinement import write_predictions
from songyan_omni.acoustic_prompt import block
from songyan_omni.golden import load_clips
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.speech_mode import EarlySpeechMode, SpeechMode, UpperExpert
from train_long_speech import detect, load_detector
from train_speech_mode import load_trunk


def load_evaluation_trunk(args):
    from songyan_omni.depth_training import merge_shared

    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    if args.shared:
        conf = json.loads((args.shared.parent / "config.json").read_text())
        if Path(conf["base"]) != args.base:
            raise ValueError("Incompatible routed speech checkpoint")
        state = torch.load(args.shared, map_location="cpu", weights_only=True)
        merge_shared(draft.speech.encoder, state)
        print("Folded", state["step"], len(state["spec"]["paths"]), "projections", flush=True)
    return draft, trunk


def restore(args, draft):
    params = torch.load(args.router, weights_only=True, map_location="cpu")
    router = SpeechMode(**params["spec"])
    router.load_state_dict(params["model"])
    print("Speech router", params["step"], params["spec"], flush=True)
    experts = {}
    for idx, role in enumerate(("mixed", "english"), 1):
        path = getattr(args, role)
        if not path:
            continue
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["spec"]["mode"] != role:
            raise ValueError("Unexpected speech expert")
        model = UpperExpert(draft.speech.encoder, data["spec"]["rank"])
        model.load_state_dict(data["model"])
        experts[idx] = model.eval().cuda()
        print("Specialist", role, data["step"], data["spec"], flush=True)
    return router.eval().cuda(), experts


@contextmanager
def route_at_trunk(draft, router, experts, mode):
    result = {}
    early = isinstance(router, EarlySpeechMode)
    depth = router.depth if early else 50
    device = next(draft.speech.encoder.parameters()).device
    weights = {i: torch.empty(0, device=device) for i in experts}

    def choose(_layer, _inputs, outputs):
        h, mask = outputs[:2]
        sizes = mask[:, 0, 4:].sum(1)
        logits = router.decide(h, mask) if early else router(h[:, 4:], sizes)
        selection = logits.argmax(-1)
        if mode == "general":
            selection.zero_()
        elif mode == "always-mixed":
            selection.fill_(1)
        elif mode == "always-english":
            selection.fill_(2)
        for idx, container in weights.items():
            container.resize_(len(h)).copy_(selection == idx)
        result["choice"] = selection
        result["confidence"] = logits.softmax(-1).amax(-1)

    with ExitStack() as group:
        handle = block(draft.speech.encoder, depth).register_forward_hook(choose)
        group.callback(handle.remove)
        for k, expert in experts.items():
            group.enter_context(expert.install(draft.speech.encoder, weights[k]))
        yield result


@torch.inference_mode()
def run(args):
    draft, trunk = load_evaluation_trunk(args)
    router, experts = restore(args, draft)
    voice = load_detector(args.pool/"voice.pt")
    clips = load_clips(args.golden)
    results = {}
    for mode in args.modes:
        start = monotonic()
        texts, stats = [], []
        with trunk.attach(draft.speech.encoder) as gates, route_at_trunk(draft, router, experts, mode) as info:
            for i in range(0, len(clips), args.batch):
                batch = clips[i:i+args.batch]
                gates.clear()
                raw, sizes, hidden, queries = acoustic_forward(draft, [c.load() for c in batch])
                valid = detect(voice, hidden, queries, sizes) >= math.log(.0001/.9999)
                hyp = draft.speech.decode(raw, sizes)
                for ok, text, choice, prob in zip(valid.tolist(), hyp, info["choice"].tolist(),
                                                   info["confidence"].tolist(), strict=True):
                    stats.append(dict(accepted=ok, selected=choice, confidence=prob))
                    texts.append(text if ok else "")
        print(mode, "choices", Counter(s["selected"] for s in stats), flush=True)
        write_predictions(args.out/mode, clips, texts, stats, monotonic()-start)
        results[mode] = {(c.split, c.uid): t for c, t in zip(clips, texts, strict=True)}
    draft.close()
    report = analyze(clips, results)
    (args.out/"switches.json").write_text(json.dumps(report, indent=2))
    for name, src in report.items():
        for mode in args.modes:
            print(name, mode, {k: src[mode][k] for k in ("mer", "span_exact", "switch_exact")}, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("pool", "acoustic", "base", "router", "golden", "out", "mixed", "english"):
        p.add_argument("--"+name, type=Path, required=name not in ("mixed", "english"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--shared", type=Path)
    p.add_argument("--modes", nargs="+", choices=["normal", "general", "always-mixed", "always-english"],
                   default=["normal"])
    run(p.parse_args())

