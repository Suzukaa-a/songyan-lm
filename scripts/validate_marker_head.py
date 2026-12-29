#!/usr/bin/env python3
"""Calibrate on disjoint speech, then measure one frozen marker decision on unseen audio.

Usage: python scripts/validate_marker_head.py --pool pool --speech readSpeech --acoustic sense_small \
    --router styleCue/probe.pt --base turnRouted/step_001400.pt --mixed wholeDepth/step_002500.pt \
    --golden public_eval --data sourceDev --narration spokenR4 --head alignedGate/step_002000.pt
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import math
from pathlib import Path

import torch

from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.disfluency import MarkerHead, candidates, choose, separated
from songyan_omni.golden import load_clips, score
from songyan_omni.routed_acoustic import acoustic_forward
from train_long_speech import detect, load_detector
from train_marker_head import frozen_speech, dev_bank, validate
from validate_fleurs import summarize
from validate_meeting_duration import recordings
from validate_rolling_speech import score as edits


@torch.no_grad()
def compare(args, cases, head, draft, routes, detector):
    speech = draft.speech
    ids = head.indices(speech.pieces)
    left, right = [], []
    for start in range(0, len(cases), 24):
        routes.clear()
        z, sizes, h, q = acoustic_forward(draft, cases[start:start+24])
        live = (detect(detector, h, q, sizes) >= math.log(.0001/.9999)).tolist()
        raw = head(draft.taps.states, sizes)
        bank = separated(candidates(z, ids), raw, ids, sizes, args.radius)
        path = choose(bank, raw, ids, args.bias)
        for paths, out in ((z.argmax(-1), left), (path, right)):
            for row, count, accept in zip(paths.tolist(), sizes, live, strict=True):
                tokens = collapse_path(row[:count], speech.destination)
                out.append(speech.tokenizer.decode(tokens).strip() if accept else "")
    return left, right


def evaluate(args, head, draft, routes):
    detector = load_detector(args.pool/"voice.pt")
    print("Held marker decision", args.head.name, "radius", args.radius, "bias", args.bias, flush=True)
    clips = load_clips(args.golden)
    ordered = sorted(enumerate(clips), key=lambda item: item[1].seconds)
    before, after = compare(args, [c.load() for _, c in ordered], head, draft, routes, detector)
    for kind, values in (("draft", before), ("restored", after)):
        hyp = [""] * len(clips)
        for (j, _), v in zip(ordered, values, strict=True):
            hyp[j] = v
        numbers = score(clips, hyp)
        print("Held marker Clean7", kind, round(numbers["clean7_mer_pct"], 4),
              {k: round(v.get("mer_pct", v.get("nonempty")), 3) for k, v in numbers["splits"].items()}, flush=True)
    meetings = recordings(args.meeting)
    before, after = compare(args, [m[1] for m in meetings], head, draft, routes, detector)
    rows = []
    count = defaultdict(Counter)
    for (meeting, _, _, text, _), a, b in zip(meetings, before, after, strict=True):
        ref = tokenize_for_mer(text)
        row = dict(uid=meeting)
        for key, hyp in (("draft", a), ("restored", b)):
            result = edits(ref, hyp, None)
            count[key].update(result)
            row[key] = 100*result["errors"]/result["units"]
        row["gap"] = row["restored"] - row["draft"]
        rows.append(row)
    for key in ("draft", "restored", "gap"):
        print("Held marker meetings", key, summarize(rows, key), dict(count[key]), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "speech", "acoustic", "router", "base", "mixed", "golden", "data", "narration", "head"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--dev-per-group", type=int, default=80)
    p.add_argument("--radius", type=int, default=4)
    p.add_argument("--meeting", type=Path)
    p.add_argument("--bias", type=float)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.19)
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    head = MarkerHead(**checkpoint["spec"]).eval().cuda()
    head.load_state_dict(checkpoint["model"])
    with frozen_speech(args) as (draft, routes):
        if args.meeting:
            if args.bias is None:
                p.error("The held-out comparison requires a fixed bias")
            evaluate(args, head, draft, routes)
        else:
            bank = dev_bank(args, draft, routes, head.indices(draft.speech.pieces))
            validate(head, draft.speech, bank, 0, True)
            validate(head, draft.speech, bank, checkpoint["step"], True, radius=args.radius)

