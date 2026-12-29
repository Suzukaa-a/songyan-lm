#!/usr/bin/env python3
"""Measure folded audio updates on isolated dialogue, books and in-domain validation.

Usage: python scripts/validate_shared_speech.py --pool pool --acoustic sense_small \
    --speech readSpeech --data sourceDev --golden public_eval --base turnRouted/step_001400.pt \
    --router speechMode/step_000800.pt --shared sharedDepth/step_001000.pt
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from collections import defaultdict
import json

import numpy as np

from songyan_omni.unified_batches import read_record

from eval_upper_expert import restore, load_evaluation_trunk
from train_long_speech import heldout, load_detector
from validate_source_speech import conversation, readings, report
from validate_upper_expert import validate, show


def narration_blocks(root):
    # These independent articles have disjoint speakers and are never routed by label.
    by_voice = defaultdict(list)
    with (root / "dev.jsonl").open() as source:
        for row in map(json.loads, source):
            if row["group"].startswith("narrated_"):
                by_voice[row["lang"], row["voice"]].append(row)
    if not by_voice:
        raise ValueError("Expected the held-out narration split")
    for (lang, voice), rows in by_voice.items():
        block, length = [], 0
        for row in rows:
            wave = read_record(root, row)
            if block and length + 3200 + len(wave) > 32*16000:
                yield block, lang, voice, block[0][2]
                block, length = [], 0
            length += (3200 if block else 0) + len(wave)
            block.append((wave, row["text"], row["group"]))
        if block:
            yield block, lang, voice, block[0][2]


def narration(root):
    items = []
    pause = np.zeros(3200, dtype=np.float32)
    for block, lang, _, group in narration_blocks(root):
        parts = []
        for wave, text, kind in block:
            items.append((wave, text, lang, kind))
            if parts:
                parts.append(pause)
            parts.append(wave)
        if len(block) >= 2:
            items.append((np.concatenate(parts), " ".join(t for _, t, _ in block), lang, group+"_long"))
    return sorted(items, key=lambda r: len(r[0]))


def run(args):
    start = monotonic()
    draft, trunk = load_evaluation_trunk(args)
    router, experts = restore(args, draft)
    detector = load_detector(args.pool/"voice.pt")
    if args.narration:
        probes = narration(args.narration)
        stats = validate(draft, trunk, experts, router, detector, probes)
        print("Narration counts", {k:len(v) for k,v in stats.items()}, flush=True)
        show("narration", stats)
        if args.narration_only:
            draft.close()
            return
    cases = list(conversation(args.data, args.golden))
    cases.extend(readings(args.data))
    cases.sort(key=lambda pair: len(pair[0][0]))
    examples, people = zip(*cases)
    predictions = []
    scores = validate(draft, trunk, experts, router, detector, examples, predictions=predictions)
    report(str(args.shared or args.base), examples, people, predictions, scores)
    del examples, cases, people, predictions
    samples = heldout(args.speech, 2000, join_limit=32*16000)
    show("folded", validate(draft, trunk, experts, router, detector, samples))
    draft.close()
    print("Finished", round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "speech", "data", "golden", "base", "router", "shared", "mixed", "english"):
        parser.add_argument("--"+key, type=Path, required=key not in ("shared", "mixed", "english"))
    parser.add_argument("--narration", type=Path, help="Corpus with disjoint synthetic articles and voices")
    parser.add_argument("--narration-only", action="store_true")
    args = parser.parse_args()
    if args.narration_only and not args.narration:
        parser.error("Select a corpus with --narration")
    run(args)
