#!/usr/bin/env python3
"""Test one-pass speech routing and bypass on new sources, using training audio to fit the router.

Usage: python scripts/validate_conditional_speech.py --speech readSpeech --pool pool \
    --acoustic sense_small --base turnRouted/step_001400.pt --data sourceDev --golden public_eval \
    --narration spokenR4 --yue-dev heldYue --out early --updates wholeDepth/step_002500.pt
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import torch

from audit_language_retention import language_rows
from probe_acoustic_language import fit
from songyan_omni.acoustic_prompt import block
from songyan_omni.prompt_router import route_label
from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert
from songyan_omni.speech_curriculum import continuous_training
from songyan_omni.unified_batches import SpeechStream, read_record
from train_long_speech import load_detector
from train_speech_mode import load_trunk
from validate_shared_speech import narration
from validate_source_speech import conversation, readings, report
from validate_upper_expert import validate


def spoken_yue(root, batch):
    with (root/"language.jsonl").open() as f:
        rows = sorted(map(json.loads, f), key=lambda r: r["duration"])
    print("Language-only data", len(rows), "Cantonese recordings from", len({r["video"] for r in rows}),
          "videos", round(sum(r["duration"] for r in rows)/3600, 3), "hours", flush=True)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), batch):
            yield list(pool.map(lambda r: read_record(root, r), rows[start:start+batch]))


def route_for_conversation(text, lang, segments, *, regional=False):
    # The mixed expert also helps short monolingual turns in the same conversation.
    # Source labels are used only to supervise the probe on the training partition.
    if lang == "yue" or any(rec["source"].endswith((":yue", "cantonese-hk-8545:train")) for rec in segments):
        return 3
    if regional and any(r.get("is_regional") and r["lang"] == "cmn" for r in segments):
        return 0
    if any("yodas" in rec["source"].lower() for rec in segments):
        return 0
    return route_label(text, lang)


def dialogue_audio(root, batch):
    with (root/"train.jsonl").open() as f:
        rows = sorted(map(json.loads, f), key=lambda r: r["duration"])
    if any(r.get("is_synth") or r.get("val_bucket") or r["group"] not in ("en", "csw") for r in rows):
        raise ValueError("The conversation route only accepts recorded training turns")
    print("Recorded turns", len(rows), dict(Counter(r["group"] for r in rows)), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), batch):
            yield list(pool.map(lambda r: read_record(root, r), rows[start:start+batch]))


def read_aloud(root, batch):
    # Train and validation use different voices and articles.
    with (root/"train.jsonl").open() as f:
        rows = [row for row in map(json.loads, f) if row["group"].startswith("narrated_")]
    rows.sort(key=lambda r: r["duration"])
    with (root/"dev.jsonl").open() as f:
        held = {row["voice"] for row in map(json.loads, f) if row["group"].startswith("narrated_")}
    voices = {row["voice"] for row in rows}
    if voices & held or not voices:
        raise ValueError("Use the separate training voices for reading")
    print("Read aloud", len(rows), len(voices), dict(Counter(r["group"] for r in rows)), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), batch):
            group = rows[start:start+batch]
            yield (list(pool.map(lambda r: read_record(root, r), group)),
                   [2 if r["lang"] == "en" else 1 for r in group])


def long_recordings(roots, batch):
    # Whole recordings add the pauses and speech rate of real conversations.
    rows = sorted(continuous_training(roots), key=lambda item: item[1]["duration"])
    print("Route recordings", len(rows), dict(Counter(g for g, _ in rows)), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), batch):
            group = rows[start:start+batch]
            waves = list(pool.map(lambda item: read_record(roots[0], item[1]), group))
            yield waves, [2 if k == "en" else 0 for k, _ in group]


def fit_router(args, draft):
    # Fit a closed-form linear classifier only on clean training recordings.
    if args.router:
        saved = torch.load(args.router, weights_only=True, map_location="cpu")
        return EarlySpeechMode.restore(saved).cuda()
    features, labels = [], []
    def capture(_layer, _inputs, outputs):
        features.append(EarlySpeechMode.observe(*outputs[:2]))
    handle = block(draft.speech.encoder, args.depth).register_forward_hook(capture)
    stream = SpeechStream(args.speech, args.fit_batch, seed=73109, workers=4, silence=0., concat=.15,
                          hotwords=0., dense_csw=.4, long_form=.13, limit_seconds=32.,
                          speech_shares=dict(cmn=22., csw=31., en=23., regional_cmn=5., yue=19.))
    try:
        for i in range(1, args.batches+1):
            waves, texts, langs, _ = stream.batch()
            draft.speech.encode(waves)
            if args.route_dialogue:
                labels.extend(route_for_conversation(t, l, group, regional=args.route_regional)
                              for t, l, group in zip(texts, langs, stream.current_records, strict=True))
            else:
                labels.extend(route_label(t, l) for t, l in zip(texts, langs, strict=True))
            if i in (1, 40, args.batches) or not i%160:
                print("Train route", i, dict(stream.counts), "GiB",
                      round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        if args.preflight:
            return
        if args.route_continuous:
            for waves, classes in long_recordings(args.route_continuous, args.fit_batch):
                draft.speech.encode(waves)
                labels.extend(classes)
        if args.route_dialogue:
            for waves in dialogue_audio(args.route_dialogue, args.fit_batch):
                draft.speech.encode(waves)
                labels.extend([0] * len(waves))
        if args.route_reading:
            for waves, classes in read_aloud(args.route_reading, args.fit_batch):
                draft.speech.encode(waves)
                labels.extend(classes)
        if args.route_yue:
            for waves in spoken_yue(args.route_yue, args.fit_batch):
                draft.speech.encode(waves)
                labels.extend([3] * len(waves))
        if not all(stream.counts[k] for k in ("cmn", "csw", "en", "regional_cmn", "yue")):
            raise ValueError("An acoustic language is absent in the routing data")
    finally:
        stream.close()
        handle.remove()
    probe = fit(torch.cat(features), torch.tensor(labels, device="cuda"))
    state = dict(probe=probe.cpu(), depth=args.depth, batches=args.batches, batch=args.fit_batch, seed=73109)
    torch.save(state, args.out/"probe.pt")
    print("Saved route", (args.out/"probe.pt").stat().st_size, "labels", dict(Counter(labels)), flush=True)
    return EarlySpeechMode(probe, args.depth)


def source_cases(args):
    cases = list(conversation(args.data, args.golden))
    cases.extend(readings(args.data, limit=100))
    cases.extend((row, row[-1]) for row in narration(args.narration))
    if args.yue_dev:
        with (args.yue_dev/"dev.jsonl").open() as f:
            rows = list(map(json.loads, f))
        with ThreadPoolExecutor(5) as pool:
            for r, wave in zip(rows, pool.map(lambda row: read_record(args.yue_dev, row), rows), strict=True):
                cases.append(((wave, r["text"], "yue", "caption_yue"), r["video"]))
    cases.sort(key=lambda item: len(item[0][0]))
    return zip(*cases)


@torch.inference_mode()
def run(args):
    start = monotonic()
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    args.out.mkdir(exist_ok=True, parents=True)
    router = fit_router(args, draft)
    if args.preflight:
        draft.close()
        return
    detector = load_detector(args.pool/"voice.pt")
    examples, people = source_cases(args)
    tags, weight, bias = language_rows(draft.speech, args.acoustic)
    def check(name, experts, mode, *, baseline=None):
        responses, labels = [], []
        def read_query(x):
            labels.append(torch.nn.functional.linear(x, weight, bias).argmax(-1))
        result = validate(draft, trunk, experts, router, detector, examples, batch=args.batch,
                          predictions=responses, mode=mode, query_sink=read_query)
        if args.yue_dev:
            labels = torch.cat(labels).tolist()
            keep = [i for i, ex in enumerate(examples) if ex[-1] == "caption_yue"]
            print("Spoken Cantonese", name, len(keep), dict(Counter(tags[labels[i]] for i in keep)),
                  "expert", sum(responses[i][1] == 1 for i in keep), flush=True)
            # Caption boundaries don't consistently match the audio. Measure language only.
            del result["caption_yue"]
        report(name, examples, people, responses, result, baseline)
        return result, responses
    conversation = {}
    if args.conversation_base:
        fixed = torch.load(args.conversation_base, map_location="cpu", weights_only=True)
        router.sustained = True
        conversation[1] = UpperExpert.from_shared(draft.speech.encoder, router.depth, fixed).eval().cuda()
    baseline, outputs = check("conversation" if conversation else "bypass", conversation, "normal")
    for path in args.updates:
        data = torch.load(path, map_location="cpu", weights_only=True)
        expert = UpperExpert.from_shared(draft.speech.encoder, router.depth, data).eval().cuda()
        name = str(path)
        print("Active weights", name, sum(p.numel() for p in expert.parameters()), flush=True)
        target = 2 if conversation else 1
        for mode in ("normal", "always-english" if conversation else "always-mixed"):
            _, predictions = check(name+":"+mode, {**conversation, target: expert}, mode, baseline=baseline)
            if mode == "normal":
                if conversation:
                    print("Sustained route", dict(Counter(r[-1] for r, (_, choice) in
                          zip(examples, predictions, strict=True) if choice == target)), flush=True)
                changed = sum(t != u for (t, m), (u, _) in zip(predictions, outputs, strict=True) if m != target)
                if changed:
                    raise ValueError(f"Bypassed clips changed transcript: {changed}")
            print("Measured", name, mode, round(monotonic()-start, 1), flush=True)
    draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("speech", "pool", "acoustic", "base", "data", "golden", "narration", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--yue-dev", type=Path)
    p.add_argument("--router", type=Path)
    p.add_argument("--route-regional", action="store_true", help="Route recorded regional Mandarin to the conversation expert")
    p.add_argument("--route-continuous", type=Path, nargs="+", help="Complete, original training recordings")
    p.add_argument("--route-reading", type=Path, help="Examples of read speech from the training speakers")
    p.add_argument("--route-dialogue", type=Path, help="Include monolingual conversation on the mixed route")
    p.add_argument("--route-yue", type=Path, help="Unreserved speech segments with language labels only")
    p.add_argument("--conversation-base", type=Path, help="Retain the conversation branch while comparing long-form updates")
    p.add_argument("--updates", type=Path, nargs="+", required=True)
    p.add_argument("--depth", type=int, default=26)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--batches", type=int, default=480)
    p.add_argument("--fit-batch", type=int, default=22)
    p.add_argument("--preflight", action="store_true")
    run(p.parse_args())
