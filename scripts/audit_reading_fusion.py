#!/usr/bin/env python3
"""Compare constrained homophone decisions on a frozen ASR run.

Usage: python scripts/audit_reading_fusion.py --cache peaks.jsonl --pool pool --build \
    --acoustic sense_small --base turnRouted/step_001400.pt --router temporalRoute/step_002000.pt \
    --expert phraseDepth/step_007500.pt --speech readSpeech --data sourceDev \
    --golden public_eval --narration spokenR4 --meeting DIR
Then supply --pool pool --cache peaks.jsonl --lexicon FILE --updates CKPT [CKPT...].
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import groupby, product
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from audit_local_route import load_detector, load_trunk, prepared, acoustic_forward, detect
from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert, varying_expert
from train_reading_choice import (Alphabet, ReadingChoice, compute_normalized_mer,
                                  read_keyboard, to_simplified, windows)


def spellings(pieces, top, cost):
    """Retain the strongest frame for each non-blank run, before any text changes."""
    string = []
    options = []
    for idx, group in groupby(range(len(top)), lambda i: top[i][0]):
        if idx == 0:
            continue
        best = max(group, key=lambda i: cost[i][0])
        word = pieces[idx]
        string.append(word)
        # Store the alternatives for one Han character, with no reference lookup.
        if len(word) == 1 and "\u4e00" <= word <= "\u9fff":
            alt = {}
            for j, val in zip(top[best][1:], cost[best][1:], strict=True):
                if not j:
                    continue
                c = pieces[j]
                if len(c) == 1 and "\u4e00" <= c <= "\u9fff":
                    alt.setdefault(c, round(cost[best][0]-val, 3))
            options.append(alt)
        else:
            options.extend([{}]*len(word))
    text = "".join(string)
    start = len(text)-len(text.lstrip())
    norm = to_simplified(text.strip())
    if len(norm) != len(text.strip()):
        return norm, [{} for _ in norm]
    return norm, options[start:start+len(norm)]


def training_recordings(root, limit):
    """Use the prepared training split only. Ignore evaluation and cropped offsets."""
    import random
    from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript

    sources = defaultdict(list)
    with (root/"train.jsonl").open() as source:
        for row in map(json.loads, source):
            if (row["lang"] != "cmn" or row["is_csw"] or row.get("val_bucket")
                    or row.get("is_regional") or "turn" in row or "span" in row
                    or not 5 <= row["duration"] <= 35 or is_blacklisted_source(row["source"])
                    or uses_qwen_asr_transcript(row)):
                continue
            if row["group"] == "narrated_cmn" and row["source"] == "wikimedia/wikipedia:zh:kokoro":
                group = "read"
            elif row["group"] == "cmn" and not row.get("is_synth"):
                if "common_voice" in row["source"]:
                    group = "volunteers"
                elif "yodas" in row["source"] and row["duration"] >= 12:
                    group = "natural"
                else:
                    continue
            else:
                continue
            sources[group].append(row)
    rng = random.Random(532817)
    examples = []
    for group, n in (("read", limit), ("volunteers", limit//2), ("natural", limit)):
        rows = sources[group]
        rng.shuffle(rows)
        print("Fusion training", group, min(n, len(rows)), "of", len(rows), flush=True)
        examples.extend((row, group) for row in rows[:n])
    if not examples:
        raise ValueError("No suitable Mandarin training utterances")
    return sorted(examples, key=lambda item: item[0]["duration"])


def wave_batches(samples, training, size=22):
    if not training:
        for i in range(0, len(samples), size):
            yield i, samples[i:i+size]
        return
    from concurrent.futures import ThreadPoolExecutor
    from songyan_omni.unified_batches import read_record

    def read(item):
        row, group = item
        return read_record(training, row), row["text"], "cmn", "train_"+group

    with ThreadPoolExecutor(4) as workers:
        for i in range(0, len(samples), size):
            yield i, list(workers.map(read, samples[i:i+size]))


@torch.inference_mode()
def build(args):
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    detector = load_detector(args.pool/"voice.pt")
    router = EarlySpeechMode.restore(torch.load(args.router, map_location="cpu", weights_only=True)).cuda().eval()
    state = torch.load(args.expert, map_location="cpu", weights_only=True)
    encoder = draft.speech.encoder
    expert = UpperExpert.from_shared(encoder, router.depth, state).cuda().eval()
    if args.training:
        rows = training_recordings(args.training, args.training_limit)
    elif args.fleurs:
        from validate_fleurs import recordings
        excluded = set(map(tuple, json.loads((args.fleurs/"excluded.json").read_text())))
        rows = [(w, t, lang, "fleurs_zh") for (w, t, lang, _), _, _ in recordings(args.fleurs, excluded)
                if lang == "cmn"]
    elif args.test:
        from songyan_omni.golden import load_clips
        rows = [(x.load(), x.text, x.lang, x.split) for x in load_clips(args.golden, context=False)]
    else:
        args.include_speech = True
        rows = prepared(args)
    samples = rows if args.training else sorted(
        (x for x in rows if args.test or (x[2] != "en" and x[-1] != "asc_en")), key=lambda r: len(r[0]))
    tmp = args.cache.with_suffix(".partial")
    with tmp.open("w") as out, trunk.attach(encoder) as routes, varying_expert(encoder, expert, router) as route:
        for i, part in wave_batches(samples, args.training):
            routes.clear()
            z, sizes, h, q = acoustic_forward(draft, [x[0] for x in part])
            keep = (detect(detector, h, q, sizes) >= math.log(.0001/.9999)).tolist()
            values, ids = z.float().log_softmax(-1).topk(13, dim=-1)
            base = draft.speech.decode(z, sizes)
            # Preserve the same tie-break as greedy decoding.
            ids[..., 0] = z.argmax(-1)
            length = torch.as_tensor(sizes, device=z.device)
            valid = torch.arange(z.shape[1], device=z.device)[None] < length[:, None]
            probs = (route["scores"].softmax(-1)*valid[..., None]).sum(1)/length[:, None]
            batch = zip(part, sizes, base, keep, ids.tolist(), values.tolist(), probs.tolist(), strict=True)
            for (wave, ref, lang, group), n, hyp, use, paths, costs, gain in batch:
                text, alts = spellings(draft.speech.pieces, paths[:n], costs[:n]) if use else ("", [])
                if use and text != to_simplified(hyp):
                    raise ValueError("Frame and text offsets disagree")
                print(json.dumps([group, lang, text, ref, len(wave)/16000, {"mandarin": gain[1], "cantonese": gain[3]}, alts], ensure_ascii=False), file=out)
            del z, values, ids
            if i % 440 == 0:
                print("Fusion audio", i+len(part), len(samples), flush=True)
    draft.close()
    tmp.replace(args.cache)
    print("Fusion inventory", len(samples), args.cache.stat().st_size, flush=True)


@torch.inference_mode()
def propose(rows, model, alphabet, length):
    parts = sorted(windows([x[2] for x in rows], alphabet, length), key=lambda x: len(x[2]))
    changes = [[] for _ in rows]
    for i in range(0, len(parts), 128):
        chunk = parts[i:i+128]
        data = torch.nn.utils.rnn.pad_sequence([torch.tensor(x[2]) for x in chunk], batch_first=True)
        codes = data.cuda()
        score = model(codes, codes)
        diff = score - score.gather(-1, model.index[codes].unsqueeze(-1))
        values = diff.cpu().numpy()
        phones = alphabet.phone_ids.tolist()
        idx = alphabet.index.tolist()
        for (n, start, run), gains in zip(chunk, values, strict=True):
            for j, observed in enumerate(run):
                slot = start+j
                choices = []
                for c, cost in rows[n][-1][slot].items():
                    other = alphabet.codes.get(c)
                    if other and other != observed and phones[observed] == phones[other]:
                        gain = float(gains[j, idx[other]])
                        if gain > 0:
                            choices.append((c, cost, gain))
                if choices:
                    changes[n].append((slot, choices))
    return changes


def choose(original, proposed, scale, margin):
    if not scale:
        return original
    out = list(original)
    for pos, choices in proposed:
        gain, char = max((a*scale-cost, c) for c, cost, a in choices)
        if gain > margin:
            out[pos] = char
    return "".join(out)


def long_chinese(text, duration, language):
    # The positive speech route groups real conversation with regional Mandarin.
    # Only the separate Cantonese decision is useful here. Preserve English spans.
    return (duration >= 15. and language["cantonese"] < .2
            and not re.search("[A-Za-z]", text) and len(re.findall("[一-鿿]", text)) >= 24)


def evaluate(args):
    with args.cache.open() as source:
        rows = list(map(json.loads, source))
    alphabet = Alphabet.load(args.pool/"tokenizer.json", args.lexicon)
    embedding, _, _ = read_keyboard(args.pool/"keyboard.pt")
    policies = [tuple(args.fixed)] if args.fixed else list(product((.25, .5, 1., 2.), (0., 1., 2., 4.)))
    trials = [(0., 0.), *policies]
    print("Fusion policies", trials, flush=True)
    for path in args.updates:
        state = torch.load(path, weights_only=True, map_location="cpu")
        model = ReadingChoice(embedding, alphabet, **state["spec"]).cuda().eval()
        model.load_state_dict(state["model"])
        length = json.loads((path.parent/"config.json").read_text())["length"]
        selection = propose(rows, model, alphabet, length)
        stats = defaultdict(list)
        for (group, lang, text, ref, duration, gain, _), choices in zip(rows, selection, strict=True):
            cache = {}
            values = []
            routed = isinstance(gain, dict) and gain["mandarin"] >= .8 and duration >= 15.
            if args.mandarin_only:
                routed = long_chinese(text, duration, gain)
            for scale, margin in trials:
                hyp = choose(text, choices, scale, margin) if routed or not (args.guarded or args.mandarin_only) else text
                if hyp not in cache:
                    cache[hyp] = 100*compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False)
                values.append(cache[hyp])
            stats[group].append(values)
            if duration >= 15:
                if isinstance(gain, dict):
                    stats["long_mandarin" if routed else "long_other"].append(values)
                else:
                    stats["long_and_speech" if gain > .5 else "long_and_read"].append(values)
                stats["long"].append(values)
        for group, values in stats.items():
            scores = np.array(values)
            print("Fusion scores", state["step"], group, len(values), scores.mean(0).round(3).tolist(), flush=True)
            if args.fixed:
                diff = scores[:, 1]-scores[:, 0]
                print("Fusion paired", group, int((diff<0).sum()), int((diff>0).sum()), flush=True)
        del model


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--build", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--fleurs", type=Path)
    mode.add_argument("--training", type=Path, help="Training recordings for learning speech and text score calibration")
    p.add_argument("--training-limit", type=int, default=4800)
    guards = p.add_mutually_exclusive_group()
    guards.add_argument("--guarded", action="store_true")
    guards.add_argument("--mandarin-only", action="store_true")
    for field in ("acoustic", "base", "router", "expert", "speech", "data", "golden", "narration", "meeting", "lexicon"):
        p.add_argument("--"+field, type=Path)
    p.add_argument("--updates", type=Path, nargs="+")
    p.add_argument("--fixed", type=float, nargs=2, metavar=("SCALE", "MARGIN"))
    args = p.parse_args()
    if (args.test or args.fleurs) and not args.fixed:
        p.error("Choose a fixed policy before test inference")
    if not args.build and not args.updates:
        p.error("Supply --updates for fusion analysis, or --build to cache the speech outputs")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12)
    if args.build:
        build(args)
    if args.updates:
        evaluate(args)
