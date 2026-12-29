#!/usr/bin/env python3
"""Compare the same unseen Mandarin utterance with keys, one typo, speech and noisy speech.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/eval_paired_input.py \
       --speech DIR --lexicons DIR --tokenizer FILE --model FILE --out DIR
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import re
import numpy as np
import torch

from prepare_unified_typing import corrupt
from songyan_omni.data_utils import tokenize_for_mer, _levenshtein
from songyan_omni.mobile import MobileModel, speech_prompt
from songyan_omni.pronunciation import Pronunciation, HAN
from songyan_omni.tokenizer import EOS_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import collate_text, keyboard_prompt, read_record


def noisy(wave, seed, db):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(wave), dtype=np.float32)
    color = np.convolve(white, np.array([1., .72, .5, .35, .24], np.float32), mode="same")
    scale = math.sqrt(float(wave @ wave) / float(color @ color)) * 10 ** (-db / 20)
    return wave + color * np.float32(scale)


def examples(root, phones, *, independent=False):
    tok = phones.tok
    alternatives = collections.defaultdict(list)
    for w, (sound, weight) in phones.lexicons["cmn"].word_syls.items():
        if len(w) == 1 and w in tok.unicode_char_to_id:
            alternatives[sound[0]].append((weight, tok.unicode_char_to_id[w]))
    by_syllable = {k: [tid for _, tid in sorted(v, reverse=True)] for k, v in alternatives.items()}
    selected = []
    excluded = collections.Counter()
    rng = random.Random(8162)
    manifest = "independent.jsonl" if independent else "val.jsonl"
    for line in (root / manifest).open():
        r = json.loads(line)
        if r["val_bucket"] not in {"cmn", "regional_cmn"}:
            continue
        text = r["text"]
        spans = list(HAN.finditer(text))
        plain = "".join(m.group() for m in spans)
        if re.search(r"[a-zA-Z0-9]", text) or not 3 <= len(plain) <= 42:
            excluded["mixed_or_length"] += 1
            continue
        sounds, positions = [], []
        for span in spans:
            sounds.extend(phones.syllabify(span.group(), "cmn"))
            positions.extend(range(span.start(), span.end()))
        if None in sounds:
            excluded["missing_pronunciation"] += 1
            continue
        keys = "".join(sounds)
        if not keys.isascii() or not keys.isalpha():
            excluded["non_keyboard_keys"] += 1
            continue
        ambiguous = []
        for j, (char, sound, raw) in enumerate(zip(plain, sounds, positions, strict=True)):
            if char not in tok.unicode_char_to_id:
                continue
            correct = tok.unicode_char_to_id[char]
            decoys = [t for t in by_syllable.get(sound, []) if t != correct][:7]
            if not decoys:
                continue
            answers = [correct, *decoys]
            rng.shuffle(answers)
            ambiguous.append(dict(key_index=len(tok.encode(plain[:j])),
                                  wave_index=len(tok.encode(text[:raw])), choices=answers,
                                  correct=correct, index=j))
        selected.append(dict(record=r, reference=plain, keys=keys, typo=corrupt(keys, rng),
                             probe=ambiguous, id=r["member"], seed=rng.randrange(2**31)))
    print("Paired", len(selected), "excluded", dict(excluded), flush=True)
    return sorted(selected, key=lambda x: x["record"]["duration"])


@torch.inference_mode()
def run_batch(model, mel, rows, mode, root):
    device = model.embed.weight.device
    tok = model.tok
    is_audio = mode in ("speech", "noisy")
    memory = None
    if is_audio:
        waves = [read_record(root, r["record"]) for r in rows]
        if mode == "noisy":
            waves = [noisy(w, r["seed"], 10.) for w, r in zip(waves, rows, strict=True)]
        memory, _, _ = model.from_audio(waves, mel)
        prefixes = [speech_prompt(tok, "") for _ in rows]
        references = [r["record"]["text"] for r in rows]
    else:
        prefixes = [keyboard_prompt(tok, "full_pinyin", r[mode]) for r in rows]
        references = [r["reference"] for r in rows]
    width = max(map(len, prefixes))
    ids = torch.tensor([[0] * (width-len(p)) + p for p in prefixes], device=device)
    free = model.generate(model.embed(ids), ids.ne(0), memory=memory, speech=is_audio, max_new=192)
    # Forced-prefix ranking isolates writing choices. It is reported separately from free decoding.
    samples = [(p + tok.encode(s) + [EOS_ID], len(p)) for p, s in zip(prefixes, references, strict=True)]
    ids, _, _ = collate_text(samples, device)
    hidden = model.net(ids, audio_memory=memory, return_logits=False)["hidden"]
    offsets, lattice = [], []
    for b, r in enumerate(rows):
        for item in r["probe"]:
            index = item["wave_index"] if is_audio else item["key_index"]
            offsets.append(b * ids.size(1) + len(prefixes[b]) - 1 + index)
            lattice.append(item["choices"] + [-1] * (8-len(item["choices"])))
    winners = []
    if offsets:
        h = hidden.flatten(0, 1)[torch.tensor(offsets, device=device)]
        candidates = torch.tensor(lattice, device=device)
        logits = (model.embed(candidates.clamp_min(0)).float() * h[:, None, :].float()).sum(-1)
        best = logits.masked_fill(candidates < 0, -torch.inf).argmax(-1)
        winners = candidates.gather(-1, best[:, None]).flatten().tolist()
    k = 0
    for r, prediction in zip(rows, free, strict=True):
        truth = tokenize_for_mer(r["reference"])
        hyp = tokenize_for_mer(prediction)
        n = len(r["probe"])
        r[mode + "_result"] = dict(hyp=prediction, edits=_levenshtein(truth, hyp), n=len(truth),
                                    picked=winners[k:k+n])
        k += n


@torch.inference_mode()
def run_ctc(model, acoustic, rows, mode, root):
    from eval_ctc_refinement import recognize

    waves = [read_record(root, r["record"]) for r in rows]
    if mode == "noisy":
        waves = [noisy(w, r["seed"], 10.) for w, r in zip(waves, rows, strict=True)]
    _, _, texts, probabilities, _ = recognize(*acoustic, model, waves)
    for r, text, confidence in zip(rows, texts, probabilities, strict=True):
        prediction = text if confidence >= .5 else ""
        truth = tokenize_for_mer(r["reference"])
        edits = _levenshtein(truth, tokenize_for_mer(prediction))
        r[mode + "_result"] = dict(hyp=prediction, edits=edits, n=len(truth))


def free_overlap(rows, first, second):
    from analyze_unified_csw import align

    n = a = b = both = same = 0
    for row in rows:
        truth = tokenize_for_mer(row["reference"])
        decisions = []
        for mode in (first, second):
            guess = tokenize_for_mer(row[mode + "_result"]["hyp"])
            positions, _, _ = align(truth, guess)
            decisions.append([guess[p] if p is not None else None for p in positions])
        for target, x, y in zip(truth, *decisions, strict=True):
            n += 1
            a += x != target
            b += y != target
            both += x != target and y != target
            same += x == y and x is not None and x != target
    return dict(units=n, first_errors=a, second_errors=b, both_wrong=both, same_substitution=same)


def report(rows, modes):
    result = dict(clips=len(rows))
    correct = {}
    for mode in modes:
        views = [r[mode + "_result"] for r in rows]
        result[mode] = dict(exact=sum(v["edits"] == 0 for v in views),
                            micro_mer_pct=100 * sum(v["edits"] for v in views) / sum(v["n"] for v in views))
        if "picked" in views[0]:
            hits = [pick == item["correct"] for r, v in zip(rows, views, strict=True)
                    for pick, item in zip(v["picked"], r["probe"], strict=True)]
            correct[mode] = hits
            result[mode].update(forced_correct=sum(hits), forced_total=len(hits))
    if "speech" in modes:
        for first, second in (("keys", "speech"), ("typo", "noisy")):
            result["free_" + first + "_vs_" + second] = free_overlap(rows, first, second)
    for first, second in (("keys", "typo"), ("speech", "noisy"), ("typo", "noisy")):
        if first in correct and second in correct:
            pairs = list(zip(correct[first], correct[second], strict=True))
            result[first + "_vs_" + second] = dict(both=sum(a and b for a, b in pairs),
                                                    lost=sum(a and not b for a, b in pairs),
                                                    gained=sum(b and not a for a, b in pairs))
    return result


def main():
    ap = argparse.ArgumentParser()
    for key in ("tokenizer", "speech", "model", "lexicons", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument("--batch", type=int, default=32)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--audio", type=Path)
    source.add_argument("--ctc", type=Path)
    ap.add_argument("--refiner", type=Path)
    ap.add_argument("--independent", action="store_true", help="Exclude phrase overlap with the parent training set")
    args = ap.parse_args()
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    rows = examples(args.speech, Pronunciation(tok, args.lexicons), independent=args.independent)
    model = MobileModel.from_checkpoint(args.model, tok, args.audio).eval().cuda()
    acoustic = None
    if args.ctc:
        from eval_ctc_refinement import open_speech
        acoustic = open_speech(args.ctc, args.refiner, model, tok)
    elif args.refiner:
        ap.error("--refiner requires --ctc")
    model.bfloat16()
    modes = ["keys", "typo"]
    if model.encoder is not None or acoustic:
        modes += ["speech", "noisy"]
    mel = MelExtractor(torch.device("cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            if acoustic and mode in ("speech", "noisy"):
                run_ctc(model, acoustic, batch, mode, args.speech)
            else:
                run_batch(model, mel, batch, mode, args.speech)
    metrics = report(rows, modes)
    print(json.dumps(metrics))
    (args.out / "paired_input_metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.out / "paired_input_predictions.json").write_text(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
