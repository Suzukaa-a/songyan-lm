#!/usr/bin/env python3
"""Check complete Singapore conversations from the official ASR-PART4 test split.

Usage: python scripts/validate_spontaneous_switches.py --test holdoutSG --source speechSG \
    --native nativeResearch --exports foldedM2500 --control experts/reference06 --official

Use the release pinned by fetch_conversation_training. Never put test shards in
the training directory. Only the audio is passed to a recognizer. All models hear
the same conversations, including pauses, disfluencies and overlapping speech.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

from analyze_unified_csw import errors
from fetch_conversation_training import CREDIT
from mine_dialogue_turns import decode, parse_dialogue
from songyan_omni.data_utils import tokenize_for_mer


def exposure_groups(text, tokens, turns, known, normalized):
    # A bilingual recording does not necessarily include a bilingual speaker turn.
    # Check this separately so a language change between speakers cannot explain the result.
    from songyan_omni.eval_isolator import normalize_for_isolation

    inline = substantial = False
    for a, b in turns:
        en = sum(w.isascii() and w.isalpha() for w in tokens[a:b])
        zh = sum(any("一" <= c <= "鿿" for c in w) for w in tokens[a:b])
        inline |= min(en, zh) > 0
        substantial |= min(en, zh) >= 3
    record = normalize_for_isolation(text)
    contains = any(t in record for t in normalized)
    shared = known.is_leaked(text)[0]
    return (inline, substantial, not contains, not contains and not shared)


def speech_exposure(directory):
    from songyan_omni.eval_isolator import EvalIsolator, normalize_for_isolation
    known = EvalIsolator()
    normalized = []
    with (directory/"train.jsonl").open() as source:
        for row in map(json.loads, source):
            text = row["text"]
            known.add_sample(text)
            normalized.append(normalize_for_isolation(text))
    return known, normalized


def dialogues(test, source, *, exposure=None, subsets=None):
    import pyarrow.parquet as pq

    if json.loads((source/"source.json").read_text()) != CREDIT:
        raise ValueError("Use the same release as the training conversation source")
    files = sorted(test.glob("test-*.parquet"))
    if files != [test/f"test-{i:05d}-of-00017.parquet" for i in range(17)]:
        raise ValueError("Incomplete official conversation test partition")
    originals = sorted(source.glob("train-*.parquet"))
    if len(originals) != 162:
        raise ValueError("The original training audio is needed to check partition overlap")
    audit = Counter()
    seen = set()
    cases = []
    info = []
    for path in files:
        for row in pq.read_table(path, columns=["context", "answer"]).to_pylist():
            audit["all"] += 1
            signature = sha256(row["context"]["bytes"]).digest()
            if signature in seen:
                audit["duplicate"] += 1
                continue
            seen.add(signature)
            tokens, turns, _ = parse_dialogue(row["answer"])
            if not tokens:
                audit["unsupported"] += 1
                continue
            latin = sum(w.isascii() and w.isalpha() for w in tokens)
            han = sum(any("一" <= c <= "鿿" for c in w) for w in tokens)
            if not latin or not han:
                audit["single_language"] += 1
                continue
            audio = decode(row)
            audit["multi_turn"] += len(turns) >= 2
            group = "substantial" if min(han, latin) >= 3 else "brief"
            audit[group] += 1
            cases.append((audio, " ".join(tokens), "cmn", group))
            if exposure is not None:
                info.append(exposure_groups(" ".join(tokens), tokens, turns, *exposure))
    # Compare source audio before any turn extraction. Several derived training
    # clips may come from a single raw recording.
    for path in originals:
        for batch in pq.ParquetFile(path).iter_batches(columns=["context"], batch_size=32):
            for row in batch.to_pylist():
                if sha256(row["context"]["bytes"]).digest() in seen:
                    raise ValueError("A conversation occurs in both source partitions")
    if audit["all"] != 1000 or not cases:
        raise ValueError("Unexpected number of test examples")
    print("Matched", dict(audit), len(cases), "hours", round(sum(len(r[0]) for r in cases)/57600000, 3),
          "max_s", round(max(len(r[0]) for r in cases)/16000, 3), "source overlap", 0, flush=True)
    order = sorted(range(len(cases)), key=lambda i: -len(cases[i][0]))
    if exposure is not None:
        subsets.extend(info[i] for i in order)
    return [cases[i] for i in order]


def reference(checkpoint, cases, batch, *, official=False):
    import torch

    if official:
        from importlib.metadata import version
        from eval_unified_asr import official_reference
        print("Official", version("qwen-asr"), version("transformers"), "batch", batch, flush=True)
        transcribe = official_reference(str(checkpoint), batch)
    else:
        from songyan_omni.aligned import AlignedModel, NativeTranscriptControl
        from songyan_omni.train_utils import MelExtractor

        model = AlignedModel.from_source(checkpoint, NativeTranscriptControl(checkpoint))
        model = model.to(device="cuda", dtype=torch.bfloat16).eval()
        mel = MelExtractor(torch.device("cuda"))

        def transcribe(waves, prompts):
            return model.transcribe(waves, prompts, mel, max_new=512)
    outputs = []
    with torch.inference_mode():
        for i in range(0, len(cases), batch):
            waves = [x[0] for x in cases[i:i+batch]]
            outputs.extend(transcribe(waves, [""]*len(waves)))
            if i % (8*batch) == 0:
                print("Reference", len(outputs), "of", len(cases), flush=True)
    print("Reference peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    return outputs


def score(name, cases, predictions):
    rows = []
    for (_, text, _, group), out in zip(cases, predictions, strict=True):
        e = errors(tokenize_for_mer(text), tokenize_for_mer(out))
        rows.append((group, e))
    for key in ("all", "substantial", "brief"):
        selected = [r for k, r in rows if key == "all" or key == k]
        if not selected:
            continue
        total = Counter()
        for r in selected:
            total.update(r)
        def pct(x, y):
            return round(100*total[x]/max(1, total[y]), 3)
        print("Spontaneous", name, key, len(selected), "macro",
              round(100*np.mean([r["edits"]/r["units"] for r in selected]), 3),
              "micro", pct("edits", "units"), "en_miss", pct("en_miss", "en"),
              "zh_miss", pct("zh_miss", "zh"), "switch", pct("joined_correct", "transitions"),
              "deletions", pct("zh_deleted", "units")+pct("en_deleted", "units"),
              "runaways", total["runaway"], flush=True)
    return np.array([[r["units"], r["edits"], r["runaway"], r["transitions"], r["joined_correct"]]
                     for _, r in rows], dtype=np.int32)


def paired_metrics(test, baseline):
    if test.shape != baseline.shape or not np.array_equal(test[:, (0, 3)], baseline[:, (0, 3)]):
        raise ValueError("The two recognizers must hear the same clips in the same order")
    for label, keep in (("all", np.ones(len(test), dtype=bool)),
                        ("no_runaways", (test[:, 2] + baseline[:, 2]) == 0)):
        if not keep.any():
            continue
        x, y = test[keep], baseline[keep]
        scores = 100*np.column_stack([x[:, 1], y[:, 1]])/x[:, :1]
        diff = scores[:, 0] - scores[:, 1]
        rng = np.random.default_rng(1981)
        # Clip-level uncertainty is descriptive. Turns may have recurring speakers.
        sample = rng.choice(diff, (5000, len(diff))).mean(axis=1)
        yield label, dict(n=len(diff), model_ref=scores.mean(0).round(3).tolist(),
                          mean_pp=round(float(diff.mean()), 3),
                          clip_interval=np.percentile(sample, [2.5, 97.5]).round(3).tolist(),
                          better=int((diff < 0).sum()), worse=int((diff > 0).sum()),
                          joint_correct=[int(x[:, 4].sum()), int(y[:, 4].sum())],
                          transitions=int(x[:, 3].sum()))


def compare(name, test, baseline):
    for label, values in paired_metrics(test, baseline):
        print("Paired", name, label, json.dumps(values), flush=True)


def conditions(groups):
    inline, substantial, no_copy, no_overlap = np.array(groups, dtype=bool).T
    return {"same_turn": inline, "three_each_turn": substantial, "no_full_phrase": no_copy,
            "no_shared_12": no_overlap, "strict_same_turn": inline & no_overlap}


def compare_saved(args, cases, groups):
    from analyze_unified_csw import profile

    descriptions = []
    for _, text, _, _ in cases:
        ref = tokenize_for_mer(text)
        descriptions.append((len(ref), len(profile(ref)[1])))
    masks = conditions(groups)
    print("Subsets", {k:int(v.sum()) for k, v in masks.items()}, flush=True)
    if not args.paired_counts:
        return
    counts = np.load(args.compare)
    if not np.array_equal(counts[:, (0, 3)], descriptions):
        raise ValueError("Reference counts are in a different clip order")
    for path in args.paired_counts:
        data = np.load(path)
        compare(path.stem, data, counts)
        for name, keep in masks.items():
            if keep.any():
                compare(path.stem+"."+name, data[keep], counts[keep])


def run(args):
    t = monotonic()
    if args.exposure:
        groups = []
        cases = dialogues(args.test, args.source, exposure=speech_exposure(args.exposure), subsets=groups)
        compare_saved(args, cases, groups)
        return
    cases = dialogues(args.test, args.source)
    baseline = np.load(args.compare) if args.compare else None
    if args.control:
        name = "official06" if args.official else "aligned06"
        outputs = reference(args.control, cases, args.batch, official=args.official)
        baseline = score(name, cases, outputs)
        if args.save_counts:
            np.save(args.save_counts, baseline)
    if args.exports:
        from compare_acoustic_paths import native_texts
    for folder in args.exports:
        _, out = native_texts(args, folder.resolve(), cases, review=args.review)
        rates = score(folder.name, cases, out)
        if args.save_counts and not args.control:
            np.save(args.save_counts, rates)
        if baseline is not None:
            compare(folder.name, rates, baseline)
    print("Elapsed", round(monotonic()-t, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--native", type=Path)
    p.add_argument("--review", choices=("adaptive", "extended"), default="adaptive")
    p.add_argument("--exports", nargs="+", type=Path, default=[])
    source = p.add_mutually_exclusive_group()
    source.add_argument("--control", type=Path)
    source.add_argument("--compare", type=Path, help="Numeric counts from the same test recordings")
    p.add_argument("--save-counts", type=Path)
    p.add_argument("--official", action="store_true")
    p.add_argument("--exposure", type=Path, help="Check the Singapore training turns for text overlap")
    p.add_argument("--paired-counts", nargs="+", type=Path, help="Compare mobile counts to the same official baseline")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=4)
    p.set_defaults(ctc_width=12, lm_weight=.1, lm_bonus=8., ctc_gap=2., speech_lm=False)
    args = p.parse_args()
    if args.exposure and (args.exports or args.control or args.save_counts):
        p.error("Check exposure separately from transcription")
    if args.paired_counts and not (args.exposure and args.compare):
        p.error("Provide --exposure and reference --compare counts for paired scores")
    if args.official and not args.control:
        p.error("Pass --control with the official local weights")
    if args.save_counts and not args.control and len(args.exports) != 1:
        p.error("Save counts for one model per file")
    if args.exports and not args.native:
        p.error("Use --native to score mobile exports")
    run(args)
