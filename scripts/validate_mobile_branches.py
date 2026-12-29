#!/usr/bin/env python3
"""Measure the actual mobile English switch and both quantized decoders without hints.

Usage: python scripts/validate_mobile_branches.py --native nativeEnglish --model styleRouteM \
    --expert englishMobile/english.syen --golden public_eval --baseline goldExtended
    Use --parliament DIR, --fleurs DIR, or --switch DIR --source DIR --paired FILE instead.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
from time import monotonic

import numpy as np

from eval_mobile_runtime import Session
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.golden import load_clips, score
from validate_fleurs import recordings, summarize
from validate_parliament_speech import examples, report
from validate_spontaneous_switches import dialogues, score as switch_score, compare


def recognize(args, cases, *, record_route=False):
    tls = threading.local()
    library = "libsongyan_mobile.dylib" if sys.platform == "darwin" else "libsongyan_mobile.so"
    sessions = []
    t0 = monotonic()

    def prepare():
        s = Session(args.native/library, args.model/"keyboard.sym", 1024)
        sessions.append(s)
        if getattr(args, "prior", None):
            s.attach_syllable_prior(args.prior)
        s.attach(args.model/"audio.syma")
        if args.expert:
            s.attach_english(args.expert)
        if getattr(args, "mandarin", None):
            s.attach_mandarin(args.mandarin)
            if getattr(args, "mandarin_gate", None):
                s.attach_mandarin_gate(args.mandarin_gate)
        if args.phrases:
            s.attach_phrase_index(args.phrases)
        tls.session = s

    def process(case):
        start = monotonic()
        text, stop, used = tls.session.transcribe_routed(case[0], limit=1024)
        if stop:
            raise RuntimeError("Truncated transcript")
        return text, used, monotonic()-start

    seen, routed = Counter(), Counter()
    predictions, times = [], []
    try:
        with ThreadPoolExecutor(args.workers, initializer=prepare) as pool:
            for case, (hyp, used, elapsed) in zip(cases, pool.map(process, cases), strict=True):
                seen[case[-1]] += 1
                if used:
                    routed[case[-1]] += 1
                predictions.append(hyp)
                times.append((used, elapsed, len(case[0])/16000.))
                if len(predictions) % 100 == 0:
                    print("Native progress", len(predictions), "of", len(cases), "routed", sum(routed.values()),
                          "seconds", round(monotonic()-t0, 1), flush=True)
    finally:
        for s in sessions:
            s.close()
    print("Native branches", len(cases), "routed", dict(routed), "counts", dict(seen), flush=True)
    for chosen in (False, True):
        selected = [r[1:] for r in times if r[0] == chosen]
        if selected:
            x, d = np.array(selected).sum(axis=0)
            print("Native time", "English" if chosen else "shared", "n", len(selected), "inference",
                  round(float(x), 2), "audio", round(float(d), 2), "RTF", round(float(x/d), 4), flush=True)
    if record_route:
        return predictions, [dict(english=bool(used)) for used, _, _ in times]
    return predictions


def run(args):
    if args.golden:
        clips = load_clips(args.golden)
        cases = [(c.load(), c.text, c.lang, c.split) for c in clips]
        start = monotonic()
        hyp, routing = recognize(args, cases, record_route=True)
        if args.out:
            from eval_ctc_refinement import write_predictions
            write_predictions(args.out, clips, hyp, routing, monotonic()-start)
        numbers = score(clips, hyp)
        print("Native Clean7", round(numbers["clean7_mer_pct"], 4),
              {k: round(v.get("mer_pct", v.get("nonempty")), 3) for k, v in numbers["splits"].items()}, flush=True)
        if args.baseline:
            with (args.baseline/"predictions.jsonl").open() as f:
                before = {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, f)}
            edits = Counter(c.split for c, answer in zip(clips, hyp, strict=True) if answer != before[c.split, c.uid])
            print("Native changes", dict(edits), flush=True)
    elif args.parliament:
        items = sorted(examples(args.parliament), key=lambda x: -len(x[0][0]))
        answers = recognize(args, [x[0] for x in items])
        rows = [dict(uid=uid, samples=len(w), count=len(tokenize_for_mer(t, lang="en")),
                     mer=100*compute_normalized_mer(t, guess, lang="en"))
                for ((w, t, _, _), uid), guess in zip(items, answers, strict=True)]
        report(rows, "mer")
        for name in ("vpExtended", "vpOfficial06", "vpOfficial17"):
            with (args.parliament/(name+".json")).open() as f:
                for a, b in zip(rows, json.load(f), strict=True):
                    if any(a[k] != b[k] for k in ("uid", "samples", "count")):
                        raise ValueError("Unmatched speech")
                    a[name] = a["mer"] - b["mer"]
            report(rows, name)
    elif args.switch:
        cases = dialogues(args.switch, args.source)
        counts = switch_score("mobile", cases, recognize(args, cases))
        compare("mobile", counts, np.load(args.paired))
    else:
        excluded = set(map(tuple, json.loads((args.fleurs/"excluded.json").read_text())))
        items = sorted(recordings(args.fleurs, excluded), key=lambda x: -len(x[0][0]))
        outputs = recognize(args, [x[0] for x in items])
        official = json.loads((args.fleurs/"reference06.json").read_text())
        records = []
        for ((w, ref, lang, subset), uid, filename), guess in zip(items, outputs, strict=True):
            rate = 100*compute_normalized_mer(ref, guess, lang=lang, yue_semantic_parity=False)
            base = official[subset+"/"+filename]
            if (uid, len(w)) != (base["uid"], base["samples"]):
                raise ValueError("Unmatched speech")
            records.append(dict(uid=uid, lang=lang, seconds=len(w)/16000, mer=rate, gap=rate-base["mer"]))
        for lang in ("cmn", "en"):
            for cut in (0, 15):
                group = [r for r in records if r["lang"] == lang and r["seconds"] >= cut]
                print("Native FLEURS", lang, cut, summarize(group, "mer"), "gap06", summarize(group, "gap"), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--expert", type=Path, help="Optional English model for otherwise shared speech")
    for flag in ("native", "model"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--phrases", type=Path)
    p.add_argument("--mandarin", type=Path)
    p.add_argument("--mandarin-gate", type=Path)
    p.add_argument("--prior", type=Path, help="Syllable lookahead paired with the keyboard")
    mode = p.add_mutually_exclusive_group(required=True)
    for flag in ("golden", "parliament", "switch", "fleurs"):
        mode.add_argument("--"+flag, type=Path)
    for flag in ("source", "paired", "baseline"):
        p.add_argument("--"+flag, type=Path)
    p.add_argument("--out", type=Path, help="Keep blind Golden hypotheses on the evaluation machine for paired diagnostics")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.switch and not (args.paired and args.source):
        p.error("Switch evaluation requires training partition and previous numeric scores")
    run(args)
