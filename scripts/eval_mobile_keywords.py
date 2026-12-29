#!/usr/bin/env python3
"""Measure optional name biasing before and after an acoustic check on quantized output.

Usage: PYTHONPATH=src python scripts/eval_mobile_keywords.py --lib FILE --model DIR --pronunciations FILE \
  --input DIR --golden DIR --out DIR --lm-weight .1 --lm-bonus 8
"""
from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
import re
from time import monotonic

from eval_context_words import controls, summarize
from eval_ctc_refinement import write_predictions
from eval_mobile_runtime import Session, Pronunciations
from songyan_omni.golden import load_clips


def run(args):
    clips = load_clips(args.golden, context=True)
    with (args.input/"predictions.jsonl").open() as f:
        raw = {(r["split"], r["id"]):r["hyp"] for r in map(json.loads, f)}
    texts = [raw[c.split, c.uid] for c in clips]
    unrelated = controls(clips)
    results = {k:[] for k in ("hinted","unrelated","checked","checked_unrelated")}
    start, calls = monotonic(), 0
    with closing(Session(args.lib, args.model/"keyboard.sym", 1024)) as s, \
            closing(Pronunciations(args.lib, args.pronunciations)) as table:
        s.attach(args.model/"audio.syma")
        for clip, plain in zip(clips, texts, strict=True):
            has_audio = False
            for name, hints in (("hinted",clip.context), ("unrelated",unrelated.get(clip.uid,""))):
                terms = hints.split(", ") if hints else []
                proposal = table.apply(plain, terms)
                results[name].append(proposal)
                # Only a proposed Han correction can trigger acoustic verification.
                if proposal != plain and re.search(r"[\u3400-\u9fff]",hints):
                    if not has_audio:
                        s.prepare_audio(clip.load())
                        decoded, stop = s.transcribe_ranked(12, args.lm_weight, args.lm_bonus, max_gap=2.)
                        if stop or decoded.strip()!=plain:
                            raise ValueError(f"Raw path differs from the supplied baseline for {clip.uid}")
                        has_audio = True
                        calls += 1
                    proposal = table.apply(decoded, terms, session=s, penalty=args.penalty).strip()
                results["checked" if name=="hinted" else "checked_unrelated"].append(proposal)
            if has_audio:
                s.clear_audio()
                if calls%20==0:
                    print("Replayed",calls,"recordings",round(monotonic()-start,1),flush=True)
    elapsed = monotonic()-start
    for name, output in results.items():
        write_predictions(args.out/name, clips, output, [{}]*len(clips), elapsed)
    summarize(clips, texts, {"raw":texts, **results}, args.out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("lib","model","pronunciations","input","golden","out"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("lm-weight","lm-bonus"):
        p.add_argument("--"+key, type=float, required=True)
    p.add_argument("--penalty",type=float,default=3.)
    run(p.parse_args())
