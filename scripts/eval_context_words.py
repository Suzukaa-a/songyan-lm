#!/usr/bin/env python3
"""Measure caller-supplied phrase recognition using mixed and unrelated lists.

Usage: PYTHONPATH=src python scripts/eval_context_words.py --input DIR --golden DIR --lexicon FILE \
  --cmudict FILE --out DIR
"""
import argparse
from collections import defaultdict
from contextlib import closing, nullcontext
import json
from pathlib import Path
from time import monotonic

from songyan_omni.context_words import Readings, apply, lexicon
from songyan_omni.golden import load_clips, score
from songyan_omni.sound_ctc import dictionary
from eval_ctc_refinement import write_predictions
from eval_mobile_runtime import Pronunciations


def controls(clips):
    groups = defaultdict(list)
    for c in clips:
        if c.context:
            groups[c.split].append(c)
    return {c.uid: rows[(i+len(rows)//2)%len(rows)].context for rows in groups.values() for i,c in enumerate(rows)}


def summarize(clips, before, results, out):
    unrelated = controls(clips)
    with (out/"bias.json").open("w") as dest:
        summary = {}
        for name, output in results.items():
            report = score(clips, output)
            segments = {}
            for sp, stats in report["splits"].items():
                if not sp.startswith("contextasr"):
                    continue
                negatives = inserted = changed = 0
                for c, original, text in zip(clips, before, output, strict=True):
                    if c.split != sp:
                        continue
                    changed += original != text
                    hints = unrelated[c.uid] if name.endswith("unrelated") else c.context
                    negatives_list = set(hints.split(", ")) - set(c.entities)
                    for word in negatives_list:
                        if name.endswith("unrelated") and word.casefold() in c.text.casefold():
                            continue
                        term = word.casefold()
                        negatives += 1
                        inserted += term not in original.casefold() and term in text.casefold()
                segments[sp] = dict(mer=round(stats["mer_pct"],3), recall=round(stats["entity_recall_pct"],2),
                                    changed=changed, inserted=inserted, negatives=negatives)
            summary[name] = segments
            print(name, segments, flush=True)
        json.dump(summary,dest,indent=2)


def run(args):
    clips = load_clips(args.golden, context=True)
    table = {}
    with (args.input/"predictions.jsonl").open() as f:
        for row in map(json.loads, f):
            table[row["split"], row["id"]] = row["hyp"]
    raw = [table[c.split, c.uid] for c in clips]
    unrelated = controls(clips)
    if args.lib:
        manager = closing(Pronunciations(args.lib, args.pronunciations))
    else:
        manager = nullcontext(Readings(lexicon(args.lexicon), dictionary(args.cmudict)))
    results = {"raw":raw, "hinted":[], "unrelated":[]}
    start = monotonic()
    with manager as match:
        for c, text in zip(clips, raw, strict=True):
            # Candidate order and membership are independent of the transcript being scored.
            for k, context in (("hinted",c.context), ("unrelated",unrelated.get(c.uid, ""))):
                terms = context.split(", ") if context else []
                if args.lib:
                    result = match.apply(text, terms, args.threshold)
                else:
                    result = apply(text, match.matches(text, terms), args.threshold) if terms else text
                results[k].append(result)
    elapsed = monotonic()-start
    for name, texts in results.items():
        write_predictions(args.out/name, clips, texts, [{}]*len(clips), elapsed if name != "raw" else 0.)
    summarize(clips, raw, results, args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input","golden","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--threshold",type=float,default=.24)
    for name in ("lib","pronunciations","lexicon","cmudict"):
        p.add_argument("--"+name,type=Path)
    args = p.parse_args()
    if not ((args.lib and args.pronunciations) or (not args.lib and args.lexicon and args.cmudict)):
        p.error("Supply --lib and --pronunciations for native scoring or --lexicon and --cmudict for Python")
    run(args)
