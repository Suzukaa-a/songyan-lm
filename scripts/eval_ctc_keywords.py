#!/usr/bin/env python3
"""Require acoustic support for a contextual correction at its proposed time interval.

Usage: PYTHONPATH=src python scripts/eval_ctc_keywords.py --golden DIR --acoustic DIR \
  --tokenizer FILE --lexicon FILE --cmudict FILE --out DIR
"""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import math
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from eval_context_words import controls, lexicon, summarize
from eval_ctc_refinement import write_predictions
from songyan_omni.context_words import Readings, apply
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.golden import load_clips
from songyan_omni.sound_ctc import dictionary
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def text_spans(path, pieces):
    chunks, intervals, at = [], [], 0
    for idx, frames in groupby(path):
        count = sum(1 for _ in frames)
        if idx:
            chunks.append(pieces[idx])
            intervals.extend([(at, at+count)]*len(pieces[idx]))
        at += count
    return "".join(chunks), intervals


def path_cost(logits, alternatives):
    # CTC sums all admissible alignments. Subtract the best unconstrained
    # frame scores, which are common across the paths for this span.
    classes = list(dict.fromkeys(alternatives))
    targets = torch.tensor([classes.index(t)+1 for t in alternatives], dtype=torch.long)
    lp = logits[:, [0, *classes]].float()
    lp = lp - logits.max(1, keepdim=True).values
    return F.ctc_loss(lp[:, None], targets, [len(lp)], [len(targets)], reduction="sum").item()


def penalty(speech, logits, m, times):
    first, last = times[m.first][0], times[m.end-1][1]
    a = max(0, first-2, times[m.first-1][1] if m.first else 0)
    b = min(len(logits), last+2, times[m.end][0] if m.end<len(times) else len(logits))
    if a>first or b<last:
        return math.inf
    costs = []
    for phrase in sorted(set([m.phrase, m.phrase.lower(), m.phrase.title()])):
        ids = speech.sp.encode(phrase, out_type=int)
        if any(i not in speech.labels for i in ids):
            continue
        target = [speech.labels[i] for i in ids]
        while target and not speech.pieces[target[0]].strip():
            target.pop(0)
        if target:
            costs.append(path_cost(logits[a:b], target)/len(target))
    return min(costs,default=math.inf)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    clips = [c for c in load_clips(args.golden, context=True) if c.context]
    unrelated = controls(clips)
    match = Readings(lexicon(args.lexicon), dictionary(args.cmudict))
    results, stats = defaultdict(list), Counter()
    start = monotonic()
    for i in range(0,len(clips),args.batch):
        batch = clips[i:i+args.batch]
        hidden, _, sizes, _ = speech.encode([c.load() for c in batch])
        values = speech.logits(hidden)
        paths = values.argmax(-1).tolist()
        for c, path, n, scores in zip(batch, paths, sizes, values, strict=True):
            text, times = text_spans(path[:n], speech.pieces)
            results["raw"].append(text.strip())
            logits = scores[:n].float().cpu()
            for k, hints in (("hinted",c.context), ("unrelated",unrelated[c.uid])):
                spans = [m for m in match.matches(text, hints.split(", ")) if m.error<=.24]
                accepted = []
                for m in spans:
                    cost = penalty(speech, logits, m, times)
                    stats[k,"proposed"] += 1
                    stats[k,"unsupported"] += int(not math.isfinite(cost))
                    if cost <= args.margin:
                        accepted.append(m)
                results[k].append(apply(text, spans, .24).strip())
                results["verified_"+k].append(apply(text, accepted, .24).strip())
        if not i % (6*args.batch):
            print(i,round(monotonic()-start,2))
    print(stats)
    elapsed = monotonic()-start
    for name, texts in results.items():
        write_predictions(args.out/name, clips, texts, [{}]*len(clips), elapsed)
    summarize(clips, results["raw"], results, args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("golden", "acoustic", "tokenizer", "lexicon", "cmudict", "out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--margin",type=float,default=3.)
    run(p.parse_args())
