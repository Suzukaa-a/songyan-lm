#!/usr/bin/env python3
"""Compare beam search, pronunciation rescoring, and best obtainable beam error.

Usage: PYTHONPATH=src python scripts/eval_acoustic_search.py --model FILE --tokenizer FILE \
       --speech corpus_fixed --independent --lexicons . --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from time import monotonic

import torch

from songyan_omni.beam import CachedBeam
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips, score
from songyan_omni.mobile import MobileModel, speech_prompt
from songyan_omni.pronunciation import Pronunciation, rescore, score_transcripts
from songyan_omni.speech_decode import speech_limits
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.utterance import development_clips


def evaluate(opts):
    clips = (development_clips(opts.speech, independent=opts.independent) if opts.speech
             else load_clips(opts.golden, context=opts.context))
    weights = [0., .03, .08, .15, .25, .5] if opts.speech else [0., opts.weight]
    opts.out.mkdir(exist_ok=False, parents=True)
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    model = MobileModel.from_checkpoint(opts.model, tok).bfloat16().cuda().eval()
    mel = MelExtractor(torch.device("cuda"))
    phones = Pronunciation(tok, opts.lexicons)
    head = torch.tensor(phones.rows, device="cuda")
    engine = CachedBeam(model, opts.batch, opts.beam, max_prompt=1024 if opts.context else 8)
    start = monotonic()
    candidates = []
    with (opts.out/"beams.jsonl").open("w") as out, torch.inference_mode():
        for i in range(0, len(clips), opts.batch):
            items = clips[i:i+opts.batch]
            waves = [c.load() for c in items]
            prompts = [speech_prompt(tok, c.context) for c in items]
            memory, lengths, logits = model.from_audio(waves, mel, ctc_rows=head)
            groups = engine.search(prompts, memory, limits=speech_limits(waves))
            costs = score_transcripts(phones, logits, lengths, groups)
            for clip, group, cost in zip(items, groups, costs, strict=True):
                candidates.append((group, cost))
                data = dict(id=clip.uid, split=clip.split, beam=group, ctc=[x if math.isfinite(x) else None for x in cost])
                print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=out)
            if i % (10*opts.batch) == 0 or len(clips) == len(candidates):
                out.flush()
                print(len(candidates), "of", len(clips), "elapsed", round(monotonic()-start, 1))
    elapsed = monotonic()-start
    summary = {}
    for weight in [*weights, "oracle"]:
        if weight == "oracle":
            # Retrospective upper bound only. Reference text never enters decoding or rescoring.
            hypotheses = [min((s for s, _, _ in group),
                              key=lambda h: compute_normalized_mer(c.text, h, lang=c.lang, yue_semantic_parity=False)
                              if c.text else int(bool(h)))
                          for c, (group, _) in zip(clips, candidates, strict=True)]
        else:
            hypotheses = [rescore(group, cost, weight) for group, cost in candidates]
        results = score(clips, hypotheses)
        avg = (results["clean7_mer_pct"] if opts.golden else
               statistics.mean(r["mer_pct"] for r in results["splits"].values()))
        summary[str(weight)] = round(avg, 4)
        root = opts.out/str(weight)
        root.mkdir()
        results.update(beam=opts.beam, weight=weight, context=opts.context, guard=True,
                       seconds=elapsed, rtf=elapsed/sum(c.seconds for c in clips))
        (root/"metrics.json").write_text(json.dumps(results, indent=2))
        if weight != "oracle":
            with (root/"predictions.jsonl").open("w") as f:
                for c, hyp in zip(clips, hypotheses, strict=True):
                    print(json.dumps(dict(id=c.uid, split=c.split, hyp=hyp), ensure_ascii=False), file=f)
    print("MER", summary)
    (opts.out/"summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("model", "tokenizer", "lexicons", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--golden", type=Path)
    source.add_argument("--speech", type=Path)
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--weight", type=float)
    args = parser.parse_args()
    if args.golden and (args.weight is None or args.independent):
        parser.error("Select a weight on validation recordings before using the complete test set")
    if args.speech and args.context:
        parser.error("Speech validation has no hotword prompts")
    evaluate(args)
