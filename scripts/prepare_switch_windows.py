#!/usr/bin/env python3
"""Locate short bilingual passages in training recordings using reference-constrained alignment.

Usage: PYTHONPATH=src python scripts/prepare_switch_windows.py --speech DIR --teacher DIR --tokenizer FILE \
    --golden DIR --ime DIR --panel DIR --out windows.jsonl
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
from time import monotonic

import numpy as np
import torch

from audit_speech_pairs import reference, hypothesis_scores
from clean_and_distill_phase1 import assert_allowed_teacher_model
from prepare_switch_phrases import pause
from prepare_unified_speech import isolate
from songyan_omni.acoustic_alignment import align_frames
from songyan_omni.cross_tokenizer import canonical, FireRedTeacher
from songyan_omni.data_utils import to_simplified
from songyan_omni.eval_isolator import uses_qwen_asr_transcript
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import read_record, csw_profile

UNITS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[0-9]+|[\u3400-\u9fff]")


def boundaries(text, pieces):
    """Map complete written words to CTC positions. A word can use multiple subwords."""
    units = list(UNITS.finditer(text))
    chars = [canonical(w.group()) for w in units]
    if "".join(chars) != "".join(pieces):
        return [], []
    starts, offset = {}, 0
    for i, piece in enumerate(pieces):
        if piece:
            starts[offset] = i
        offset += len(piece)
    starts[offset] = len(pieces)
    cuts = [starts.get(0)]
    offset = 0
    for word in chars:
        offset += len(word)
        cuts.append(starts.get(offset))
    return units, cuts


def window(wave, text, pieces, centers):
    """Choose one passage bounded by the file edges or two low-energy word gaps."""
    units, positions = boundaries(text, pieces)
    if len(units) < 5:
        return None
    english = [bool(re.match("[A-Za-z]", u.group())) for u in units]
    chinese = ["\u3400" <= u.group()[0] <= "\u9fff" for u in units]
    threshold = .035 * float(wave.var())
    cuts = {0: 0, len(units): len(wave)}
    for i in range(1, len(units)):
        t = positions[i]
        if t is None or t == 0 or t >= len(centers) or (english[i-1] and english[i]):
            continue
        # Reserve 40 ms next to either emission. This also rejects ambiguous repeated labels.
        low = max(0, round(centers[t-1])+640)
        high = min(len(wave), round(centers[t])-640)
        sample = pause(wave, low, high, threshold)
        if sample is not None:
            cuts[i] = sample
    choices = []
    for a, start in cuts.items():
        for b, end in cuts.items():
            if not 5 <= b-a <= 32 or not 19200 <= end-start <= 168000:
                continue
            words = sum(english[a:b])
            if words < .10*(b-a) or words > .72*(b-a) or sum(chinese[a:b]) < 2:
                continue
            if not any(english[j] and chinese[j-1] or chinese[j] and english[j-1] for j in range(a+1,b)):
                continue
            # Retain longer English runs and enough surrounding Han context to learn the switch.
            length = (end-start)/16000
            quality = 2*min(words, 6) - abs(words/(b-a)-.24)*5 - .09*abs(length-4.)
            left = units[a].start() if a else 0
            right = units[b-1].end() if b != len(units) else len(text)
            choices.append((quality, start, end, left, right))
    return max(choices)[1:] if choices else None


def eligible(path):
    with path.open() as f:
        for idx, row in enumerate(map(json.loads, f)):
            if row["is_csw"] and row["lang"] == "cmn" and not row.get("is_synth"):
                if uses_qwen_asr_transcript(row):
                    raise ValueError("Unexpected labels from Qwen3-ASR")
                yield idx, row


@torch.no_grad()
def build(args):
    assert_allowed_teacher_model(str(args.teacher))
    blocker = isolate(args.golden, args.ime)
    for file in (args.panel/"clips.jsonl", args.speech/"val.jsonl", args.speech/"independent.jsonl"):
        for r in map(json.loads, file.open()):
            blocker.add_sample(r["text"])
    teacher = FireRedTeacher(args.teacher, SongyanUnifiedTokenizer.load(args.tokenizer), torch.device("cuda"))
    pieces = teacher.table.teacher
    source = list(eligible(args.speech/"train.jsonl"))
    if args.limit:
        source = random.Random(3137).sample(source, args.limit)
    source.sort(key=lambda r:r[1]["duration"])
    counts, start = Counter(), monotonic()
    total = len(source)

    def accept(crops, out):
        waves = [x[0] for x in crops]
        seq = [reference(teacher, text) for _, text, _ in crops]
        h, size, mask = teacher.encode(waves)
        best = teacher.model.ctc.ctc_lo(h).argmax(-1)
        paths = [[v for v in x[:n].unique_consecutive().tolist() if v] for x, n in zip(best,size.tolist())]
        # A check against the cropped recording catches missing words at the two edges.
        for (_, text, meta), (n, _, edits, nll, acc) in zip(crops, hypothesis_scores(teacher,h,mask,paths,seq), strict=True):
            if nll > 1.4 or acc < .60 or edits > .45*n:
                counts["rejected"] += 1
                continue
            units, words, _ = csw_profile(text)
            counts.update(retained=1, english=words, units=units, samples=meta["end"]-meta["start"],
                          cropped=int(meta["start"] > 0 or meta["end"] < meta["samples"]))
            print(json.dumps(dict(meta, nll=nll, accuracy=acc, edits=edits, ref=n)), file=out)

    with ThreadPoolExecutor(args.workers) as pool, args.out.open("x") as out:
        for i in range(0, total, args.batch):
            batch = source[i:i+args.batch]
            waves = list(pool.map(lambda item:read_record(args.speech,item[1]), batch))
            targets = [reference(teacher,r["text"]) for _,r in batch]
            hidden, lengths, _ = teacher.encode(waves)
            lengths = lengths.tolist()
            keep = [k for k,y in enumerate(targets)
                    if y and len(y)+sum(a==b for a,b in zip(y,y[1:])) <= lengths[k]]
            if not keep:
                continue
            raw = teacher.model.ctc.ctc_lo(hidden[keep])
            centers = align_frames(raw, [lengths[k] for k in keep], [targets[k] for k in keep]).cpu().numpy()
            del hidden, raw
            crops = []
            for peaks, k in zip(centers, keep, strict=True):
                row_id, row = batch[k]
                w, y = waves[k], targets[k]
                times = (peaks[:len(y)]+.5)*len(w)/lengths[k]
                subset = window(w, row["text"], [pieces[t] or "" for t in y], times)
                if not subset:
                    continue
                a,b,l,r = subset
                text = row["text"][l:r]
                if blocker.is_leaked(text)[0] or blocker.is_leaked(to_simplified(text))[0]:
                    counts["excluded"] += 1
                    continue
                crops.append((w[a:b],text,dict(row=row_id,member=row['member'],start=a,end=b,left=l,right=r,samples=len(w))))
            if crops:
                accept(crops, out)
            if i % (args.batch*32) == 0 or i+args.batch >= total:
                out.flush()
                print(min(total, i+args.batch), "of", total, dict(counts), "elapsed", round(monotonic()-start,2),
                      "peak_gb", round(torch.cuda.max_memory_allocated()/1.e9,2), flush=True)
    print("Hours", round(counts["samples"]/57600000, 2),
          "English percent", round(100*counts["english"]/max(1,counts["units"]), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("speech","teacher","tokenizer","golden","ime","panel","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=3)
    build(p.parse_args())
