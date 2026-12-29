#!/usr/bin/env python3
"""Compare the mobile recognizer on adjacent development excerpts from the same recording.

Usage: python scripts/validate_contiguous_speech.py --data spokenPassage --model transferM \
  --native build --expert english.syen --phrases phrases.sypi --mandarin reader --out continuous.npz
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.unified_batches import bucket, read_record
from validate_mobile_branches import recognize


def adjacent(folder):
    sources = defaultdict(list)
    with (folder/"dev.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("review") in ("rejected", "filtered_batch"):
                continue
            source, start, end = row["id"].rsplit("_", 2)
            sources[source].append((int(start), int(end), row))
    for source, rows in sorted(sources.items()):
        group = []
        for item in sorted(rows):
            if group and (item[0] != group[-1][1] or item[1]-group[0][0] > 103000):
                if len(group) > 1:
                    yield source, group
                group = []
            group.append(item)
        if len(group) > 1:
            yield source, group


def recordings(folder):
    for source, group in adjacent(folder):
        waves = [read_record(folder, r) for a,b,r in group]
        if any(len(w) != (b-a)*16 for (a,b,_), w in zip(group[:-1], waves[:-1], strict=True)):
            continue
        wave = np.concatenate(waves)
        text = " ".join(r["text"] for a,b,r in group)
        lang = "csw" if any(bucket(r) == "csw" for a,b,r in group) else "cmn"
        yield source, group[0][0], (wave, text, lang, lang)


def pauses(wave):
    # Choose the same pause for every model, using PCM only, never caption times.
    while len(wave) > 35*16000:
        center = len(wave) // (1+(len(wave)-1)//(30*16000))
        cuts = np.arange(center-2*16000, center+2*16000+1, 160)
        power = [np.dot(wave[p-640:p+640], wave[p-640:p+640]) for p in cuts]
        cut = int(cuts[np.argmin(power)])
        yield wave[:cut]
        wave = wave[cut:]
    yield wave


def run(args):
    rows = sorted(recordings(args.data), key=lambda row: len(row[-1][0]))
    sources, starts, cases = zip(*rows, strict=True)
    lengths = np.array([len(w) for w,_,_,_ in cases])
    keys = np.array([k for w,_,_,k in cases])
    print("Contiguous recordings", len(set(sources)), dict(Counter(keys)),
          "seconds", np.round(lengths[[0,-1]]/16000, 2), flush=True)
    if args.mandarin:
        args.mandarin_gate = args.mandarin/"mandarin.syrg"
    if args.pauses:
        pieces, groups = [], []
        for w,_,lang,k in cases:
            size = len(pieces)
            pieces.extend((part, "", lang, k) for part in pauses(w))
            groups.append(slice(size, len(pieces)))
        predicted = recognize(args, pieces)
        results = [" ".join(predicted[group]) for group in groups]
    else:
        results = recognize(args, cases)
    errors = np.array([100*compute_normalized_mer(r, h, lang=l, yue_semantic_parity=False)
                       for (_,r,l,k), h in zip(cases, results, strict=True)])
    np.savez_compressed(args.out, sources=sources, starts=starts, lengths=lengths,
                        keys=keys, errors=errors, output=results)
    for key in sorted(set(keys)):
        print("Passage", key, round(float(errors[keys==key].mean()), 4), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "model", "native", "expert", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("mandarin", "phrases"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--pauses", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args())
