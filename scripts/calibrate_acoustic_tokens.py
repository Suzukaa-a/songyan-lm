#!/usr/bin/env python3
"""Count token use in training transcripts and keyboard inputs for a shared vocabulary.

Usage: python scripts/calibrate_acoustic_tokens.py --speech CORPUS --typing TYPING \
    --sentencepiece MODEL --out counts.json
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def training_counts(speech, typing, model, shared=None):
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(model))
    freq, issues, removed = Counter(), Counter(), Counter()
    if shared:
        from songyan_omni.tokenizer import SongyanUnifiedTokenizer
        from songyan_omni.acoustic_vocabulary import readout_rows, source_pieces, unalignable
        source = source_pieces([sp.id_to_piece(i) for i in range(sp.vocab_size())])
        allowed = {i for i, _ in readout_rows(SongyanUnifiedTokenizer.load(shared), source) if i}
    count = 0
    with (speech / "train.jsonl").open() as lines:
        for line in lines:
            row = json.loads(line)
            ids = sp.encode(row["text"], out_type=int)
            freq.update(ids)
            if shared:
                # The archive stores a rounded duration, so these are estimates for unspliced recordings.
                steps = max(1, (round(row["duration"]*16000)-400)//160+1)
                reason = unalignable(ids, allowed, (steps+5)//6)
                if reason:
                    issues[reason] += 1
                    removed[row["source"]] += 1
            count += 1
    # Keep pure keyboard spelling tokens and common homophones in the selection.
    rows = np.memmap(typing / "ids.u16", mode="r", dtype="<u2")
    typed = np.zeros(24576, dtype=np.int64)
    block = 1 << 20
    for offset in range(0, len(rows), block):
        typed += np.bincount(rows[offset:offset+block], minlength=len(typed))
    return dict(utterances=count, unaligned=dict(issues), unaligned_sources=dict(removed), speech=[freq[i] for i in range(sp.vocab_size())], typing=typed.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for opt in ("speech", "typing", "sentencepiece", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--shared", type=Path, help="Measure transcript coverage in a fitted tokenizer")
    args = p.parse_args()
    result = training_counts(args.speech, args.typing, args.sentencepiece, args.shared)
    if args.shared:
        print("Unaligned", result["unaligned"], result["unaligned_sources"])
    print("Training utterances", result["utterances"], "speech pieces", sum(result["speech"]),
          "keyboard pieces", sum(result["typing"]))
    args.out.write_text(json.dumps(result))
