#!/usr/bin/env python3
"""Evaluate the released bilingual Zipformer on untouched conversation and long English speech.

Usage: PYTHONPATH=src:/path/to/Auden/src python scripts/validate_bilingual_zipformer.py \
    --model experts/auden_speech --data sourceDev --golden public_eval [--speech readSpeech]
"""
from argparse import ArgumentParser
from collections import defaultdict
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from eval_bilingual_zipformer import bank
from songyan_omni.data_utils import compute_normalized_mer
from train_long_speech import heldout
from validate_source_speech import conversation, readings, report


@torch.inference_mode()
def evaluate(model, clips, args, label):
    samples = sorted(clips, key=lambda pair: len(pair[0][0]))
    examples, speakers = zip(*samples)
    predictions = []
    stats = defaultdict(list)
    start = monotonic()
    for i in range(0, len(samples), args.batch):
        batch = examples[i:i+args.batch]
        x = [bank(w, "cpu") for w, *_ in batch]
        sizes = torch.tensor([len(a) for a in x], device="cuda")
        feats = pad_sequence(x, batch_first=True, padding_value=math.log(1.e-10)).cuda()
        texts = model.generate((feats, sizes))
        for hyp, (_, ref, lang, key) in zip(texts, batch, strict=True):
            predictions.append((hyp, "bilingual"))
            stats[key].append(100*compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False))
        if not i or not i % (args.batch*25):
            print(label, len(predictions), len(samples), round(monotonic()-start, 2), flush=True)
    report(label, examples, speakers, predictions, {k:np.asarray(v) for k,v in stats.items()})
    print("Completed", label, len(samples), round(monotonic()-start, 2), flush=True)


def run(args):
    from auden.auto.auto_model import AutoModel
    model = AutoModel.from_pretrained(str(args.model)).cuda().eval()
    print("Frozen bilingual", sum(p.numel() for p in model.parameters()), model.vocab_size, flush=True)
    evaluate(model, conversation(args.data, args.golden), args, "conversation")
    evaluate(model, readings(args.data), args, "books")
    if args.speech:
        evaluate(model, ((x, "") for x in heldout(args.speech, 2000, join_limit=32*16000)), args, "speech")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "data", "golden", "speech"):
        parser.add_argument("--"+name, type=Path, required=name != "speech")
    parser.add_argument("--batch", type=int, default=24)
    run(parser.parse_args())
