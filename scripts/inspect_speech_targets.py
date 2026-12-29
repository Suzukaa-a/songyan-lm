#!/usr/bin/env python3
"""Measure where resegmentation affects prediction with a known correct prefix.

Usage: PYTHONPATH=src python scripts/inspect_speech_targets.py --source DIR --tokenizer FILE \
       --speech DIR --model FILE --out FILE [--native]
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from songyan_omni.aligned import AlignedModel, LANGUAGES, NativeTranscriptControl, TRANSCRIPT, constrain_speech_logits
from songyan_omni.resegmentation import PieceRecovery
from songyan_omni.tokenizer import BYTE_OFFSET, EOS_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import bucket, read_record


def annotate(recovery, row, native):
    """Keep the same reference word boundaries in both conditions."""
    seq = LANGUAGES[row["lang"]] + [TRANSCRIPT]
    types = ["language"] + ["format"] * (len(seq)-1)
    replaced = False
    for piece in recovery.source.tokenize(row["text"]):
        ids, missing = recovery.split(piece)
        kind = "replaced" if missing else "next" if replaced else "unchanged"
        if native:
            ids = [BYTE_OFFSET + recovery.source.convert_tokens_to_ids(piece)]
        seq.extend(ids)
        types.extend([kind] + ["continuation"]*(len(ids)-1))
        replaced = missing
    return seq + [EOS_ID], types + ["end"]


@torch.inference_mode()
def evaluate(opts):
    from transformers import Qwen2TokenizerFast

    target = SongyanUnifiedTokenizer.load(opts.tokenizer)
    source = Qwen2TokenizerFast.from_pretrained(opts.source, local_files_only=True)
    recovery = PieceRecovery(source, target, 1.)
    tok = NativeTranscriptControl(opts.source) if opts.native else target
    load = AlignedModel.from_source if opts.model.is_dir() else AlignedModel.from_checkpoint
    model = load(opts.model, tok).eval().bfloat16().cuda()
    mel = MelExtractor(torch.device("cuda"))
    examples = sorted(map(json.loads, (opts.speech/"independent.jsonl").open()), key=lambda r: r["duration"])
    results = defaultdict(lambda: defaultdict(lambda: [0., 0., 0., 0]))
    for offset in range(0, len(examples), opts.batch):
        batch = examples[offset:offset+opts.batch]
        answers, types = zip(*(annotate(recovery, r, opts.native) for r in batch), strict=True)
        groups = [(bucket(r), ty) for r, names in zip(batch, types, strict=True) for ty in names]
        waves = [read_record(opts.speech, r) for r in batch]
        feats, lens = model.features(waves, mel)
        x, ix, y = model.audio_inputs(feats, lens, [""]*len(batch), answers)
        logits = model.supervised(x, ix, speech_labels=y).float()
        full = F.cross_entropy(logits, y, reduction="none")
        constrain_speech_logits(logits, y, model.text_rows, model.lang_rows)
        cost = F.cross_entropy(logits, y, reduction="none")
        ok = logits.argmax(1).eq(y)
        for (group, kind), (a, b, c) in zip(groups, torch.stack((full, cost, ok), 1).tolist(), strict=True):
            for key in ("all", group):
                values = results[key][kind]
                values[0] += a
                values[1] += b
                values[2] += c
                values[3] += 1
    report = {}
    for group, values in results.items():
        report[group] = {kind: dict(count=n, unmasked=a/n, constrained=b/n, acc=c/n)
                         for kind, (a, b, c, n) in values.items()}
        total = sum(v[3] for k, v in values.items() if k in ("unchanged", "replaced", "next"))
        nll = sum(v[1] for k, v in values.items() if k not in ("language", "format", "end"))
        report[group]["nll_per_original_piece"] = nll / total
    opts.out.write_text(json.dumps(report, indent=2))
    print(opts.model, report["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("source", "tokenizer", "model", "speech", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--native", action="store_true")
    p.add_argument("--batch", type=int, default=12)
    evaluate(p.parse_args())
