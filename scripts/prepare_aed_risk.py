#!/usr/bin/env python3
"""Collect competing speech paths for supervised minimum error training.

Usage: python scripts/prepare_aed_risk.py --source FireRedASR2-AED --train reviewAudio \
    --extension acousticMix --calibration cal.pt --from-encoder step_001000.pt --out risk
The original dataset transcript is the only reference. Held recordings are excluded.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from eval_aed_windows import _reuse_audio
from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from train_mobile_aed_qat import Recordings, scheduled_switches


def alternatives(tokenizer, reference, language, hypotheses, *, normalize=False):
    # Normalize errors, but preserve the exact speech wordpieces scored at inference.
    lang = "en" if language == "en" else "yue" if language == "yue" else "cmn"
    def units(text):
        return tuple(tokenize_for_mer(text, lang=lang, yue_semantic_parity=False))
    gold = units(reference)
    seen = {gold}
    rows = []
    for ids in hypotheses:
        text = re.sub("<blank>|<sil>", "", tokenizer.detokenize(ids))
        cand = units(text)
        if cand not in seen:
            seen.add(cand)
            edits = int(distance(gold, cand))
            rows.append((ids, edits/max(1, len(gold)) if normalize else edits))
    return rows


@torch.inference_mode()
def prepare(args):
    torch.set_num_threads(1)
    corpus = Recordings(args.train, args.extension, args.supplement, conversation=args.conversation)
    subset = args.switch_batches
    selection = sorted(scheduled_switches(corpus, subset)) if subset else corpus.train
    ids = np.random.default_rng(40701).permutation(selection)
    print("Recordings", len(ids), dict(Counter(corpus.labels[i][2] for i in ids)), flush=True)
    guide = AedGuide(args.source, torch.device("cuda"))
    quantize_aed(guide.model, calibration=args.calibration)
    state = restore_aed_vectors(guide.model, args.from_encoder, args.calibration)
    enable_aed_activation8(guide.model)
    cfg = dict(train=args.train.name, extension=args.extension.name if args.extension else None,
               beam=args.beam, step=state["step"], encoder="/".join(args.from_encoder.parts[-2:]),
               calibration=args.calibration.name, activation8=True)
    if subset:
        cfg.update(switch_batches=subset.name, objective="mer",
                   supplement=args.supplement.name if args.supplement else None,
                   conversation=[p.name for p in args.conversation or ()])
    if not args.preflight:
        args.out.mkdir(exist_ok=True, parents=True)
        dest = args.out/"config.json"
        if dest.exists() and json.loads(dest.read_text()) != cfg:
            raise ValueError("Choose a fresh directory for this acoustic model and training split")
        dest.write_text(json.dumps(cfg))
    if args.preflight:
        ids = sorted(ids, key=lambda i: len(corpus.pcm[i]))
        ids = ids[:args.batch]+ids[-args.batch:]
    start = monotonic()
    for offset in range(0, len(ids), 512):
        dest = args.out/f"train_{offset:06d}.jsonl.gz"
        if not args.preflight and dest.exists():
            continue
        chunk = sorted(ids[offset:offset+512],key=lambda i:len(corpus.pcm[i]))
        rows = []
        for idx in range(0,len(chunk),args.batch):
            block = chunk[idx:idx+args.batch]
            enc, _, mask = guide.encode([corpus.audio(i) for i in block])
            with _reuse_audio(guide.decoder):
                paths = guide.decoder.batch_beam_search(enc, mask, beam_size=args.beam, nbest=args.beam,
                                                       softmax_smoothing=1.25, length_penalty=.6)
            for i, items in zip(block, paths, strict=True):
                _,key,lang,ref = corpus.labels[i]
                wrong = alternatives(guide.tokenizer, ref, lang, [p["yseq"].tolist() for p in items],
                                     normalize=bool(subset))
                rows.append((int(i),key,wrong))
        if not args.preflight:
            tmp = dest.with_suffix(".partial")
            with gzip.open(tmp,"wt")as out:
                for row in rows:
                    out.write(json.dumps(row,separators=(",",":"))+"\n")
            tmp.replace(dest)
        print("Alternatives",offset+len(rows),len(ids),dict(Counter(len(r[2])for r in rows)),
              "elapsed",round(monotonic()-start,1),"peak GiB",
              round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("train","extension","source","calibration","from-encoder","out"):
        p.add_argument("--"+key,type=Path,required=key!="extension")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--supplement", type=Path)
    p.add_argument("--conversation", type=Path, nargs="+")
    p.add_argument("--switch-batches", type=Path,
                   help="Mine only scheduled mixed recordings and normalize edits by reference length")
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--beam",type=int,default=4)
    args = p.parse_args()
    if (args.supplement or args.conversation) and not args.switch_batches:
        p.error("Use --switch-batches to mine the extended mixed panel")
    prepare(args)
