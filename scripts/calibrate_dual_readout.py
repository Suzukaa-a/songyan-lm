#!/usr/bin/env python3
"""Fit train-only speech readouts on training recordings and measure held-out next-token accuracy.

Usage: PYTHONPATH=src python scripts/calibrate_dual_readout.py --model FILE --teacher DIR \
    --speech DIR --tokenizer FILE --out FILE
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from clean_and_distill_phase1 import assert_allowed_teacher_model
from songyan_omni.cross_tokenizer import DualReadout, FireRedTeacher, reference_confidence, teacher_divergence
from songyan_omni.mobile import MobileModel, speech_targets
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import bucket, read_record, SpeechStream


def report(natural, mapped, labels):
    ce = F.cross_entropy(mapped.float(), labels, reduction="none")
    return torch.stack((natural.argmax(1) == labels, mapped.argmax(1) == labels,
                        reference_confidence(natural, labels), reference_confidence(mapped, labels), ce), 1)


@torch.enable_grad()
def refine(dual, student, teacher, labels, target_head, native_head, epochs, seed):
    # Fit only the small readouts. Acoustic and language parameters stay frozen during calibration.
    generator = torch.Generator(device=student.device).manual_seed(seed)
    optim = torch.optim.AdamW(dual.parameters(), lr=.00065, betas=(.9, .99), fused=True)
    for epoch in range(epochs):
        for ix in torch.randperm(len(student), generator=generator, device=student.device).split(512):
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw, forward, reverse = dual.predictions(student[ix], teacher[ix], target_head, native_head)
            transfer = teacher_divergence(forward, raw.detach(), 1.25).mean()
            read = F.cross_entropy(reverse.float(), labels[ix])
            (transfer + read).backward()
            torch.nn.utils.clip_grad_norm_(dual.parameters(), 5., error_if_nonfinite=True)
            optim.step()
        print("Readout pass", epoch+1, round(transfer.item(), 4), round(read.item(), 4), flush=True)


@torch.no_grad()
def run():
    ap = argparse.ArgumentParser()
    for key in ("model", "teacher", "tokenizer", "speech", "out"):
        ap.add_argument("--"+key, required=True, type=Path)
    ap.add_argument("--batches", type=int, default=72)
    ap.add_argument("--batch", type=int, default=36)
    ap.add_argument("--seed", type=int, default=173121)
    ap.add_argument("--penalty", type=float, default=.04)
    ap.add_argument("--epochs", type=int, default=0, help="Refine the two readouts on training pairs only")
    args = ap.parse_args()
    assert_allowed_teacher_model(str(args.teacher))
    dataset = SpeechStream(args.speech, args.batch, seed=args.seed, workers=5, dense_csw=.55,
                           hotwords=0., concat=0., silence=0.,
                           speech_shares=dict(cmn=25, csw=25, en=30, regional_cmn=5, yue=15))
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    model = MobileModel.from_checkpoint(args.model, tok).eval().cuda()
    teacher = FireRedTeacher(args.teacher, tok, device)
    mel = MelExtractor(device)
    head = teacher.model.decoder.tgt_word_prj.weight
    dual = DualReadout(model.embed.weight.size(1), head.size(1)).to(device)

    def capture(waves, refs):
        ids, ix, y = speech_targets(tok, refs, [""]*len(refs), device)
        t = teacher.targets(waves, refs, native=True)
        pos = ix[t.index]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            memory, _, _ = model.from_audio(waves, mel)
            h = model.net(ids, audio_memory=memory, return_logits=False)["hidden"]
        return h.flatten(0, 1).index_select(0, pos), t, y[t.index], pos//ids.size(1)

    data = []
    try:
        for i in range(args.batches):
            waves, refs, _, _ = dataset.batch()
            student, soft, labels, _ = capture(waves, refs)
            data.append((student, soft.hidden, labels))
            if i in (0, 9) or (i+1) % 24 == 0:
                print("Training prefixes", i+1, sum(len(x) for x, _, _ in data), dict(dataset.counts), flush=True)
    finally:
        dataset.close()
    x, t, labels = [torch.cat(values) for values in zip(*data)]
    print("Fitting", x.shape, t.shape, x.float().std().item(), t.float().std().item(), flush=True)
    dual.calibrate(x, t, args.penalty)
    if args.epochs:
        refine(dual, x, t, labels, model.embed.weight, head, args.epochs, args.seed)
    torch.save({k: v.cpu() for k, v in dual.state_dict().items()}, args.out)
    samples = sorted(map(json.loads, (args.speech/"independent.jsonl").open()), key=lambda r: r["duration"])
    metrics = defaultdict(list)
    for start in range(0, len(samples), args.batch):
        rows = samples[start:start+args.batch]
        h, soft, y, owner = capture([read_record(args.speech, r) for r in rows], [r["text"] for r in rows])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native, to_teacher, to_student = dual.predictions(h, soft.hidden, model.embed.weight, head)
            logits = model.logits(h)
        results = torch.cat((report(native, to_teacher, soft.reference), report(logits, to_student, y)), 1)
        by_lang = defaultdict(list)
        for j, r in enumerate(owner.tolist()):
            by_lang[bucket(rows[r])].append(j)
        for k, members in by_lang.items():
            metrics[k].append(results[members].cpu())
    summary = {}
    columns = ("native", "projected", "confidence", "projected_confidence", "projected_ce")
    for k, batch in metrics.items():
        scores = torch.cat(batch)
        means = scores.mean(0).tolist()
        summary[k] = {"n": len(scores)}
        for offset, space in ((0, "teacher"), (5, "student")):
            summary[k][space] = {name: round(means[offset+i], 5) for i, name in enumerate(columns)}
        print(k, summary[k], flush=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
