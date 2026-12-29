#!/usr/bin/env python3
"""Fit a training-only speech projection and estimate the time offset on separate training recordings.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/calibrate_acoustic_transfer.py \
    --model FILE --teacher DIR --speech DIR --tokenizer FILE --out FILE
"""

import argparse
import json
from pathlib import Path

import torch
from clean_and_distill_phase1 import assert_allowed_teacher_model
from songyan_omni.acoustic_transfer import AcousticTransfer, frame_pairs, speech_mass
from songyan_omni.cross_tokenizer import FireRedAcoustics
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import SpeechStream


def examples(batch, limit, radius):
    student, lengths, target, sizes = batch
    row, _, _, teacher = frame_pairs(lengths, sizes, 0)
    # All offsets compete on the very same speech frames, including the same CTC peaks.
    valid = (teacher >= radius) & (teacher + radius < sizes[row])
    candidates = valid.nonzero().flatten()
    idx = candidates[torch.randperm(len(candidates), device=row.device)[:limit]]
    row, teacher = row[idx], teacher[idx]
    windows = torch.arange(-radius, radius+1, device=row.device)
    # Keep teacher indices fixed and vary their match in the student. This lets us
    # compare all offsets even when the teacher's distribution changes abruptly.
    times = teacher[:, None] - windows
    slots = times + times // 25
    mask = slots[:, -1] >= 0
    mask &= slots[:, 0] < 2 * torch.as_tensor(lengths, device=row.device)[row]
    pairs = student[row[mask, None], slots[mask]//2]
    return pairs, slots[mask] % 2, target[row[mask], teacher[mask]]


@torch.no_grad()
def run():
    p = argparse.ArgumentParser()
    for key in ("model", "teacher", "speech", "tokenizer", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--batches", type=int, default=34)
    p.add_argument("--per-batch", type=int, default=1536)
    p.add_argument("--radius", type=int, default=4)
    p.add_argument("--seed", type=int, default=376191)
    p.add_argument("--penalty", type=float, default=.025)
    args = p.parse_args()
    assert_allowed_teacher_model(str(args.teacher))
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    data = SpeechStream(args.speech, args.batch, workers=3, seed=args.seed, dense_csw=0.,
                        hotwords=0., silence=0., concat=0.,
                        speech_shares=dict(cmn=24, csw=22, en=27, regional_cmn=9, yue=18))
    model = MobileModel.from_checkpoint(args.model, tok).eval().bfloat16().to(device)
    teacher = FireRedAcoustics(args.teacher, device)
    head = teacher.model.ctc.ctc_lo
    mel = MelExtractor(device)
    collected = []
    try:
        for i in range(args.batches):
            waves, _, _, _ = data.batch()
            frames, sizes, _, _ = model.audio_frames(waves, mel)
            reference, lens, _ = teacher.encode(waves)
            sample = examples((frames, sizes, reference, lens), args.per_batch, args.radius)
            collected.append(tuple(x.cpu() for x in sample))
            if i in (0, 3) or (i+1) % 10 == 0:
                print("Batches", i+1, "examples", dict(data.counts), "frame pairs", sum(len(b[2]) for b in collected))
    finally:
        data.close()

    # Split by batch, never by overlapping windows within one recording.
    boundary = max(1, args.batches * 4 // 5)
    n = sum(len(t) for _, _, t in collected[:boundary])
    xs, phases, targets = [torch.cat(group).to(device) for group in zip(*collected)]
    mass = speech_mass(head, targets[n:])
    result = dict(fit_pairs=n, check_pairs=len(mass), peak_pairs=int((mass >= .5).sum()), lags=[])
    best = float("inf")
    for j, lag in enumerate(range(-args.radius, args.radius+1)):
        adapter = AcousticTransfer(xs.size(-1), targets.size(-1), lag).to(device)
        adapter.fit(xs[:n, j], phases[:n, j], targets[:n], args.penalty)
        err, similarity = adapter.costs(xs[n:, j].float(), phases[n:, j], targets[n:])
        score = ((.15+.85*mass)*err).sum()/(.15+.85*mass).sum()
        metrics = dict(offset=lag, weighted_mse=score.item(), cosine=similarity.mean().item(),
                       peak_cosine=similarity[mass >= .5].mean().item())
        print(metrics, flush=True)
        result["lags"].append(metrics)
        if metrics["weighted_mse"] < best:
            best = metrics["weighted_mse"]
            result["offset"] = lag
            winner = adapter
    result["peak_gb"] = round(torch.cuda.max_memory_allocated()/1.e9, 3)
    print("Selected offset", result["offset"], "peak GB", result["peak_gb"])
    torch.save(dict(offset=winner.offset, projection=winner.cpu().state_dict()), args.out)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()

