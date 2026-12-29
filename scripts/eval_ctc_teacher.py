#!/usr/bin/env python3
"""Score acoustic alternatives with a frozen independent speech teacher.

Usage: PYTHONPATH=src python scripts/eval_ctc_teacher.py --teacher DIR --tokenizer FILE \
    --input LATTICE --validation CORPUS --out DIR
Use --golden DIR --coefficients FILE for the fixed evaluation.
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from audit_speech_pairs import reference
from clean_and_distill_phase1 import assert_allowed_teacher_model
from eval_ctc_blocks import calibrate, transcript
from eval_ctc_refinement import validation_clips, write_predictions
from eval_ctc_search import read_lattice
from songyan_omni.cross_tokenizer import FireRedTeacher
from songyan_omni.ctc_beam import block_candidates
from songyan_omni.golden import load_clips
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def alternatives(blocks):
    """Vary one span at a time. Keep all other spans fixed without reading reference text."""
    first = [max(b, key=b.get) for b in blocks]
    for i, block in enumerate(blocks):
        left, right = "".join(first[:i]), "".join(first[i+1:])
        yield [(word, score, (left + word + right).strip()) for word, score in block.items()]


def log_likelihood(teacher, memory, mask, owners, sequences):
    # Include EOS to prevent empty strings and truncated hypotheses from getting a free pass.
    end = teacher.model.decoder.eos_id
    y = torch.full((len(sequences), max(map(len, sequences))+1), -100, device=memory.device)
    for i, seq in enumerate(sequences):
        y[i, :len(seq)+1] = torch.tensor([*seq, end], device=memory.device)
    hidden = teacher.decoder_states(memory[owners], mask[owners], sequences)
    valid = y.ne(-100)
    scores = teacher.model.decoder.tgt_word_prj(hidden[valid])
    loss = F.cross_entropy(scores.float(), y[valid], reduction="none")
    return y.new_zeros(y.size(0), dtype=torch.float32).index_add_(0, valid.nonzero()[:, 0], -loss)


def rescore(teacher, waves, groups, batch):
    memory, _, mask = teacher.encode(waves)
    ids, work = {}, {}
    for i, group in enumerate(groups):
        for parts in group:
            for _, _, text in parts:
                if text not in ids:
                    ids[text] = tuple(reference(teacher, text))
                work[i, ids[text]] = None
    tasks = sorted(work, key=lambda item: len(item[1]))
    for j in range(0, len(tasks), batch):
        todo = tasks[j:j+batch]
        owners, sequences = zip(*todo)
        scores = log_likelihood(teacher, memory, mask, list(owners), sequences)
        work.update(zip(todo, scores.tolist(), strict=True))
    return [[[dict(text=word, acoustic=a, lm=work[i, ids[text]], length=len(ids[text]))
              for word, a, text in parts] for parts in group] for i, group in enumerate(groups)]


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    assert_allowed_teacher_model(str(args.teacher))
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    clips = validation_clips(args.validation) if args.validation else load_clips(args.golden)
    setup = dict(width=args.width, min_frames=args.min_frames)
    if args.golden:
        coefficients = json.loads(args.coefficients.read_text())
        if coefficients["setup"] != setup:
            raise ValueError("Use the same search settings for calibration and evaluation")
    teacher = FireRedTeacher(args.teacher, tok, torch.device("cuda"))
    lattice = iter(read_lattice(args.input, clips))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        groups = [list(alternatives(block_candidates(next(lattice), tok.decode, args.width, args.min_frames)))
                  for _ in batch]
        rows.extend(rescore(teacher, [c.load() for c in batch], groups, args.decoder_batch))
        if not i or len(rows) % (args.batch*10) == 0:
            print("Scored", len(rows), len(clips), round(time.monotonic()-start, 2),
                  round(torch.cuda.max_memory_allocated()/1.e9, 2), flush=True)
    if args.validation:
        coefficients = dict(calibrate(clips, rows), setup=setup)
        (args.out / "coefficients.json").write_text(json.dumps(coefficients, indent=2))
    print(coefficients, flush=True)
    for name, weight, bonus in [("beam", 0., 0.), ("teacher", 1., 0.),
                                ("rescored", coefficients["weight"], coefficients["bonus"])]:
        texts = [transcript(row, weight, bonus) for row in rows]
        write_predictions(args.out/name, clips, texts, [{}]*len(clips), time.monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("teacher", "tokenizer", "input", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    sources = p.add_mutually_exclusive_group(required=True)
    for name in ("validation", "golden"):
        sources.add_argument("--"+name, type=Path)
    p.add_argument("--coefficients", type=Path)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--min-frames", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--decoder-batch", type=int, default=48)
    args = p.parse_args()
    if args.golden and not args.coefficients:
        p.error("--golden needs --coefficients from the validation set")
    run(args)
