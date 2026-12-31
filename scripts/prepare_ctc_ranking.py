#!/usr/bin/env python3
"""Build training choices from the acoustic model and reference edit costs.

Usage: PYTHONPATH=src python scripts/prepare_ctc_ranking.py --speech DIR \
  --acoustic DIR --tokenizer FILE --out DIR --batches 1000
"""
import argparse
from collections import Counter, deque
from contextlib import contextmanager
import importlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from songyan_omni.ctc_beam import block_candidates, logadd, windows
from songyan_omni.ctc_choices import distance
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream, bucket


def prepare_worker(tokenizer, native=False):
    global vocab, native_segments
    vocab = SongyanUnifiedTokenizer.load(tokenizer)
    native_segments = None
    if native:
        from ctc_training_search import segments
        native_segments = segments


def mobile_blocks(table, decode):
    for block in table:
        row = {}
        for ids, weight in block:
            text = decode(ids)
            row[text] = logadd(row.get(text, -float("inf")), weight)
        yield row


def preferences(text, blocks, context):
    truth = tokenize_for_mer(text)
    if not truth:
        return
    greedy = [max(row, key=row.get) for row in blocks]
    for i, row in enumerate(windows(blocks, context)):
        # Other blocks are held fixed. Only the change in true edit cost enters the ranking loss.
        left, right = "".join(greedy[:i]), "".join(greedy[i+1:])
        row.sort(key=lambda option: -option[1])
        best = row[0][1]
        costs = []
        for chunk, score, candidate in row:
            if best - score > 8.:
                continue
            hyp = tokenize_for_mer(left + chunk + right)
            cost = distance(truth, hyp)
            costs.append([candidate, round(score-best, 4), cost])
        least = min(r[2] for r in costs)
        if costs[0][2] > len(truth) * .7 + 1 or all(c == least for _, _, c in costs):
            continue
        yield [(s, a, c-least) for s, a, c in costs]


def search(sample):
    key, ref, ids, scores, width, minimum, context = sample
    if native_segments:
        groups = list(mobile_blocks(native_segments(ids, scores, width, minimum), vocab.decode))
    else:
        frames = [(s[0], list(zip(i, s[1:], strict=True))) for i, s in zip(ids.tolist(), scores.tolist(), strict=True)]
        groups = block_candidates(frames, vocab.decode, width, minimum)
    return key, ref, list(preferences(ref, groups, context))


@contextmanager
def acoustic_model(args):
    if args.experiment:
        from train_shared_qat import attach
        from train_shared_readout import fixed_speech
        from train_switch_density import setup
        from songyan_omni.routed_acoustic import acoustic_forward

        cfg = setup(args.experiment)
        if cfg.pool/"tokenizer.json" != args.tokenizer:
            raise ValueError("Use the keyboard vocabulary paired with the speech experiment")
        with fixed_speech(cfg) as draft:
            grid = torch.load(args.grid, weights_only=True, map_location="cpu")
            attach(draft.speech, grid)
            yield draft.speech, lambda waves: acoustic_forward(draft, waves)[:2]
    elif args.base:
        from eval_upper_expert import load_evaluation_trunk
        from songyan_omni.routed_acoustic import acoustic_forward

        args.pool = args.tokenizer.parent
        draft, trunk = load_evaluation_trunk(args)
        try:
            with trunk.attach(draft.speech.encoder) as routes:
                def forward(waves):
                    routes.clear()
                    logits, lengths, *_ = acoustic_forward(draft, waves)
                    return logits, lengths
                yield draft.speech, forward
        finally:
            draft.close()
    else:
        tok = SongyanUnifiedTokenizer.load(args.tokenizer)
        speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)

        def original(waves):
            h, _, sizes, _ = speech.encode(waves)
            return speech.logits(h), sizes

        yield speech, original


class ScreenedSpeech:
    """Reproduce the speech training mixture without sampling from dev archives."""

    def __init__(self, args):
        from select_training_speech import selected_ids
        from train_bilingual_transfer import AudioBatches
        from train_switch_density import setup
        from songyan_omni.unified_batches import read_record

        cfg = setup(args.experiment)
        cfg.batch, cfg.seed = args.batch, args.seed
        self.speech = AudioBatches(cfg)
        ids = selected_ids(args.eligible)
        for name, rows in self.speech.samples.items():
            self.speech.samples[name] = [(p,r) for p,r in rows if (r["source"], r["id"]) in ids]
        self.step = 0
        self.read = read_record
        self.sources, self.counts = Counter(), Counter()

    def batch(self):
        self.step += 1
        examples = self.speech.select(self.step)
        self.current_records = [[row] for _,row in examples]
        self.sources.update(row["source"] for _,row in examples)
        self.counts.update(bucket(row) for _,row in examples)
        return [self.read(p,r) for p,r in examples], [r["text"] for _,r in examples], None, None


@torch.inference_mode()
def extract(args, pool, corpus, speech, forward):
    counts, wins = Counter(), Counter()
    hours = 0.
    pending = deque()
    start = time.monotonic()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with (args.out/"groups.jsonl").open("w") as f:
        def flush():
            for key, ref, choices in pending.popleft().get(timeout=90):
                if choices:
                    print(json.dumps([key, ref, choices], ensure_ascii=False, separators=(",", ":")), file=f)
                counts[key] += len(choices)
                wins[key] += sum(group[0][2] > 0 for group in choices)

        for step in range(1, args.batches+1):
            waves, refs, _, _ = corpus.batch()
            keys = [bucket(r[0]) for r in corpus.current_records]
            hours += sum(len(w) for w in waves) / 57600000
            raw, sizes = forward(waves)
            top, local = raw[:, :, 1:].topk(8, dim=-1)
            dest = speech.ids[local+1].cpu().numpy().astype(np.uint16)
            scores = torch.cat((raw[:, :, :1], top), -1) - top[:, :, :1]
            scores = (scores.float() if args.native_search else scores.half()).cpu().numpy()
            del raw
            work = [(k, r, dest[i, :n], scores[i, :n], args.width, args.min_frames, args.context)
                    for i, (k, r, n) in enumerate(zip(keys, refs, sizes, strict=True))]
            pending.append(pool.map_async(search, work, 4))
            if len(pending) > 8:
                flush()
            if step % 100 == 0 or step == args.batches or step == 20:
                if step == args.batches:
                    while pending:
                        flush()
                f.flush()
                print(json.dumps(dict(batch=step, elapsed=round(time.monotonic()-start, 2),
                                     hours=round(hours, 2), groups=sum(counts.values()),
                                     missed=sum(wins.values()), by_language=counts,
                                     sampling=corpus.counts, peak_gb=round(torch.cuda.max_memory_allocated()/1.e9, 2))))
    print("Sources", dict(corpus.sources), flush=True)
    print("Revisions", dict(wins), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("speech", "acoustic", "experiment", "eligible", "grid"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--base", type=Path, help="Language experts for the keyboard containing the tokenizer")
    p.add_argument("--shared", type=Path, help="Folded projections for the language experts")
    p.add_argument("--native-search", action="store_true", help="Use the compiled mobile CTC search")
    p.add_argument("--batches", type=int, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--processes", type=int, default=6)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--min-frames", type=int, default=40)
    p.add_argument("--context", type=int, default=18)
    p.add_argument("--seed", type=int, default=932876)
    args = p.parse_args()
    if args.experiment:
        if not args.eligible or not args.grid:
            p.error("Supply training IDs and the calibrated speech grid with --experiment")
    elif not args.speech or not args.acoustic:
        p.error("Supply --speech and --acoustic, or use a screened --experiment")
    if args.shared and not args.base:
        p.error("--shared requires --base")
    if args.base and args.tokenizer.name != "tokenizer.json":
        p.error("--base uses the keyboard directory containing tokenizer.json")
    if args.native_search:
        importlib.import_module("ctc_training_search")
    with mp.get_context("fork").Pool(args.processes, prepare_worker, (args.tokenizer, args.native_search)) as pool:
        if args.experiment:
            torch.set_num_threads(2)
            torch.cuda.set_per_process_memory_fraction(.11)
            with acoustic_model(args) as (speech, forward):
                extract(args, pool, ScreenedSpeech(args), speech, forward)
            raise SystemExit(0)
        corpus = SpeechStream(args.speech, args.batch, seed=args.seed, workers=4, silence=0.,
                              concat=.08, hotwords=0., limit_seconds=20., dense_csw=.4,
                              speech_shares=dict(cmn=23, csw=31, en=24, regional_cmn=8, yue=14))
        try:
            with acoustic_model(args) as (speech, forward):
                extract(args, pool, corpus, speech, forward)
        finally:
            corpus.close()
