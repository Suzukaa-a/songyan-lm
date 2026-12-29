#!/usr/bin/env python3
"""Run the quantized C++ audio frontend and decoder on complete Golden recordings.

Usage: PYTHONPATH=src python scripts/eval_mobile_asr.py --lib FILE --model DIR --golden DIR --out DIR
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import local
import json
from pathlib import Path
from time import perf_counter_ns

from eval_mobile_runtime import Session, ms
from songyan_omni.golden import load_clips, score
from songyan_omni.utterance import join_text, split_wave
from songyan_omni.tokenizer import (
    AUDIO_END_ID, AUDIO_START_ID, BOS_ID, CTX_END_ID, CTX_START_ID, IME_HZ_ID, LANG_AUTO_ID,
)


def run(opts):
    clips = load_clips(opts.golden, context=opts.context, per_split=opts.per_split)
    opts.out.mkdir(parents=True, exist_ok=True)
    hypotheses, encoder, decoder = [], [], []
    capped = duration_capped = 0
    with (opts.model/"keyboard.sym").open("rb") as f:
        aligned = f.read(8) == b"SYNM\x02\0\0\0"
    with (opts.model/"audio.syma").open("rb") as f:
        ctc = f.read(8) == b"SYNA\x05\0\0\0"
    if ctc and (opts.context or opts.beam > 1):
        raise ValueError("Use --ctc-width without hotwords for CTC search")
    if opts.review and not opts.ctc_width:
        raise ValueError("Review requires ranked CTC decoding")
    if opts.ctc_width and not ctc:
        raise ValueError("Block scoring requires CTC acoustic weights")
    started = perf_counter_ns()
    state = local()
    sessions = []

    def prepare():
        session = Session(opts.lib, opts.model/"keyboard.sym", 1536 if opts.context and aligned else 1024)
        sessions.append(session)
        session.attach(opts.model/"audio.syma")
        state.session = session

    def recognize(clip):
        session = state.session
        samples = clip.load()
        context = [CTX_START_ID, *session.encode(clip.context), CTX_END_ID] if clip.context else []
        prompt = [BOS_ID, *context, AUDIO_START_ID, LANG_AUTO_ID, AUDIO_END_ID, IME_HZ_ID]
        parts = split_wave(samples, opts.segment)
        encoded = decoded = 0
        texts, paths = [], []
        hit = rate_limit = False
        for part in parts:
            before = perf_counter_ns()
            session.prepare_audio(part, review=opts.review)
            ready = perf_counter_ns()
            if opts.guard or aligned or ctc:
                if opts.ctc_width:
                    text, stop = session.transcribe_ranked(opts.ctc_width, opts.lm_weight, opts.lm_bonus,
                                                           opts.speech_lm, max_gap=opts.ctc_gap)
                elif opts.beam > 1:
                    options = session.transcribe_beam(clip.context, opts.beam, margin=opts.margin)
                    paths.append(options)
                    text, _, stop, _ = options[0]
                else:
                    text, stop = session.transcribe(clip.context)
                limited = stop != 0
                rate_limit |= stop == 2
            else:
                text, limited = session.generate(prompt, 512)
            end = perf_counter_ns()
            session.clear_audio()
            texts.append(text)
            encoded += ready-before
            decoded += end-ready
            hit |= limited
        hyp = join_text(texts)
        row = dict(split=clip.split, id=clip.uid, hyp=hyp, capped=hit, duration_capped=rate_limit, samples=len(samples), parts=len(parts),
                   encoder_ms=encoded/1e6, decoder_ms=decoded/1e6)
        if paths:
            row["paths"] = paths
        return row, encoded, decoded

    try:
        # Only independent recordings are parallel. Each session keeps the same
        # single-stream decoder, and ordered map keeps the original clip order.
        if opts.workers == 1:
            prepare()
        workers = ThreadPoolExecutor(opts.workers, initializer=prepare) if opts.workers != 1 else nullcontext()
        with workers as pool, (opts.out/"predictions.jsonl").open("w") as f:
            results = pool.map(recognize, clips) if pool else map(recognize, clips)
            for row, encoded, decoded in results:
                hypotheses.append(row["hyp"])
                encoder.append(encoded)
                decoder.append(decoded)
                capped += int(row["capped"])
                duration_capped += int(row["duration_capped"])
                print(json.dumps(row, ensure_ascii=False), file=f)
                if len(hypotheses) % 50 == 0:
                    f.flush()
                    print(len(hypotheses), "of", len(clips), "limit", capped, "elapsed",
                          round((sum(encoder)+sum(decoder))/1.e9, 1), flush=True)
    finally:
        for session in sessions:
            session.close()
    result = score(clips, hypotheses)
    elapsed = (sum(encoder)+sum(decoder))/1.e9
    result.update(model=str(opts.model), beam=opts.beam, margin=opts.margin, seconds=elapsed, capped=capped, context=opts.context,
                  aligned=aligned, guard=opts.guard and not aligned, duration_capped=duration_capped, rtf=elapsed/sum(c.seconds for c in clips), encoder_ms=ms(encoder), decoder_ms=ms(decoder),
                  per_split=opts.per_split, segment=opts.segment, review=opts.review, ctc_width=opts.ctc_width, ctc_gap=opts.ctc_gap,
                  lm_weight=opts.lm_weight, lm_bonus=opts.lm_bonus, speech_lm=opts.speech_lm)
    if opts.workers > 1:
        result["concurrent_sessions"] = opts.workers
        result["wall_seconds"] = (perf_counter_ns()-started)/1.e9
    (opts.out/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("lib", "model", "golden", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="Independent sessions for throughput tests")
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--per-split", type=int, default=0)
    parser.add_argument("--segment", type=float, default=0.)
    parser.add_argument("--ctc-width", type=int, choices=range(1, 33), default=0)
    parser.add_argument("--review", choices=("offset", "mandarin", "adaptive", "extended"))
    parser.add_argument("--ctc-gap", type=float, default=0.)
    parser.add_argument("--lm-weight", type=float, default=0.)
    parser.add_argument("--lm-bonus", type=float, default=0.)
    parser.add_argument("--speech-lm", action="store_true")
    parser.add_argument("--beam", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--margin", type=float, default=0.)
    args = parser.parse_args()
    if args.beam > 1 and not args.guard:
        parser.error("Acoustic beam search requires --guard")
    if args.margin and args.beam == 1:
        parser.error("Pruning needs more than one path")
    run(args)

