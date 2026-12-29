#!/usr/bin/env python3
"""Compare whole recordings against fixed cuts without giving the decoders a language or text prompt.

Usage: python scripts/validate_long_english.py --data /dev/shm/songyan/longEnglishHeld \
    --parliament voxLong --model styleRouteM --native nativeCarry --expert durationMobile/english.syen \
    --groups parliament talks --name carry
The TED test groups join utterances from the same talk. Earnings calls use original recordings.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import threading
from time import monotonic

import numpy as np

from eval_mobile_runtime import Session
from songyan_omni.data_utils import tokenize_for_mer
from validate_parliament_speech import examples


def speeches(args, group):
    if group == "parliament":
        for (wave, truth, _, _), _ in examples(args.parliament, low=35.+1/16000., high=300):
            yield wave, truth
        return
    import pyarrow.parquet as pq
    import soundfile as sf

    corpus, label = ("tedlium-long-form", "text") if group == "talks" else ("earnings22", "transcription")
    for path in sorted(args.data.glob(corpus+"_test-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=["audio", label]):
            row = batch.to_pylist()[0]
            with sf.SoundFile(io.BytesIO(row["audio"]["bytes"])) as f:
                if len(f) > 35*f.samplerate:
                    if f.channels > 1:
                        wave = f.read(dtype="float32").mean(1)
                    else:
                        wave = f.read(dtype="float32")
                    if f.samplerate != 16000:
                        from math import gcd
                        from scipy.signal import resample_poly
                        g = gcd(f.samplerate, 16000)
                        wave = resample_poly(wave, 16000//g, f.samplerate//g)
                    yield wave, row[label]
            # Choose the first recording of each shard before running either model.
            if group == "calls":
                break


def partition(wave):
    # Match the central 80 ms frames of the English encoder. Never inspect a transcript.
    total = (len(wave)//160+7)//8
    n = (total+374)//375
    return np.split(wave, [i*total//n*1280 for i in range(1, n)])


def stats(ref, text):
    from rapidfuzz.distance import Levenshtein
    hyp = tokenize_for_mer(text, lang="en")
    ops = Levenshtein.editops(ref, hyp)
    return dict(units=len(ref), edits=len(ops), missing=sum(op.tag == "delete" for op in ops),
                extra=sum(op.tag == "insert" for op in ops))


def native(args, group, items):
    local = threading.local()
    sessions = []

    def open_session():
        s = Session(args.native/"libsongyan_mobile.so", args.model/"keyboard.sym", 1024)
        sessions.append(s)
        s.attach(args.model/"audio.syma")
        s.attach_english(args.expert)
        local.session = s

    def decode(i, mode):
        wave, target = items[i]
        parts = partition(wave) if mode == "cut" else [wave]
        results, used = [], 0
        begin = monotonic()
        for x in parts:
            limit = max(1024, len(x)//960+2)
            if mode == "shared":
                text, stop = local.session.transcribe_recording(x, limit=limit)
            else:
                text, stop, route = local.session.transcribe_routed(x, limit=limit)
                used += int(route)
            if stop:
                raise RuntimeError(f"Truncated {mode} transcript for recording {i}")
            results.append(text)
        elapsed = round(monotonic()-begin, 2)
        info = stats(tokenize_for_mer(target, lang="en"), " ".join(results))
        print("Long English item", group, i, mode, "routed", used, len(parts), "elapsed", elapsed,
              "edits", info["edits"], info["units"], flush=True)
        return dict(**info, routed=used, windows=len(parts), seconds=elapsed)

    rows = [dict(samples=len(x)) for x, _ in items]
    try:
        # Start the longest tasks first. Each worker owns its model state.
        with ThreadPoolExecutor(args.workers, initializer=open_session) as pool:
            order = sorted(range(len(items)), key=lambda j: -len(items[j][0]))
            pending = {pool.submit(decode, i, mode): (i, mode) for i in order for mode in args.mode}
            for job in as_completed(pending):
                i, mode = pending[job]
                rows[i][mode] = job.result()
    finally:
        for s in sessions:
            s.close()
    return rows

def benchmark(args, group, items, transcribe):
    rows = []
    for i, (wave, target) in enumerate(items):
        clips = partition(wave) if args.cut_reference else [wave]
        begin = monotonic()
        output = transcribe(clips, [""]*len(clips))
        info = stats(tokenize_for_mer(target, lang="en"), " ".join(output))
        print("Long English reference", group, i, len(clips), "edits", info["edits"], info["units"],
              "elapsed", round(monotonic()-begin, 2), flush=True)
        rows.append(dict(samples=len(wave), reference=info))
    return rows


def evaluate(args):
    transcribe = None
    if args.reference:
        import torch
        from qwen_asr import Qwen3ASRModel
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        model = Qwen3ASRModel.from_pretrained(
            str(args.reference), dtype=torch.bfloat16, device_map="cuda:0",
            max_inference_batch_size=args.batch, max_new_tokens=512 if args.cut_reference else 8192)

        @torch.inference_mode()
        def transcribe(clips, prompts):
            out = model.transcribe(audio=[(x, 16000) for x in clips], language=None, context=prompts)
            return [x.text for x in out]

    for group in args.groups:
        items = list(speeches(args, group))
        if not items:
            raise ValueError("No recordings for "+group)
        print("Long English group", group, len(items), "durations",
              [round(len(w)/16000, 2) for w, _ in items], flush=True)
        if args.reference:
            rows = benchmark(args, group, items, transcribe)
        else:
            rows = native(args, group, items)
        (args.data/(args.name+"_"+group+".json")).write_text(json.dumps(rows))
        for mode in rows[0].keys()-{"samples"}:
            scores = [r[mode] for r in rows]
            words = sum(r["units"] for r in scores)
            mean = np.mean([r["edits"]/r["units"] for r in scores])
            def micro(field):
                return round(100*sum(r[field] for r in scores)/words, 3)
            print("Long English score", group, args.name, mode, "n", len(rows), "macro", round(100*mean, 3),
                  "micro", micro("edits"), "deleted", micro("missing"), "inserted", micro("extra"),
                  "routed", sum(r.get("routed", 0) for r in scores), "of",
                  sum(r.get("windows", 0) for r in scores), flush=True)
        del items


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--parliament", type=Path)
    p.add_argument("--groups", nargs="+", choices=("parliament", "talks", "calls"), required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--reference", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--expert", type=Path)
    p.add_argument("--mode", nargs="+", choices=("cut", "carry", "shared"), default=("cut", "carry", "shared"))
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--cut-reference", action="store_true")
    p.add_argument("--memory-fraction", type=float, default=.2)
    args = p.parse_args()
    if "parliament" in args.groups and not args.parliament:
        p.error("Specify the VoxPopuli validation directory")
    if args.model and not (args.native and args.expert):
        p.error("Provide the runtime and matching English weights")
    evaluate(args)
