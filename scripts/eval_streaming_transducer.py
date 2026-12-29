#!/usr/bin/env python3
"""Measure a streaming transducer on complete recordings without endpoint cuts or hotwords.

Usage: PYTHONPATH=src python scripts/eval_streaming_transducer.py --model DIR --chunk 1920 \
   --golden DIR --out DIR
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from songyan_omni.golden import load_clips, score


def transcribe(recognizer, waves, chunk_ms):
    # At end-of-input flush the remainder of the last chunk, including right context.
    streams = []
    for wav in waves:
        s = recognizer.create_stream()
        s.accept_waveform(16000, wav)
        s.accept_waveform(16000, np.zeros((chunk_ms + 500) * 16, dtype=np.float32))
        s.input_finished()
        streams.append(s)
    while ready := [s for s in streams if recognizer.is_ready(s)]:
        recognizer.decode_streams(ready)
    return [recognizer.get_result(s).strip() for s in streams]


def main():
    ap = argparse.ArgumentParser()
    for name in ("model", "golden", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--chunk", type=int, default=1920)
    ap.add_argument("--per-split", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    o = ap.parse_args()
    import sherpa_onnx

    files = {name: str(o.model/f"{name}-{o.chunk}ms.onnx") for name in ("encoder", "decoder", "joiner")}
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(o.model/"tokens.txt"), **files, num_threads=o.threads, model_type="zipformer2",
        enable_endpoint_detection=False, decoding_method="greedy_search")
    clips = load_clips(o.golden, per_split=o.per_split)
    start = monotonic()
    o.out.mkdir(parents=True, exist_ok=True)
    hyps = []
    with (o.out/"predictions.jsonl").open("w") as f:
        for offset in range(0, len(clips), o.batch):
            items = clips[offset:offset+o.batch]
            texts = transcribe(recognizer, [c.load() for c in items], o.chunk)
            for c, hyp in zip(items, texts, strict=True):
                print(json.dumps(dict(split=c.split, id=c.uid, hyp=hyp), ensure_ascii=False), file=f)
            hyps.extend(texts)
            f.flush()
            print(len(hyps), "of", len(clips), round(monotonic()-start, 2), flush=True)
    result = score(clips, hyps)
    result.update(model=str(o.model), per_split=o.per_split, chunk_ms=o.chunk, threads=o.threads,
                  seconds=monotonic()-start, sherpa=sherpa_onnx.__version__, batch=o.batch)
    (o.out/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["clean7_mer_pct"])


if __name__ == "__main__":
    main()
