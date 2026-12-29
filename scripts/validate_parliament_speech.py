#!/usr/bin/env python3
"""Score uncut VoxPopuli en validation speeches without prompting the recognizers.

Usage: python scripts/validate_parliament_speech.py --data /dev/shm/songyan/parliament \
    --model styleRouteM --native nativePaired --review adaptive --name style
Use --reference DIR for the official recognizer. Use --expert FILE --phrases FILE for routed audio.
Select --split test for the speaker-disjoint test set. Keep only numeric results on the evaluation machine.
"""
from argparse import ArgumentParser
from collections import Counter
import io
import json
from pathlib import Path
from time import monotonic

from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.ctc_choices import distance
from validate_fleurs import summarize


def examples(root, low=15, high=35, *, split="validation"):
    import pyarrow.parquet as pq
    import soundfile as sf

    path = root / f"{split}-00000-of-00001.parquet"
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for r in batch.to_pylist():
            with sf.SoundFile(io.BytesIO(r["audio"]["bytes"])) as f:
                if f.samplerate != 16000 or f.channels != 1:
                    raise ValueError("Unexpected parliamentary recording format")
                if low*16000 <= len(f) <= high*16000:
                    yield (f.read(dtype="float32"), r["normalized_text"], "en", "parliament"), r["speaker_id"]


def report(rows, key):
    for label, cond in [("15-22", lambda t: t < 22*16000), ("22-35", lambda t: t >= 22*16000),
                        ("15-35", lambda t: True)]:
        items = [r for r in rows if cond(r["samples"])]
        if items:
            micro = sum(r[key]*r["count"] for r in items)/sum(r["count"] for r in items)
            print("Parliament", label, key, summarize(items, key), "micro", round(micro, 3), flush=True)


def evaluate(args):
    items = sorted(examples(args.data,split=args.split), key=lambda v: -len(v[0][0]))
    cases = [row for row, _ in items]
    print("Parliament clips", len(cases), Counter(len(x[0]) >= 22*16000 for x in cases), flush=True)
    started = monotonic()
    if args.reference:
        import torch
        from validate_spontaneous_switches import reference
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        results = reference(args.reference, cases, args.batch, official=True)
    elif args.expert:
        from validate_mobile_branches import recognize
        results = recognize(args, cases)
    else:
        from compare_acoustic_paths import native_texts
        _, results = native_texts(args, args.model.resolve(), cases, review=args.review)
    rows = []
    for ((wave, text, _, _), speaker), guess in zip(items, results, strict=True):
        target = tokenize_for_mer(text, lang="en")
        if not target:
            continue
        edits = distance(target, tokenize_for_mer(guess, lang="en"))
        rows.append(dict(samples=len(wave), count=len(target), uid=speaker, mer=100*edits/len(target)))
    (args.data/(args.name+".json")).write_text(json.dumps(rows))
    report(rows, "mer")
    print("Parliament seconds", round(monotonic()-started, 1))


def compare(paths):
    rows, base = (json.loads(p.read_text()) for p in paths)
    for a, b in zip(rows, base, strict=True):
        if any(a[k] != b[k] for k in ("uid", "samples", "count")):
            raise ValueError("Unmatched recordings")
        a["delta"] = a["mer"] - b["mer"]
    report(rows, "delta")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--compare", type=Path, nargs=2)
    p.add_argument("--native", type=Path)
    p.add_argument("--expert", type=Path)
    p.add_argument("--phrases", type=Path)
    p.add_argument("--split", choices=("validation","test"), default="validation")
    p.add_argument("--name")
    p.add_argument("--review", choices=["adaptive", "extended"], default="adaptive")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--memory-fraction", type=float, default=.10)
    p.set_defaults(ctc_width=12, lm_weight=.1, lm_bonus=8., speech_lm=False, ctc_gap=2.)
    args = p.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        if not args.name or (args.model and not args.native):
            p.error("Specify a run name and a native runtime for each mobile model")
        evaluate(args)
