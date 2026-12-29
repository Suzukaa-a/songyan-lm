"""Audit compact turns from the isolated speech corpus using a free audio-only decode.

Usage: python scripts/select_spoken_turns.py --packed shards.json --eligible eligible.jsonl.gz \
  --turns candidates.jsonl.gz --teacher FireRedASR2-AED --out selected.jsonl.gz --minimum 8 --maximum 10
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import gzip
import json

import numpy as np
import torch

from songyan_omni.data_utils import tokenize_for_mer
from analyze_unified_csw import align
from select_training_speech import selected_ids
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.mandarin import caption_units
from songyan_omni.unified_batches import bucket, read_record
from train_mandarin_reader import indexed_replies, packed_recordings


def consistent(text, attention, ctc):
    # Agreement on the transcript is useful for screening, never for
    # substituting either head's predictions as new training targets.
    words = tokenize_for_mer(text, lang="cmn")
    if not words or words != tokenize_for_mer(attention, lang="cmn"):
        return False
    spikes = tokenize_for_mer(ctc, lang="cmn")
    # One substitution could change the entire meaning of a short answer.
    if len(words) <= 3:
        return words == spikes
    positions, extra, edits = align(words, spikes)
    return not extra and None not in positions and edits <= 1


@torch.inference_mode()
def run(args):
    clock = monotonic()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.23)
    data = packed_recordings(args.packed.parent, json.loads(args.packed.read_text()), selected_ids(args.eligible))
    items = []
    parents = {(r['source'], r['id']): r.get('turn', r.get('span', (0,)))[0]
               for _, clips in data for _, r in clips}
    for _, [(root, row)] in indexed_replies(data, args.turns):
        units = len(caption_units(row["text"])[0])
        if args.minimum <= units <= args.maximum:
            items.append((root, row))
    items.sort(key=lambda r: r[1]["duration"])
    print("Utterances", len(items), "groups", Counter(bucket(r) for _, r in items),
          "hours", round(sum(r["duration"] for _, r in items)/3600, 3), flush=True)
    teacher = AedGuide(args.teacher, torch.device("cuda"))
    teacher.engine.config.beam_size = 2
    selected = set()
    observed = Counter()
    def waveform(pair):
        return read_record(*pair)
    with ThreadPoolExecutor(4) as pool:
        for begin in range(0, len(items), args.batch):
            part = items[begin:begin+args.batch]
            audio = list(pool.map(waveform, part))
            ids = list(map(str, range(len(part))))
            signals = [(16000, np.clip(w*32768, -32768, 32767).astype(np.int16)) for w in audio]
            heard = {s["uttid"]: s["text"] for s in teacher.engine.transcribe(ids, signals)}
            spikes = teacher.transcribe_ctc(audio, None)
            for (_, row), uid, trace in zip(part, ids, spikes, strict=True):
                agreement = consistent(row["text"], heard[uid], trace)
                observed[bucket(row), agreement] += 1
                if agreement:
                    key = row["source"], row["id"]
                    a, b = row["turn"]
                    selected.add((*key, a-parents[key], b-parents[key]))
            if begin % (args.batch*32) == 0 or begin+len(part) == len(items):
                print("Scored", begin+len(part), len(items), "selected", len(selected),
                      "time", round(monotonic()-clock, 2), "peak",
                      round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    temp = args.out.with_suffix(".pending")
    count = 0
    with gzip.open(args.turns, "rt") as source, gzip.open(temp, "wt") as target:
        for row in map(json.loads, source):
            if (row["source"], row["id"], row["start"], row["end"]) in selected:
                target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
                count += 1
    if count != len(selected) or not count:
        raise ValueError("Match accepted turns to their original segments")
    temp.replace(args.out)
    print("Accepted", count, dict(observed), "size", args.out.stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("packed", "eligible", "turns", "teacher", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--minimum", type=int, default=8)
    p.add_argument("--maximum", type=int, default=10)
    p.add_argument("--batch", type=int, default=48)
    run(p.parse_args())
