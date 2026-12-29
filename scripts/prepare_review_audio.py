#!/usr/bin/env python3
"""Create a training-only paired speech panel for comparing fixed review choices.

Usage: python scripts/prepare_review_audio.py --packed packed/manifest.json --eligible ids.jsonl.gz \
    --turns short.jsonl.gz medium.jsonl.gz --rooms roomBank --out reviewAudio
Run eval_commute_audio.py on the panel to obtain independent hypotheses. Its
decoder reads only the waveform and sizes. Keep labels separate from inference.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from speech_training_audio import corrupt, read, sources
from songyan_omni.acoustic_channel import MobileChannel


def choose(rows, count, seed, excluded=()):
    # Use the same parent split as the acoustic-prefix adaptation. Do not
    # select multiple crops of the same recording to pad the calibration set.
    parents = np.unique([row[2] for row in rows])
    permutation = np.random.default_rng(87259).permutation(parents)
    held = set(permutation[:max(1, len(parents)//50)])
    if excluded:
        by_source = {}
        for _, [(_, item)], parent, _ in rows:
            by_source[item["source"] + "\t" + str(item["id"])] = parent
        for directory in excluded:
            with gzip.open(directory/"references.jsonl.gz", "rt") as source:
                for idx, key, *_ in map(json.loads, source):
                    if isinstance(key, int):
                        if rows[idx][2] != key:
                            raise ValueError("Original recording index changed")
                        held.add(key)
                    elif key in by_source:
                        held.add(by_source[key])
    groups = defaultdict(list)
    for i, (seconds, _, parent, _) in enumerate(rows):
        if parent not in held and seconds <= 12.:
            groups[parent].append(i)
    rng = np.random.default_rng(seed)
    by_language = defaultdict(list)
    for candidates in groups.values():
        index = int(rng.choice(candidates))
        by_language[rows[index][3]].append(index)
    # Include more switching than a uniform utterance draw. Fill any
    # shortfall with Mandarin instead of repeating switch phrases.
    if not count:
        selection = by_language["cmn"]+by_language["csw"]
        rng.shuffle(selection)
        return selection
    switches = min(count//8, len(by_language["csw"]))
    selection = []
    for language, n in (("csw", switches), ("cmn", count-switches)):
        selection.extend(rng.choice(by_language[language], n, replace=False).tolist())
    rng.shuffle(selection)
    return selection


def prepare(args):
    torch.set_num_threads(1)
    examples = sources(args)
    ids = choose(examples, args.count, args.seed, args.exclude)
    languages = Counter(examples[i][3] for i in ids)
    hours = sum(examples[i][0] for i in ids)/3600
    print("Selected", len(ids), "parents", dict(languages), "hours", round(hours, 3), flush=True)
    rooms = MobileChannel.load(args.rooms, "train")

    def batch(k):
        clips = [examples[i][:2] for i in ids[k:k+16]]
        sounds, labels = read(clips)
        return corrupt(sounds, rooms, args.seed, k//16), labels

    if args.preflight:
        for k in (0, 16, ((len(ids)-1)//16)*16):
            waves, labels = batch(k)
            if not all(len(w) and np.isfinite(w).all() and t.strip()
                       for w,t in zip(waves, labels, strict=True)):
                raise ValueError("Invalid waveform or training text")
            print("Preflight", k, len(labels), sum(map(len, waves)), flush=True)
        return

    start = monotonic()
    args.out.mkdir(parents=True)
    sizes = []
    with (args.out/"original.f32").open("wb") as pcm, gzip.open(args.out/"references.jsonl.gz", "wt") as labels, \
            ThreadPoolExecutor(args.workers) as pool:
        for j, (signals, texts) in enumerate(pool.map(batch, range(0, len(ids), 16))):
            for x,t in zip(signals,texts,strict=True):
                i = ids[len(sizes)]
                _, _, parent, lang = examples[i]
                if not len(x) or not np.isfinite(x).all() or not t.strip():
                    raise ValueError(f"Invalid training example {i}")
                x.astype("<f4", copy=False).tofile(pcm)
                sizes.append(len(x))
                labels.write(json.dumps([i,parent,lang,t],ensure_ascii=False)+"\n")
            if j % 24 == 0:
                print("Mixed", len(sizes), "seconds", round(monotonic()-start,1), flush=True)
    np.save(args.out/"sizes.npy", np.asarray(sizes, dtype="<i8"))
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items() if k not in ("turns", "exclude")}
    if args.exclude:
        config["exclude"] = list(map(str, args.exclude))
    config.update(turns=list(map(str, args.turns)), recording_count=len(ids), languages=languages,
                  hours=hours, augmentation_batch=16)
    (args.out/"training.json").write_text(json.dumps(config,indent=2))
    print("Ready", len(sizes), "samples", sum(sizes), "seconds", round(monotonic()-start,1),flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    for name in ("packed", "eligible", "rooms", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--turns", type=Path, nargs="+", required=True)
    p.add_argument("--count", type=int, default=6144, help="Use 0 for every remaining eligible parent")
    p.add_argument("--exclude", type=Path, nargs="+", default=[], help="Omit whole recordings from earlier training panels")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=81929)
    p.add_argument("--preflight", action="store_true")
    prepare(p.parse_args())
