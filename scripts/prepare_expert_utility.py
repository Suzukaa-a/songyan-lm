#!/usr/bin/env python3
"""Measure paired changes in word edits using only approved training utterances.

Usage: python scripts/prepare_expert_utility.py --experiment lectureTransfer --aishell readAishell \
    --books approvedBooks --extra checkedPassages --rows longRecordings/long_route_rows.jsonl.gz \
    --out acousticUtility
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import torch

from audit_expert_value import controlled_route, policies
from prepare_long_routes import originals
from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.expert_utility import speech_summary
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.unified_batches import bucket, read_record
from train_long_routes import LongBatches


# Do not let one lecturer or studio readings dominate the distribution.
SINGLE = dict(regional_cmn=1200, switch=9500, yue=6800, cmn=11400, en=2400, wild=6300,
              continuous=2600, read=2500, course=1200, dialogue=300, mandarin=5500)
LONG = dict(aishell=4000, mandarin=800, yue=800, regional_cmn=200)
BRANCHES = ("local", "no_mix", "full_mix", "no_duration")


def training_data(args):
    cfg, original, groups = originals(args)
    long = LongBatches(args, original, groups)
    rng = Random(args.seed)
    picked = []
    for name, limit in SINGLE.items():
        rows = groups[name]
        for root, r in rng.sample(rows, min(len(rows), limit)):
            picked.append((r["duration"], [(root, r)]))
    for name, limit in LONG.items():
        rows = long.turns[name]
        picked.extend(rng.sample(rows, min(len(rows), limit)))
    # The supplemental recordings are the only natural long turns missing above.
    picked.extend((d, clips) for d, clips in long.turns["ambient"] if clips[0][0] == args.extra)
    counts = Counter()
    for length, clips in picked:
        if any(r.get("val_bucket") or r.get("is_synth") or uses_qwen_asr_transcript(r)
               or is_blacklisted_source(r["source"]) for _, r in clips):
            raise ValueError("Unapproved recording in the routing pool")
        counts[bucket(clips[0][1])] += 1
    print("Paired recordings", len(picked), dict(counts), "hours",
          round(sum(t for t,_ in picked)/3600, 2), flush=True)
    picked.sort(key=lambda pair: pair[0])
    batches = [picked[i:i+args.batch] for i in range(0, len(picked), args.batch)]
    rng.shuffle(batches)
    return cfg, batches


def read(group):
    waves, refs, tags, languages = [], [], [], []
    for _, clips in group:
        parts = [read_record(root, r) for root, r in clips]
        waves.append(parts[0] if len(parts) == 1 else np.concatenate(parts))
        tags.append(bucket(clips[0][1]))
        languages.append(clips[0][1]["lang"])
        text = " ".join(r["text"] for _, r in clips)
        refs.append(tokenize_for_mer(text, lang=languages[-1], yue_semantic_parity=False))
    return waves, refs, tags, languages


@torch.inference_mode()
def compare(draft, state, gate, item):
    waves, refs, tags, languages = item
    counts = []
    features = []
    def capture(x, mask, mixed, duration):
        features.append(speech_summary(gate, x, mask, mixed, duration).cpu().numpy())
        return mixed, duration

    options = policies()
    for name in BRANCHES:
        if name == "no_duration" and np.all(features[0][:, -1] == 0):
            counts.append(counts[0])
            continue
        state["choose"] = capture if name == "local" else options[name]
        logits, sizes, _, _ = acoustic_forward(draft, waves)
        hyps = draft.speech.decode(logits, sizes)
        del logits
        counts.append([distance(ref, tokenize_for_mer(h, lang=lang, yue_semantic_parity=False))
                       for ref, h, lang in zip(refs, hyps, languages, strict=True)])
    return dict(features=features[0], errors=np.asarray(counts, dtype=np.int32).T,
                units=np.asarray(list(map(len, refs))), group=np.asarray(tags))


def run(args):
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.21)
    torch.set_float32_matmul_precision("high")
    cfg, batches = training_data(args)
    if args.limit:
        batches = batches[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    info = dict(**vars(args), paths=BRANCHES, batches=len(batches), single=SINGLE, long=LONG)
    settings = json.dumps(info, default=str, indent=2)
    config = args.out/"config.json"
    if config.exists() and config.read_text() != settings:
        raise ValueError("Reuse the same recordings and encoder for paired measurements")
    config.write_text(settings)
    start = monotonic()
    with controlled_route(cfg) as (draft, state, gate), ThreadPoolExecutor(3) as pool:
        for block in range(0, len(batches), 32):
            target = args.out/f"part_{block:06d}.npz"
            if target.exists():
                continue
            chunk = batches[block:block+32]
            queue = {s:pool.submit(read, chunk[s]) for s in range(min(3, len(chunk)))}
            outputs = []
            for i in range(len(chunk)):
                values = queue.pop(i).result()
                if i+3 < len(chunk):
                    queue[i+3] = pool.submit(read, chunk[i+3])
                outputs.append(compare(draft, state, gate, values))
            joined = {k:np.concatenate([r[k] for r in outputs]) for k in outputs[0]}
            tmp = target.with_suffix(".partial.npz")
            np.savez(tmp, **joined)
            tmp.replace(target)
            diffs = joined["errors"][:, 1:]-joined["errors"][:, :1]
            print("Paired routes", block+len(chunk), "of", len(batches),
                  Counter(joined["group"].tolist()), "changes", (diffs != 0).sum(0).tolist(),
                  "peak", round(torch.cuda.max_memory_allocated()/2**30, 3),
                  "seconds", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment", "aishell", "books", "extra", "rows", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seed", type=int, default=72819)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
