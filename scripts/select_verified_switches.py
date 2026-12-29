#!/usr/bin/env python3
"""Screen mixed-language training recordings without replacing their transcripts.

Usage: python scripts/select_verified_switches.py --review reviewAudio \
    --reference official/1.7B --out verifiedSpeech --preflight
Only the recording IDs and agreement counts are saved. The comparison model
never supplies a training token. Keep the fixed review split out of training.
"""
from argparse import ArgumentParser, Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from calibrate_mandarin_reader import permitted
from pack_encoder_frames import sources
from pack_training_backup import packed_records
from select_training_speech import selected_ids
from songyan_omni.data_utils import tokenize_for_mer, _levenshtein
from songyan_omni.unified_batches import read_record, bucket


def inputs(review, *, exclude_seen=False):
    cfg = json.loads((review/"training.json").read_text())
    paths = Namespace(packed=Path(cfg["packed"]), eligible=Path(cfg["eligible"]),
                      turns=list(map(Path, cfg["turns"])))
    # The source ID survives any number of crops from the same recording.
    rows = sources(paths)
    with gzip.open(review/"references.jsonl.gz", "rt") as f:
        labels = list(map(json.loads, f))
    reserved = set()
    for idx, parent, *_ in (labels if exclude_seen else labels[:len(labels)//10]):
        _, [(_, row)], group, _ = rows[idx]
        if group != parent:
            raise ValueError("Changed parent order in the training archive")
        reserved.add((row["source"], row["id"]))
    del rows
    allowed = selected_ids(paths.eligible) - reserved
    selection = json.loads(paths.packed.read_text())
    return paths.packed.parent, selection, allowed


def latin(words):
    return [w for w in words if re.search("[a-z]",w)]


def classify(text):
    words = tokenize_for_mer(text, lang="cmn")
    switches = latin(words)
    if not switches or sum(bool(re.search(r"[\u3400-\u9fff]", w)) for w in words) < 2:
        return None
    if not any(len(w) > 1 for w in switches) and len(switches) < 2:
        return None
    return "dense" if len(switches) >= 2 else "single"


def training_candidates(review):
    root, selection, allowed = inputs(review)
    seen = set()
    items = []
    for archive, row in packed_records(root, selection):
        tag = row["source"], row["id"]
        if tag not in allowed or tag in seen or not permitted(row):
            continue
        if row.get("review") in ("rejected", "filtered_batch") or not .7 <= row["duration"] <= 29.5:
            continue
        if bucket(row) not in ("cmn", "regional_cmn", "csw") or re.search(r"[<>\[\]{}]", row["text"]):
            continue
        lang = classify(row["text"])
        if not lang:
            continue
        seen.add(tag)
        items.append((archive, row, lang))
    return sorted(items, key=lambda item:(item[1]["duration"],item[1]["source"],item[1]["id"]))


def agreement(text, transcript):
    ref, hyp = [tokenize_for_mer(s, lang="cmn") for s in (text, transcript)]
    errors = _levenshtein(ref, hyp)
    a, b = latin(ref), latin(hyp)
    # Allow e.g. a spoken initialism or a word split without changing letters.
    en_matches = "".join(a) == "".join(b)
    return len(ref), errors, len(a), en_matches


def run(args):
    torch.set_num_threads(1)
    start = monotonic()
    items = training_candidates(args.review)
    print("Switch training", len(items), "seconds", round(sum(row["duration"] for _,row,_ in items)),
          "density", dict(Counter(k for _,_,k in items)),
          "sources", dict(Counter(r["source"] for _,r,_ in items)), flush=True)
    if args.preflight:
        indices = np.linspace(0,len(items)-1,2*args.batch,dtype=int)
        items = [items[i] for i in indices]
    else:
        args.out.mkdir(parents=True,exist_ok=True)

    from eval_unified_asr import official_reference
    run_asr = official_reference(str(args.reference),args.batch)
    kept = Counter()
    totals = Counter()
    order = np.random.default_rng(53717).permutation((len(items)+args.batch-1)//args.batch)
    with ThreadPoolExecutor(max_workers=3) as pool, torch.inference_mode():
        for j, batch in enumerate(order):
            rows = items[batch*args.batch:(batch+1)*args.batch]
            path = args.out/f"match_{batch:05d}.json"
            if not args.preflight and path.exists():
                choices = json.loads(path.read_text())
                if [(v[0],v[1]) for v in choices] != [(r["source"], r["id"]) for _,r,_ in rows]:
                    raise ValueError("Training selection changed")
            else:
                wavs = list(pool.map(lambda pair: read_record(*pair[:2]), rows))
                transcripts = run_asr(wavs, [""]*len(wavs))
                choices = [[r["source"], r["id"], group, *agreement(r["text"], t)]
                           for (_,r,group),t in zip(rows,transcripts,strict=True)]
                if not args.preflight:
                    tmp = path.with_suffix(".partial")
                    tmp.write_text(json.dumps(choices, separators=(",",":")))
                    tmp.replace(path)
            for source, _, group, count, errors, words, matches in choices:
                totals[group] += 1
                if matches and errors <= .12*count:
                    kept[group] += 1
            if args.preflight or j % 10 == 0 or j == len(order)-1:
                print("Compared", j+1, len(order), dict(totals), "matched", dict(kept),
                      "peak GiB", round(torch.cuda.max_memory_allocated()/2**30,2),
                      "seconds", round(monotonic()-start,1),flush=True)
    if not args.preflight:
        target = args.out/"matches.jsonl.gz"
        with gzip.open(target.with_suffix(".partial"),"wt") as dst:
            for i in range(len(order)):
                for line in json.loads((args.out/f"match_{i:05d}.json").read_text()):
                    dst.write(json.dumps(line,separators=(",",":"))+"\n")
        target.with_suffix(".partial").replace(target)
        print("Saved", target, target.stat().st_size,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("review","reference","out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--preflight",action="store_true")
    run(p.parse_args())
