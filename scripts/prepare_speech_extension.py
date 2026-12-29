#!/usr/bin/env python3
"""Extend speech training with real language switches and monolingual replay.

Usage: python scripts/prepare_speech_extension.py --review reviewAudio \
    --switches matched/matches.jsonl.gz --out extendedSpeech --preflight
       python scripts/prepare_speech_extension.py --review reviewAudio --exclude extendedSpeech \
    --replies screenedTurns.jsonl.gz --holdout 512 --out briefSpeech
       python scripts/prepare_speech_extension.py --review reviewAudio --restore savedBriefSpeech \
    --out recoveredBriefSpeech
Add --books bookSpeech --include briefSpeech to combine screened English crops
with the training part of an existing short-reply panel.
The manifest uses original dataset transcripts, never comparison ASR output.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from speech_training_audio import corrupt, indexed_replies, packed_recordings, permitted, restore_entries
from pack_training_backup import packed_records
from select_verified_switches import inputs
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.unified_batches import read_record, bucket
from songyan_omni.acoustic_channel import MobileChannel


def normalized(s):
    return tuple(tokenize_for_mer(s, lang="cmn", yue_semantic_parity=False))


def select(args):
    with gzip.open(args.switches,"rt") as f:
        approved = {(source,uid):group for source,uid,group,count,err,n,letters in map(json.loads,f)
                    if letters and err <= .12*count and n and count >= 4}
    root, selection, allowed = inputs(args.review, exclude_seen=True)
    with gzip.open(args.review/"references.jsonl.gz","rt") as f:
        known = {normalized(r[3]) for r in map(json.loads,f)}
    groups = defaultdict(list)
    for archive, row in packed_records(root, selection):
        source, uid = key = (row["source"], row["id"])
        if key not in allowed or not permitted(row) or not .7 <= row["duration"] <= 25.:
            continue
        if row.get("review") in ("rejected","filtered_batch") or re.search(r"[<>\[\]{}]",row["text"]):
            continue
        if key in approved:
            band = "course" if source=="ky552/ML2021_ASR_ST" else "switch"
        elif (source.startswith(("fsicoli/common_voice_22_0:", "google/fleurs:"))
              or bucket(row)=="regional_cmn"):
            band = bucket(row)
            if band not in ("cmn", "regional_cmn", "en", "yue"):
                continue
        else:
            continue
        if normalized(row["text"]) in known:
            continue
        groups[band].append((archive,row))
    rng = np.random.default_rng(args.seed)
    print("Available",dict((k,len(v)) for k,v in groups.items()),flush=True)
    picked = []
    seen = set()
    # A lecture corpus can supply thousands of nearly identical technical
    # utterances. Keep more spontaneous switches than lecture phrases.
    for k,limit in (("switch",4000), ("course",1100), ("en",1750),
                    ("yue",1200), ("regional_cmn",600), ("cmn",2200)):
        candidates = groups[k]
        count = 0
        for pos in rng.permutation(len(candidates)):
            archive,row = candidates[pos]
            key = row["source"],row["id"]
            text = normalized(row["text"])
            if key in seen or text in known:
                continue
            seen.add(key)
            known.add(text)
            picked.append((archive,row,k))
            count += 1
            if count >= limit:
                break
    rng.shuffle(picked)
    print("Added",len(picked),dict(Counter(k for _,_,k in picked)),
          "hours",round(sum(r["duration"] for _,r,_ in picked)/3600,3),
          "sources",dict(Counter(r["source"] for _,r,_ in picked)),flush=True)
    return picked


def select_replies(args):
    from select_training_speech import selected_ids

    # Check every crop against its original words and absolute sample range,
    # then reserve whole parents already used for training or evaluation.
    cfg = json.loads((args.review/"training.json").read_text())
    if args.books:
        from prepare_long_aed import training_readers
        parents = list(training_readers(Path(cfg["packed"]).parent, args.books))
        allowed = {(r["source"], r["id"]) for _, [(_, r)] in parents}
    else:
        root, selection, allowed = inputs(args.review, exclude_seen=True)
        parents = packed_recordings(root, selection, selected_ids(Path(cfg["eligible"])))
    known, used = set(), set()
    panels = [args.review, *args.exclude]
    if args.include:
        panels.append(args.include)
    for panel in panels:
        with gzip.open(panel/"references.jsonl.gz", "rt") as f:
            for _, key, _, text in map(json.loads, f):
                known.add(normalized(text))
                if isinstance(key, str):
                    used.add(key)
    groups = defaultdict(list)
    for _, [(archive, row)] in indexed_replies(parents, args.replies, switches=bool(args.books)):
        if (row["source"], row["id"]) not in allowed:
            continue
        text = normalized(row["text"])
        if 1 <= len(text) <= 7:
            groups[len(text)].append((archive, row, text))
    rng = np.random.default_rng(args.seed)
    rows, counts = [], Counter()
    # A complete short answer is scarce, while many longer windows can be
    # extracted from the same parent. Select the shortest eligible turn first.
    for length in sorted(groups):
        rng.shuffle(groups[length])
        for archive, row, text in groups[length]:
            key = row["source"] + "\t" + str(row["id"])
            if key in used or text in known:
                continue
            rows.append((archive, row, bucket(row)))
            used.add(key)
            known.add(text)
            counts[length] += 1
    rng.shuffle(rows)
    print("Distinct replies", len(rows), "by length", dict(counts),
          "languages", dict(Counter(g for _, _, g in rows)), flush=True)
    return rows


def write_panel(args, rows, rooms, out, restored=None):
    start = monotonic()

    def make(batch):
        items = rows[batch*12:batch*12+12]
        waves = [read_record(root, r) for root,r,_ in items]
        return corrupt(waves,rooms,args.seed,batch)

    if args.preflight:
        for j in (0, len(rows)//24, (len(rows)-1)//12):
            waves = make(j)
            print("Prepared",j,len(waves),round(sum(map(len,waves))/16000,2),
                  all(np.isfinite(w).all() for w in waves),flush=True)
        return

    out.mkdir(parents=True)
    sizes = []
    with (out/"original.f32").open("wb") as pcm, gzip.open(out/"references.jsonl.gz","wt") as labels, \
            ThreadPoolExecutor(args.workers) as pool:
        for batch, recordings in enumerate(pool.map(make, range((len(rows)+11)//12))):
            for wave in recordings:
                _, r, group = rows[len(sizes)]
                if not len(wave) or not np.isfinite(wave).all():
                    raise ValueError(f"Invalid training audio at {len(sizes)}")
                wave.astype("<f4",copy=False).tofile(pcm)
                key = r["source"]+"\t"+str(r["id"])
                label = "csw" if group in ("course", "switch") else group
                location = r["turn"] if args.replies or (restored and "replies" in restored) else len(sizes)
                labels.write(json.dumps([location,key,label,r["text"]],ensure_ascii=False)+"\n")
                sizes.append(len(wave))
            if batch % 40 == 0:
                print("Prepared",len(sizes),len(rows),round(monotonic()-start,1),flush=True)
    np.save(out/"sizes.npy",np.asarray(sizes,dtype="<i8"))
    config=dict(seed=args.seed, review=str(args.review),
                records=len(rows), group_sizes=dict(Counter(g for _,_,g in rows)))
    if restored:
        config = dict(restored, review=str(args.review))
    elif args.replies:
        config.update(replies=str(args.replies), exclude=list(map(str,args.exclude)), holdout=args.holdout,
                      split="train" if out == args.out else "validation")
        if args.books:
            config["books"] = str(args.books)
        if args.include and out == args.out:
            config["include"] = str(args.include)
    else:
        config["switches"] = str(args.switches)
    (out/"training.json").write_text(json.dumps(config,indent=2))
    print("Ready",len(sizes),sum(sizes),"seconds",round(monotonic()-start,2),flush=True)


def run(args):
    torch.set_num_threads(1)
    review = json.loads((args.review/"training.json").read_text())
    rooms = MobileChannel.load(Path(review["rooms"]), "train")
    if args.restore:
        saved = json.loads((args.restore/"training.json").read_text())
        if saved.get("split", "train") != "train":
            raise ValueError("Restore the training split")
        with gzip.open(args.restore/"references.jsonl.gz", "rt") as f:
            labels = list(map(json.loads, f))
        if len(labels) != saved["records"]:
            raise ValueError("Incomplete training labels")
        args.seed = saved["seed"]
        # Later conversation packs can live outside the original review split.
        packed = args.extension_index or Path(review["packed"])
        rows = list(restore_entries(packed, labels))
        if args.extension_index:
            saved["packed"] = packed.name
        write_panel(args, rows, rooms, args.out, saved)
        return
    rows = select_replies(args) if args.replies else select(args)
    if not 0 <= args.holdout < len(rows):
        raise ValueError("Need independent speech remaining for training")
    training = rows[args.holdout:]
    if args.include:
        cfg = json.loads((args.include/"training.json").read_text())
        if cfg.get("split") != "train" or "replies" not in cfg:
            raise ValueError("Include only the training partition of a short-reply panel")
        with gzip.open(args.include/"references.jsonl.gz", "rt") as f:
            labels = list(map(json.loads, f))
        training.extend(restore_entries(Path(review["packed"]), labels))
    write_panel(args, training, rooms, args.out)
    if args.holdout:
        write_panel(args, rows[:args.holdout], None, args.out/"validation")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("review","out"):
        p.add_argument("--"+name,type=Path,required=True)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--switches", type=Path)
    choice.add_argument("--replies", type=Path, help="Training turns after transcript isolation")
    choice.add_argument("--restore", type=Path, help="Training manifest and references from a saved extension")
    p.add_argument("--extension-index", type=Path, help="Use the restored training shards for --restore")
    p.add_argument("--exclude", type=Path, nargs="+", default=[])
    p.add_argument("--books", type=Path, help="Select clips from the English training readers")
    p.add_argument("--include", type=Path, help="Also train on an existing reply panel")
    p.add_argument("--holdout", type=int, default=0)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--seed",type=int,default=82787)
    p.add_argument("--preflight",action="store_true")
    options = p.parse_args()
    if options.extension_index and not options.restore:
        p.error("--extension-index requires --restore")
    if not options.replies and (options.exclude or options.holdout or options.books or options.include):
        p.error("--exclude, --holdout, --books and --include apply to --replies")
    run(options)
