#!/usr/bin/env python3
"""Select spontaneous word sequences and monolingual controls for the existing routed expert.

Usage: python scripts/prepare_dialogue_routes.py --experiment lectureTransfer --extra checkedPassages \
    --turns realDialogue --scores lectureReliability passageReliability dialogueReliability \
    --out dialoguePlan --data sourceDev --golden public_eval --dev /dev/shm/songyan/zhValidation \
    --fleurs /dev/shm/songyan/fleurs --singapore holdoutSG --meeting /dev/shm/songyan/meetingOnly \
    --reserved-evaluations /dev/shm/songyan
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from pack_mandarin_readings import blocked_samples
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.eval_isolator import is_blacklisted_source, normalize_for_isolation, uses_qwen_asr_transcript
from songyan_omni.unified_batches import bucket
from train_bilingual_transfer import AudioBatches
from train_switch_density import setup


def training_rows(args):
    cfg = setup(args.experiment)
    groups = dict(AudioBatches(cfg).samples)
    for key in ("extra", "turns"):
        root = getattr(args,key)
        with (root/"train.jsonl").open() as rows:
            groups[key] = [(root,r) for r in map(json.loads,rows)]
    return cfg,groups


def longest_run(text):
    run = longest = 0
    for word in tokenize_for_mer(text):
        run = run+1 if re.search("[a-z]",word) else 0
        longest = max(run,longest)
    return longest


def stratum(name, r, scores):
    n, edits, _, _, english, missed, _, _, nll, accuracy = scores
    if n < 3 or not 0.65 <= r["duration"] <= 32.:
        return
    # The independent AED receives a reference prefix. Use it for gross mismatch
    # detection, never to replace a rare word merely because CTC missed it.
    if (accuracy < .67 or nll > 1.55) and edits > .26*n:
        return
    lang = bucket(r)
    if lang == "csw":
        if not 0 < english < n or (missed == english and accuracy < .78):
            return
        if name == "course":
            return "lecture"
        size = longest_run(r["text"])
        if size:
            return "phrase" if size >= 2 else "word"
    elif lang in ("cmn","regional_cmn","yue","en"):
        return lang


def prepare(args):
    cfg,groups = training_rows(args)
    for k in ("speech","passages","wild"):
        setattr(args,k,getattr(cfg,k))
    protect = blocked_samples(args)
    scores = {}
    for root in args.scores:
        with gzip.open(root/"scores.jsonl.gz","rt") as f:
            for _,source,uid,values in map(json.loads,f):
                scores[source,uid] = values
    seen = set()
    counts,seconds,longer,drop = Counter(),Counter(),Counter(),Counter()
    args.out.mkdir(parents=True,exist_ok=True)
    index = args.out/"proposals.jsonl.gz"
    with gzip.open(index,"wt",compresslevel=3) as out:
        for name,rows in groups.items():
            for i,(_,r) in enumerate(rows):
                if (r.get("val_bucket") or r.get("is_synth") or uses_qwen_asr_transcript(r)
                        or is_blacklisted_source(r["source"])):
                    raise ValueError("Expected reviewed public training examples")
                key = stratum(name,r,scores[r["source"],r["id"]])
                if not key:
                    drop["coverage"] += 1
                    continue
                text = r["text"]
                if protect.is_leaked(text, r["source"], r["member"])[0]:
                    drop["reserved"] += 1
                    continue
                identity = normalize_for_isolation(text)
                if identity in seen:
                    drop["repeat"] += 1
                    continue
                seen.add(identity)
                counts[key] += 1
                if key=="phrase" and longest_run(text)>=4:
                    longer[name] += 1
                seconds[key] += r["duration"]
                print(json.dumps([key,name,i,text],separators=(",",":"),ensure_ascii=False),file=out)
    print("Candidates",dict(counts),"longer",dict(longer),"excluded",dict(drop),
          "hours",round(sum(seconds.values())/3600,3),"bytes",index.stat().st_size,flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","extra","turns","out","data","golden","dev","fleurs","singapore","meeting",
                "reserved-evaluations"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--scores",type=Path,nargs="+",required=True)
    prepare(p.parse_args())
