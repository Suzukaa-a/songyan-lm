#!/usr/bin/env python3
"""Construct long examples, keeping training references separate from the held-out data.

Usage: python scripts/prepare_long_routes.py --experiment lectureTransfer --aishell readAishell \
    --books approvedBooks --extra checkedPassages --out longRecordings --dev /dev/shm/songyan/zhValidation \
    --data sourceDev --golden public_eval --singapore holdoutSG --fleurs /dev/shm/songyan/fleurs \
    --meeting /dev/shm/songyan/meetingOnly --reserved-evaluations /dev/shm/songyan
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from pack_mandarin_readings import blocked_samples
from profile_conformer_speech import approved_audio
from songyan_omni.eval_isolator import uses_qwen_asr_transcript, is_blacklisted_source
from songyan_omni.unified_batches import bucket
from train_bilingual_transfer import AudioBatches
from train_switch_density import setup


def originals(args):
    cfg = setup(args.experiment)
    batches = AudioBatches(cfg)
    groups = dict(batches.samples)
    for key,root in (("aishell",args.aishell),("extra",args.extra)):
        with (root/"train.jsonl").open() as f:
            groups[key] = [(root,r) for r in map(json.loads,f)]
    groups["books"] = [(args.books,r) for r in approved_audio(args.books) if r["duration"] >= 16.]
    return cfg,batches,groups


def assemble(items, *, low=20., high=32.):
    """Do not cut a word to fit the window, or combine different speakers."""
    block = []
    duration = 0.
    for index, length in items:
        if duration + length > high:
            if duration >= low:
                yield block
            block,duration = [],0.
        if length <= high:
            block.append(index)
            duration += length
    if duration >= low:
        yield block


def groups_for_duration(groups):
    # Natural long utterances stay intact. The course split is a single speaker
    # of very short turns and is deliberately excluded from this experiment.
    for name in ("continuous","switch","read","wild","dialogue","cmn","extra","books"):
        for idx,(_,r) in enumerate(groups[name]):
            if not 12. <= r["duration"] <= 34.:
                continue
            if name == "books":
                task = "en"
            elif name in ("switch","dialogue") or bucket(r)=="csw":
                task = "csw"
            elif bucket(r) != "cmn":
                continue
            else:
                task = {"extra":"ambient","cmn":"ambient"}.get(name,name)
            yield task,name,[idx]
    for name in ("mandarin","aishell","yue","regional_cmn"):
        speakers = defaultdict(list)
        for index,(_,row) in enumerate(groups[name]):
            # For unlabelled Cantonese and regional speakers build a sequence
            # of complete turns from one source, never a single-speaker claim.
            key = row["speaker"] if name in ("mandarin","aishell") else row["source"]
            speakers[key].append(index)
        for indices in speakers.values():
            indices.sort(key=lambda i:groups[name][i][1]["id"])
            items = [(i,groups[name][i][1]["duration"]) for i in indices]
            for part in assemble(items):
                yield name,name,part


def prepare(args):
    cfg,_,groups = originals(args)
    for key in ("speech","wild","passages"):
        setattr(args,key,getattr(cfg,key))
    reserved = blocked_samples(args)
    args.out.mkdir(parents=True,exist_ok=True)
    counts,seconds,excluded = Counter(),Counter(),Counter()
    path = args.out/"proposals.jsonl.gz"
    with gzip.open(path,"wt",compresslevel=3) as dest:
        for key,name,indices in groups_for_duration(groups):
            rows = [groups[name][i][1] for i in indices]
            if any(r.get("val_bucket") or r.get("is_synth") or uses_qwen_asr_transcript(r)
                   or is_blacklisted_source(r["source"]) for r in rows):
                raise ValueError("Unapproved speech in the long training collection")
            sentence = " ".join(r["text"] for r in rows)
            leaked, reason = reserved.is_leaked(sentence)
            if leaked:
                excluded[reason] += 1
                continue
            # Save compact references. Filtering on both machines only exchanges
            # training proposals and the retained row indices, not held-out text.
            print(json.dumps([key,name,indices,sentence],separators=(",",":"),ensure_ascii=False),file=dest)
            counts[key] += 1
            seconds[key] += sum(r["duration"] for r in rows)
    print("Long recordings",dict(counts),"hours",{k:round(v/3600,3) for k,v in seconds.items()},
          "excluded",dict(excluded),"index",path.stat().st_size,flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","aishell","books","extra","out","data","dev","fleurs","singapore","golden",
                "meeting","reserved-evaluations"):
        p.add_argument("--"+key,type=Path,required=True)
    prepare(p.parse_args())
