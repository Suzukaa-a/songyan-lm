#!/usr/bin/env python3
"""Update the existing duration branch on long form speech, with the keyboard and the short path fixed.

Usage: python scripts/train_long_routes.py --experiment lectureTransfer --aishell readAishell \
    --books approvedBooks --extra checkedPassages --rows longRecordings/long_route_rows.jsonl.gz \
    --data sourceDev --dev /dev/shm/songyan/zhValidation --fleurs /dev/shm/songyan/fleurs \
    --course-dev /dev/shm/songyan/courseDev --golden public_eval --out longProjection --until 24
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch

from prepare_long_routes import originals
from songyan_omni.depth_training import routed_projections
from songyan_omni.unified_batches import bucket, read_record
from train_bilingual_transfer import optimize
from train_shared_readout import speech_routes


SCHEDULE = ("continuous", "csw", "aishell", "wild", "yue", "ambient", "csw", "read",
            "mandarin", "en", "continuous", "aishell", "wild", "csw", "regional_cmn", "read",
            "ambient", "continuous", "aishell", "yue", "csw", "wild", "mandarin", "en")


class LongBatches:
    def __init__(self, args, original, groups):
        self.samples = original.samples
        self.batch = args.batch
        self.seed = args.seed
        self.turns = defaultdict(list)
        self.hours = Counter()
        with gzip.open(args.rows,"rt") as f:
            for key,name,indices in map(json.loads,f):
                clips = [groups[name][i] for i in indices]
                seconds = sum(r["duration"] for _,r in clips)
                if not 12. <= seconds <= 34.:
                    raise ValueError("The recording list and original training data differ")
                if name in ("aishell","mandarin") and len({r["speaker"] for _,r in clips}) != 1:
                    raise ValueError("A reading contains different speakers")
                self.turns[key].append((seconds,clips))
                self.hours[key] += seconds/3600
        self.batches = []
        if set(self.turns)!=set(SCHEDULE):
            raise ValueError("Missing long speech groups")
        for rows in self.turns.values():
            rows.sort(key=lambda r:r[0])
        print("Long pools",{k:len(v) for k,v in self.turns.items()},"hours",round(sum(self.hours.values()),3),flush=True)

        if getattr(args,"passes",0):
            # Continuous recordings are scarce. Do not draw a small speaker
            # population dozens of times while most of the others go unheard.
            rng = random.Random(self.seed)
            for _ in range(args.passes):
                rows = [r for pool in self.turns.values() for r in pool]
                rng.shuffle(rows)
                rows.sort(key=lambda r:round(r[0]))
                batches = [rows[j:j+self.batch] for j in range(0,len(rows),self.batch)]
                rng.shuffle(batches)
                self.batches.extend(batches)
            args.steps = len(self.batches)
            print("Complete long passes",args.passes,"steps",args.steps,flush=True)

    def select(self,step):
        if self.batches:
            return self.batches[step-1]
        rng = random.Random(self.seed+step)
        rows = self.turns[SCHEDULE[(step-1)%len(SCHEDULE)]]
        # Partition by quantile without creating an undersized tail bucket.
        bins = min(10,len(rows)//self.batch)
        bucket_id = rng.randrange(len(rows))*bins//len(rows)
        start = (bucket_id*len(rows)+bins-1)//bins
        end = ((bucket_id+1)*len(rows)+bins-1)//bins
        return rng.sample(rows[start:end],self.batch)

    def read(self,step):
        selected = self.select(step)
        waves,texts,seen = [],[],Counter()
        for _,clips in selected:
            parts = [read_record(path,row) for path,row in clips]
            waves.append(parts[0] if len(parts)==1 else np.concatenate(parts))
            texts.append(" ".join(row["text"] for _,row in clips))
            seen[bucket(clips[0][1])] += 1
        return waves,texts,seen


def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.225)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    cfg,original,groups = originals(args)
    batches = LongBatches(args,original,groups)
    sequence = ("natural",) if batches.batches else SCHEDULE
    tune(args,cfg,batches,sequence,"duration",start)


def tune(args,cfg,batches,sequence,branch,start):
    args.out.mkdir(parents=True,exist_ok=True)
    config = args.out/"config.json"
    settings = {k:v for k,v in vars(args).items() if k not in ("resume","until","dev","data","golden","fleurs","course_dev")}
    for k in ("base","duration","source","frozen_route","acoustic","pool"):
        settings[k] = getattr(cfg,k)
    settings["sequence"] = list(sequence)
    values = json.dumps(settings,default=str,indent=2)
    if args.resume:
        if json.loads(values)!=json.loads(config.read_text()):
            raise ValueError("Restore the original training configuration")
    else:
        with config.open("x") as f:
            f.write(values)
    for k in ("speech","passages","wild","dev_limit"):
        setattr(args,k,getattr(cfg,k))
    with speech_routes(cfg) as (draft,duration,conversation), ThreadPoolExecutor(4) as workers:
        expert,parent = (duration,cfg.duration) if branch=="duration" else (conversation,cfg.frozen_route[1])
        updates = routed_projections(draft.speech.encoder,expert)
        # Preserve each learned basis and adjust only its contribution to the output.
        for update in updates.updates:
            update.a.requires_grad_(False)
        updates.n = sum(p.numel() for p in updates.parameters() if p.requires_grad)
        args.after = updates.spec["after"]
        args.rank = updates.spec["rank"]
        spec = dict(**updates.spec,encoder_window_mode="full",encoder_lora_active=True,
                    speech_text_ffn_dim=0,transfer=(1,50,.25),parent=str(parent),
                    branch=branch,trained="b",version=1)
        optimize(args,draft,batches,updates,spec,workers,start)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","aishell","books","extra","rows","out","dev","data","golden","fleurs","course-dev"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    for key,default in (("steps",12000),("batch",8),("seed",52431),("warmup",240),("samples",4),
                        ("save-every",1000),("validate-every",1000)):
        p.add_argument("--"+key,type=int,default=default)
    for key,default in (("lr",.00006),("clip-recording",.12),("mask",.2),("risk",.75)):
        p.add_argument("--"+key,type=float,default=default)
    p.add_argument("--beam",type=int,default=0,help="Recompute expected edits within mobile CTC candidates")
    p.add_argument("--beam-temperature",type=float,default=1.35)
    p.add_argument("--passes",type=int,default=0,help="Use complete shuffled passes instead of repeated group draws")
    args = p.parse_args()
    if not args.beam:
        del args.beam, args.beam_temperature
    if not args.passes:
        del args.passes
    run(args)
