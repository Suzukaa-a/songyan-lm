#!/usr/bin/env python3
"""Train the existing conversation expert with intact bilingual turns, keeping its router fixed.

Usage: python scripts/train_dialogue_routes.py --experiment lectureTransfer --extra checkedPassages \
    --turns realDialogue --rows dialoguePlan/dialogue_rows.jsonl.gz --out spokenPhrases --data sourceDev \
    --golden public_eval --dev /dev/shm/songyan/zhValidation --fleurs /dev/shm/songyan/fleurs \
    --course-dev /dev/shm/songyan/courseDev --until 20
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import monotonic

import torch

from prepare_dialogue_routes import training_rows
from songyan_omni.unified_batches import bucket
from train_bilingual_transfer import AudioBatches
from train_long_routes import tune


SCHEDULE = ("phrase","cmn","word","en","regional_cmn","cmn","phrase","yue","word","en",
            "cmn","word","phrase","cmn","lecture","yue","en","word","cmn","phrase")


class ConversationBatches(AudioBatches):
    def __init__(self,args,groups):
        self.seed = args.seed
        self.batch = args.batch
        self.sequence = SCHEDULE
        self.samples = defaultdict(list)
        hours = Counter()
        with gzip.open(args.rows,"rt") as src:
            for key,name,i in map(json.loads,src):
                pair = groups[name][i]
                row = pair[1]
                lang = "csw" if key in ("word","phrase","lecture") else key
                if bucket(row) != lang:
                    raise ValueError("The dialogue plan and original recordings differ")
                self.samples[key].append(pair)
                hours[key] += row["duration"]/3600
        if set(self.samples)!=set(SCHEDULE) or min(map(len,self.samples.values()))<self.batch:
            raise ValueError("Not enough examples in a conversation group")
        for pool in self.samples.values():
            pool.sort(key=lambda pair:pair[1]["duration"])
        print("Shared route training",{k:len(v) for k,v in self.samples.items()},
              "hours",{k:round(v,3) for k,v in hours.items()},flush=True)


def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.235)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    cfg,groups = training_rows(args)
    batches = ConversationBatches(args,groups)
    tune(args,cfg,batches,SCHEDULE,"conversation",start)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","turns","extra","rows","out","dev","data","golden","fleurs","course-dev"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    for key,default in (("steps",8000),("batch",12),("seed",70411),("warmup",240),("samples",4),
                        ("save-every",1000),("validate-every",1000)):
        p.add_argument("--"+key,type=int,default=default)
    for key,default in (("lr",.000055),("clip-recording",.12),("mask",.2),("risk",.75)):
        p.add_argument("--"+key,type=float,default=default)
    run(p.parse_args())
