#!/usr/bin/env python3
"""Estimate the fraction of embedded English from an unchanged 20-layer acoustic prefix.

Usage: python scripts/train_switch_density.py --experiment lectureTransfer --extra checkedPassages \
    --out densityGate --preflight
"""
from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from pack_course_speech import COURSE
from songyan_omni.english_gate import prefix_features
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.speech_mode import TemporalSpeechMode, switch_density
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import bucket, read_record
from train_bilingual_transfer import AudioBatches, held_samples
from train_compact_conformer import snapshot
from train_shared_readout import fixed_speech


def setup(experiment):
    cfg = json.loads((experiment/"config.json").read_text())
    for key in ("base","pool","acoustic","source","duration","speech","wild","passages","articles",
                "selected","switch_additions"):
        if cfg.get(key):
            cfg[key] = Path(cfg[key])
    for key in ("frozen_route","supplements"):
        cfg[key] = list(map(Path,cfg[key]))
    return Namespace(**cfg)


class Pool:
    def __init__(self, args, original):
        self.samples = defaultdict(list)
        self.batch = args.batch
        self.seed = args.seed
        self.plan = ("dense","brief","cmn","dense","en","brief","yue","cmn","dense","regional_cmn",
                     "dense","brief","en","cmn","yue","dense","brief","cmn","dense","en")
        for rows in original.samples.values():
            for root, r in rows:
                if r["source"] != COURSE:
                    self.add(root, r)
        for root in args.extra:
            with (root/"train.jsonl").open() as f:
                for r in map(json.loads, f):
                    self.add(root, r)
        for rows in self.samples.values():
            rows.sort(key=lambda r:r[1]["duration"])
        print("Training only, no lecture speaker", {k:len(v) for k,v in self.samples.items()}, flush=True)

    def add(self, root, r):
        if (r.get("is_synth") or r.get("val_bucket") or r["source"] == COURSE or
                is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r)):
            raise ValueError("Expected non-lecture training speech with independent labels")
        label = switch_density(r["text"])
        name = ("dense","brief","cmn","en")[label]
        if label == 2 and bucket(r) in ("yue","regional_cmn"):
            name = bucket(r)
        self.samples[name].append((root, r, label))

    def draw(self, step):
        rng = random.Random(self.seed + step)
        items = self.samples[self.plan[(step-1) % len(self.plan)]]
        width = max(self.batch, (len(items)+19)//20)
        i = rng.randrange(len(items))//width*width
        if len(items)-i < self.batch:
            i = len(items)-self.batch
        rows = rng.sample(items[i:i+width], self.batch)
        return ([read_record(path, row) for path,row,_ in rows], [label for _,_,label in rows],
                Counter(bucket(row) for _,row,_ in rows))


@torch.no_grad()
def decisions(draft, gate, cases):
    table = defaultdict(list)
    for i in range(0,len(cases),32):
        part = cases[i:i+32]
        logits = gate(*prefix_features(draft.speech,[r[0] for r in part],gate.depth))
        for (_,text,_,key), p in zip(part,logits.softmax(-1).tolist(),strict=True):
            table[key].append([switch_density(text), *p])
    return {k:np.array(v) for k,v in table.items()}


def inspect(result, experiment, step, threshold):
    base = np.load(experiment/"dev_000000.npz")
    proposed = np.load(experiment/f"dev_{step:06d}.npz")
    print("Gate rows: group, size, dense labels, selected, dense precision, change on selected labels"
          ", change with acoustic routing, change without routing", flush=True)
    for key,values in sorted(result.items()):
        dense = values[:,0] == 0
        use = values[:,1] >= threshold
        delta = proposed[key]-base[key]
        print("Gated",key,len(use),dense.sum(),use.sum(),
              round(float((dense & use).sum()/max(1,use.sum())),3),
              *[round(float((delta*w).mean()),4) for w in (dense,use,1.)],flush=True)


def main(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.11)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    cfg = setup(args.experiment)
    original = AudioBatches(cfg)
    pool = Pool(args, original)
    device = torch.device("cuda")
    gate = TemporalSpeechMode(depth=20,hidden=128).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr,weight_decay=.02,fused=True)
    plan = dict(lr=args.lr,steps=args.steps,threshold=args.threshold,groups=list(pool.plan))
    spec = dict(**gate.spec,version=1,encoder_window_mode="full",encoder_lora_active=False,
                speech_text_ffn_dim=0,teacher="paired_text",parent=str(args.experiment))
    first = 0
    if not args.preflight:
        args.out.mkdir(parents=True,exist_ok=True)
        config = args.out/"config.json"
        info = dict(**plan,spec=spec,batch=args.batch,seed=args.seed,extra=[str(p) for p in args.extra])
        if args.resume:
            saved = torch.load(args.resume,map_location="cpu",weights_only=True)
            if json.loads(config.read_text()) != info or saved["spec"]!=spec or saved["schedule"]!=plan:
                raise ValueError("Use the original density training setup")
            gate.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            torch.cuda.set_rng_state(saved["gpu_rng"])
            first = saved["step"]
            print("Restored",first,len(opt.state),"Adam moments",flush=True)
        else:
            with config.open("x") as f:
                json.dump(info,f,indent=2)
    last = 20 if args.preflight else args.until or args.steps
    start = monotonic()
    counts, labels = Counter(), Counter()
    with fixed_speech(cfg) as draft, ThreadPoolExecutor(3) as workers:
        print("Prefix",gate.spec,"params",sum(p.numel() for p in gate.parameters()),
              "free",torch.cuda.mem_get_info(),flush=True)
        jobs = {i:workers.submit(pool.draw,i) for i in range(first+1,min(last,first+3)+1)}
        for step in range(first+1,last+1):
            waves,y,seen = jobs.pop(step).result()
            counts.update(seen)
            labels.update(y)
            if step+3<=last:
                jobs[step+3] = workers.submit(pool.draw,step+3)
            opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step,args.steps,80,.1)
            opt.zero_grad(set_to_none=True)
            features = prefix_features(draft.speech,waves,gate.depth)
            logits = gate(*features)
            loss = F.cross_entropy(logits,torch.tensor(y,device=device),label_smoothing=.025)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step in (1,20,last) or step%250==0:
                print("Density",step,round(loss.item(),4),"peak",round(torch.cuda.max_memory_allocated()/2**30,3),
                      "draws",dict(counts),"labels",dict(labels),"elapsed",round(monotonic()-start,1),flush=True)
            if not args.preflight and (step%args.save_every==0 or step==last):
                snapshot(args,step,gate,opt,spec,plan)
        if last == args.steps and not args.preflight:
            for name in ("fleurs","dev","course_dev","data","golden"):
                setattr(cfg,name,getattr(args,name))
            result = decisions(draft,gate,held_samples(cfg,original))
            np.savez(args.out/"density_dev.npz",**result)
            inspect(result,args.experiment,args.compare,args.threshold)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("experiment","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--extra",nargs="*",type=Path,default=[])
    for key in ("dev","fleurs","course-dev","data","golden","resume"):
        parser.add_argument("--"+key,type=Path)
    for key,default in (("steps",2500),("batch",24),("seed",94621),("save-every",500),("compare",5000)):
        parser.add_argument("--"+key,type=int,default=default)
    parser.add_argument("--until",type=int)
    parser.add_argument("--lr",type=float,default=.0012)
    parser.add_argument("--threshold",type=float,default=.6)
    parser.add_argument("--preflight",action="store_true")
    main(parser.parse_args())
