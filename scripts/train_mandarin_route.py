#!/usr/bin/env python3
"""Choose a speech reader from the first ten shared acoustic layers.

Usage: python scripts/train_mandarin_route.py --experiment lectureTransfer --out readingGate --preflight
       python scripts/train_mandarin_route.py --experiment lectureTransfer --out readingGate --steps 2400
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from calibrate_mandarin_reader import permitted
from songyan_omni.english_gate import prefix_features
from songyan_omni.speech_mode import TemporalSpeechMode
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import bucket, read_record
from train_bilingual_transfer import AudioBatches
from train_compact_conformer import snapshot
from train_shared_readout import fixed_speech
from train_switch_density import setup


# These labels describe delivery style and dialect, never which decoder
# got a given training example right. Both transcript generators stay frozen.
BANDS = ("read","conversation","dialect","switch")
CONDITIONS = ("clean", "room", "ambient", "speech")
PATTERN = ("voice","passage","regional_cmn","switch","article","wild","yue","en",
           "thchs","wild","voice","switch","passage","regional_cmn","article","web")


class Recordings:
    pattern = PATTERN
    channel = None
    interference = False

    def __init__(self,cfg,args):
        groups = defaultdict(list)
        self.seed,self.batch = args.seed,args.batch
        from select_training_speech import selected_ids
        approved = selected_ids(args.eligible) if args.eligible else None
        for name,items in AudioBatches(cfg).samples.items():
            for root,r in items:
                if approved is not None and (r["source"],r["id"]) not in approved:
                    continue
                if not permitted(r) or not 1.<=r["duration"]<=34.:
                    continue
                lang = bucket(r)
                if lang in ("yue","regional_cmn"):
                    choice,group = lang,2
                elif lang in ("en","csw"):
                    choice,group = "en" if lang=="en" else "switch",3
                elif name=="read":
                    choice,group = "article",0
                elif name=="mandarin":
                    choice,group = "thchs",0
                elif name=="cmn" and r["source"].startswith("fsicoli/common_voice"):
                    choice,group = "voice",0
                elif name in ("wild","continuous","cmn"):
                    choice,group = {"wild":"wild","continuous":"passage","cmn":"web"}[name],1
                else:
                    continue
                groups[choice].append((root,r,group))
        self.groups = groups
        print("Acoustic style training",{k:len(v) for k,v in groups.items()},flush=True)
        for rows in groups.values():
            rows.sort(key=lambda x:x[1]["duration"])

    def draw(self,step):
        rng = random.Random(self.seed+step)
        name = self.pattern[(step-1)%len(self.pattern)]
        group = self.groups[name]
        bins = min(16,len(group)//self.batch)
        pos = rng.randrange(bins)
        rows = rng.sample(group[len(group)*pos//bins:len(group)*(pos+1)//bins],self.batch)
        waves = [read_record(root,r) for root,r,_ in rows]
        counts = Counter(bucket(r) for _,r,_ in rows)
        if self.interference:
            waves, labels = self.channel.interference_batch(waves, self.seed, step)
            return waves, labels, counts
        if self.channel is not None:
            # The style target follows the foreground, even when background
            # speech contains another language.
            waves = self.channel.augment(waves, self.seed, step, foreground=True)
        return waves,[k for _,_,k in rows],counts


# The prefix predicts reading style. A separate decision at the end of the
# encoder can still use phonetic evidence on a one-word answer.
LANGUAGES = ("cmn", "csw", "en", "dialect")
LANGUAGE_PATTERN = ("cmn", "csw", "tiny", "en", "yue", "voice", "switch", "regional_cmn",
                    "marker", "cmn", "csw", "english", "reply", "switch", "yue", "en",
                    "cmn", "csw", "regional_cmn", "voice")


def language_target(text, group):
    import re
    if group in ("regional_cmn", "yue"):
        return "dialect"
    han = re.search(r"[\u3400-\u9fff]", text)
    latin = re.search(r"[a-zA-Z]", text)
    if han:
        return "csw" if latin else "cmn"
    return "en" if latin else None


class LanguageRecordings(Recordings):
    pattern = LANGUAGE_PATTERN

    def __init__(self, cfg, args):
        from select_training_speech import selected_ids
        from train_mandarin_reader import indexed_replies
        from songyan_omni.mandarin import DISCOURSE_MARKERS

        self.seed, self.batch = args.seed, args.batch
        approved = selected_ids(args.eligible)
        parents = [(root, r) for source in AudioBatches(cfg).samples.values() for root, r in source
                   if (r["source"], r["id"]) in approved]
        groups = defaultdict(list)
        long_pool = {"cmn": "voice", "csw": "switch", "en": "english"}
        for root, r in parents:
            if not .35 <= r["duration"] <= 24.:
                continue
            source = bucket(r)
            label = language_target(r["text"], source)
            if not label:
                continue
            name = source
            if label != "dialect":
                name = label if r["duration"] < 4 else long_pool[label]
            groups[name].append((root, r, LANGUAGES.index(label)))
        originals = ((r["duration"], [(root, r)]) for root, r in parents)
        for _, ((root, row),) in indexed_replies(originals, args.replies):
            if language_target(row["text"], "cmn") != "cmn":
                continue
            item = (root, row, 0)
            groups["reply"].append(item)
            if not DISCOURSE_MARKERS.isdisjoint(row["text"]):
                groups["marker"].append(item)
            if len(row["text"]) <= 2:
                groups["tiny"].append(item)
        self.groups = groups
        for name in set(LANGUAGE_PATTERN):
            if len(groups[name]) < args.batch:
                raise ValueError(f"Insufficient original speech for {name}")
            groups[name].sort(key=lambda item:item[1]["duration"])
        print("Language pools", {k:len(v) for k,v in groups.items()}, flush=True)


@torch.no_grad()
def gate_features(speech, waves, depth):
    if depth != 70:
        return prefix_features(speech, waves, depth)
    frames, queries, lengths, _ = speech.encode(waves)
    x = torch.cat((queries, frames), dim=1)
    mask = torch.arange(x.size(1), device=x.device)[None,None,:] < x.new_tensor(lengths)[:,None,None]+4
    return x, mask


@torch.no_grad()
def probabilities(draft,gate,waves,batch=32):
    order = sorted(range(len(waves)),key=lambda i:len(waves[i]))
    values = np.zeros((len(order),4),np.float32)
    for i in range(0,len(order),batch):
        ids = order[i:i+batch]
        x = gate_features(draft.speech,[waves[j] for j in ids],gate.depth)
        values[ids] = gate(*x).softmax(-1).cpu().numpy()
    return values


def train(args):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.manual_seed(args.seed)
    cfg = setup(args.experiment)
    groups = LanguageRecordings(cfg,args) if args.language else Recordings(cfg,args)
    if args.acoustic_bank:
        from songyan_omni.acoustic_channel import MobileChannel
        groups.channel = MobileChannel.load(args.acoustic_bank, "train")
        groups.interference = args.interference
    gate = TemporalSpeechMode(depth=args.language_depth if args.language else 10,hidden=128).cuda()
    opt = torch.optim.AdamW(gate.parameters(),lr=args.lr,weight_decay=.02,fused=True)
    classes = CONDITIONS if args.interference else LANGUAGES if args.language else BANDS
    spec = dict(**gate.spec,classes=list(classes),encoder_window_mode="full",encoder_lora_active=False,
                speech_text_ffn_dim=0,experiment=str(args.experiment))
    if args.language:
        spec.update(eligible=str(args.eligible), replies=str(args.replies), grid=str(args.grid),
                    quantization="shared_w4g32_a8", encoder_lora_active=True)
    elif args.eligible:
        spec["eligible"] = str(args.eligible)
    if args.grid and not args.language:
        spec.update(grid=str(args.grid), quantization="shared_w4g32_a8", encoder_lora_active=True)
    if args.acoustic_bank:
        spec["acoustic_bank"] = str(args.acoustic_bank)
    if args.initial:
        spec["initial"] = str(args.initial)
        if not args.resume:
            state = torch.load(args.initial, map_location="cpu", weights_only=True)
            if any(spec[k] != state["spec"][k] for k in ("depth","dim","hidden","classes","experiment")):
                raise ValueError("Use the matching delivery style classifier")
            gate.load_state_dict(state["model"])
            print("Initial gate",state["step"],state["spec"],flush=True)
    plan = dict(lr=args.lr,steps=args.steps,warmup=80,groups=list(groups.pattern))
    first = 0
    if args.resume:
        state = torch.load(args.resume,map_location="cpu",weights_only=True)
        if state["spec"]!=spec or state["schedule"]!=plan or (state["seed"],state["batch"])!=(args.seed,args.batch):
            raise ValueError("Restore the matching acoustic prefix, batches and schedule")
        gate.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        first = state["step"]
    print("Gate",first,spec,"parameters",sum(p.numel() for p in gate.parameters()),"GPU",torch.cuda.mem_get_info(),flush=True)
    if not args.preflight:
        args.out.mkdir(exist_ok=True,parents=True)
        config = dict(vars(args),spec=spec,schedule=plan)
        for name in ("initial", "acoustic_bank", "interference"):
            if not config[name]:
                config.pop(name)
        (args.out/"config.json").write_text(json.dumps(config,default=str))
    last = first+len(groups.pattern) if args.preflight else args.steps
    seen = Counter()
    start = monotonic()
    with fixed_speech(cfg) as draft, ThreadPoolExecutor(3) as pool:
        if args.grid:
            from train_shared_qat import attach
            attach(draft.speech, torch.load(args.grid, map_location="cpu", weights_only=True))
        jobs = {i:pool.submit(groups.draw,i) for i in range(first+1,min(first+3,last)+1)}
        for i in range(first+1,last+1):
            waves,labels,counts = jobs.pop(i).result()
            if i+3<=last:
                jobs[i+3] = pool.submit(groups.draw,i+3)
            seen.update(counts)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(i,args.steps,80,.1)
            x = gate_features(draft.speech,waves,gate.depth)
            logits = gate(*x)
            loss = F.cross_entropy(logits,torch.tensor(labels,device="cuda"),label_smoothing=.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if i in (first+1,last) or i%200==0:
                print("Gate step",i,"loss",round(loss.item(),4),"seen",dict(seen),
                      "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),
                      "seconds",round(monotonic()-start,2),flush=True)
            if not args.preflight and (i==last or i%args.save_every==0):
                snapshot(args,i,gate,opt,spec,plan)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--initial",type=Path,help="Adapt the matching style classifier to a new training mix")
    p.add_argument("--acoustic-bank",type=Path,help="Augment training audio from the training partition")
    p.add_argument("--interference", action="store_true", help="Detect competing speech at the shared prefix")
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--save-every",type=int,default=800)
    p.add_argument("--seed",type=int,default=75919)
    p.add_argument("--lr",type=float,default=8.e-4)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--language", action="store_true", help="Learn spoken languages instead of delivery styles")
    p.add_argument("--language-depth", type=int, choices=(10, 70), default=70,
                   help="Use the shared prefix before choosing scales, or the final states after recognition")
    for name in ("grid", "eligible", "replies"):
        p.add_argument("--"+name, type=Path)
    args = p.parse_args()
    if args.interference and (not args.acoustic_bank or args.language):
        p.error("Use --interference with --acoustic-bank and the shared prefix only")
    if args.acoustic_bank and not (args.grid and args.eligible):
        p.error("Acoustic adaptation requires the matching --grid and screened training IDs")
    if args.language and not (args.grid and args.eligible and args.replies):
        p.error("The language classifier needs --grid, --eligible and --replies")
    train(args)
