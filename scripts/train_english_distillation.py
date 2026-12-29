#!/usr/bin/env python3
"""Fit the English branch to paired audio and an independent, token-aligned ASR teacher.

Usage: python scripts/train_english_distillation.py --model experts/cohere2nano --teacher experts/cohereLarge \
    --books approvedBooks --speeches vpApproved --data sourceDev --parliament /dev/shm/songyan/parliament \
    --out spokenEnglish --until 25
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from profile_conformer_speech import development, evaluate, show
from songyan_omni.attention_adaptation import AttentionAdapters
from songyan_omni.compact_conformer import fold_updates
from songyan_omni.english_risk import RiskBatches, mobile_base, risk_loss
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import Batches, snapshot
from train_speech_bridge import REVISION, TranscriptionGuide

TEACHER_REVISION = "e7a14c47621a0b2f905fe22e42f601ac0e218201"


def paths(net):
    # The branch is reached only after the multilingual draft and English gate
    # both agree. Leave the early acoustic representation and tokenizer alone.
    targets = set()
    for name,layer in net.named_modules():
        if not isinstance(layer,nn.Linear) or not name.endswith((".q_proj",".k_proj",".v_proj",".o_proj")):
            continue
        if name.startswith("encoder.layers.") and int(name.split(".")[2]) >= 12:
            targets.add(name)
        if name.startswith("decoder.layers."):
            targets.add(name)
    return targets


def teacher_model(root,student):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    processor = AutoProcessor.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    p = student.processor
    if processor.tokenizer.get_vocab()!=p.tokenizer.get_vocab():
        raise ValueError("Distillation requires identical token IDs in both ASR checkpoints")
    teacher = AutoModelForSpeechSeq2Seq.from_pretrained(
        root,local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    if (teacher.config.model_type,len(teacher.model.encoder.layers),len(teacher.model.decoder.layers)) != (
            "cohere_asr_v2",48,8):
        raise ValueError("Expected the independent 2B ASR model")
    return teacher


def word_mask(tok,device):
    # The books are lowercased, without reliable punctuation or typography.
    # Only supervise spoken tokens. A punctuation target can be arbitrary.
    pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
    special = set(tok.all_special_ids)
    return torch.tensor([i not in special and not s.startswith("<") and
                         any("a"<=c.lower()<="z" for c in s)
                         for i,s in enumerate(pieces)],device=device)


def objective(logits,teacher,targets,temperature,soft):
    # Integrate the independent posterior on aligned prefixes. A mismatch between
    # both recognizers and a book's capitalization is weak evidence for a change.
    s = logits.float()
    t = teacher.detach().float()
    ce = F.cross_entropy(s,targets,reduction="none")
    with torch.no_grad():
        gt = t.gather(-1,targets[:,None]).flatten()
        rank = gt-t.amax(-1)
        truth = s.detach().gather(-1,targets[:,None]).flatten()
        confidence = rank.exp()
        active = confidence>.05
        improves = torch.sigmoid((gt-t.logsumexp(-1))-(truth-s.detach().logsumexp(-1)))
        # Keep true words, give more weight to the cases the student misses.
        importance = (.4+1.2*improves)*(.1+.9*active)
        share = soft*confidence
    tmp = temperature
    kl = F.kl_div(F.log_softmax(s/tmp,-1),F.log_softmax(t/tmp,-1),
                  log_target=True,reduction="none").sum(-1)*(tmp*tmp)
    loss = ((share*kl+(1.-share)*ce)*importance).sum()/importance.sum().clamp_min(1.)
    with torch.no_grad():
        s_ok = s.argmax(-1).eq(targets)
        t_ok = t.argmax(-1).eq(targets)
        stats = torch.stack((loss.detach(),ce.mean(),kl.mean(),s_ok.float().mean(),t_ok.float().mean(),
                             (~s_ok & t_ok).sum().float(),(s_ok & ~t_ok).sum().float(),active.float().sum()))
    return loss,stats


def step_loss(guide,teacher,lexical,waves,words,args):
    batch = guide.inputs(waves,words)
    mask = batch.labels.ne(-100) & lexical[batch.labels.clamp_min(0)]
    inputs = dict(input_features=batch.input_features, attention_mask=batch.attention_mask,
                  decoder_input_ids=batch.decoder_input_ids, use_cache=False)
    with torch.no_grad():
        reference = teacher(**inputs).logits[mask]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits = guide.net(**inputs).logits[mask]
    return objective(logits,reference,batch.labels[mask],args.temperature,args.soft)


def restore_branch(model,checkpoint):
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    spec = state["spec"]
    if (spec["revision"],spec["teacher_revision"],set(spec["paths"])) != (
            REVISION,TEACHER_REVISION,{k+".weight" for k in paths(model)}):
        raise ValueError("The update belongs to a different ASR branch")
    fold_updates(model,state)
    print("Folded English distillation",state["step"],len(spec["paths"]),"matrices",flush=True)

def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.235)
    torch.set_float32_matmul_precision("high")
    guide = TranscriptionGuide(args.model)
    if args.mobile:
        mobile_base(guide.net.model)
    teacher = teacher_model(args.teacher,guide)
    if args.risk:
        batches = RiskBatches(args,REVISION,guide.processor.tokenizer)
    else:
        batches = Batches(args)
    lexical = word_mask(guide.processor.tokenizer,guide.net.device)
    last = args.until or args.steps
    omit = {"until","resume"}
    if not args.mobile and not args.initial:
        omit.update(("mobile","initial"))
    if not args.risk:
        omit.update(("speech","articles","risk","risk_temperature","risk_weight","risk_count"))
    config = json.dumps({k:v for k,v in vars(args).items() if k not in omit},default=str,indent=2)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.resume:
        if json.loads((args.out/"config.json").read_text())!=json.loads(config):
            raise ValueError("Continue with the original training pool and schedule")
    else:
        with (args.out/"config.json").open("x") as f:
            f.write(config)
    # The validation split uses held-out book readers and parliamentary speeches.
    samples = development(args) if last>=args.validate_every else []
    if samples:
        with torch.inference_mode():
            baseline = evaluate(guide,samples,args.batch)
            show("frozen",baseline,baseline)
    net = guide.net.model
    updates = AttentionAdapters(net,args.rank,False,paths=paths(net)).cuda()
    spec = dict(revision=REVISION,teacher_revision=TEACHER_REVISION,rank=args.rank,paths=updates.paths,
                encoder_window_mode="full",encoder_lora_active=True,speech_text_ffn_dim=0,
                encoder_layers=len(net.encoder.layers),decoder_layers=len(net.decoder.layers),
                vocab=len(guide.processor.tokenizer),version=1)
    print("English teacher",len(teacher.model.encoder.layers),len(teacher.model.decoder.layers),
          "student",spec["encoder_layers"],spec["decoder_layers"],"token IDs",spec["vocab"],
          "matrices",len(updates.paths),"rank",args.rank,"trained",updates.n,flush=True)
    plan = dict(steps=args.steps,warmup=args.warmup,lr=args.lr,temperature=args.temperature,soft=args.soft)
    if args.initial:
        plan.update(initial=str(args.initial))
    if args.mobile:
        plan.update(mobile=True)
    if args.risk:
        plan.update(risk=str(args.risk),risk_weight=args.risk_weight,risk_temperature=args.risk_temperature,
                    risk_count=args.risk_count)
    opt = torch.optim.AdamW(updates.parameters(),lr=args.lr,weight_decay=.01,betas=(.9,.97),fused=True)
    restored = 0
    if args.resume:
        state = torch.load(args.resume,weights_only=True,map_location="cpu")
        if (state["spec"],state["schedule"],state["batch"],state["seed"])!=(spec,plan,args.batch,args.seed):
            raise ValueError("Incompatible English transfer")
        updates.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        restored = state["step"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        print("Restored",restored,len(opt.state),"Adam states",flush=True)
    elif args.initial:
        # The next list of candidate sentences defines a new loss surface.
        # Preserve learned corrections but estimate new moments from that list.
        start_state = torch.load(args.initial, weights_only=True, map_location="cpu")
        if start_state["spec"] != spec:
            raise ValueError("Start from an English attention update of the same rank and base")
        updates.load_state_dict(start_state["model"])
        print("Initialized English update", start_state["step"], "with fresh optimizer", flush=True)
    if not restored<last<=args.steps:
        raise ValueError("Select a later step of the same schedule")
    metrics,risks,seen = [],[],Counter()
    hours = 0.
    with ThreadPoolExecutor(3) as workers:
        queue = {s:workers.submit(batches.read,s) for s in range(restored+1,min(last,restored+3)+1)}
        for step in range(restored+1,last+1):
            waves,words,counts,*extra = queue.pop(step).result()
            alternatives = extra[0] if extra else None
            if step+3<=last:
                queue[step+3] = workers.submit(batches.read,step+3)
            seen.update(counts)
            hours += sum(map(len,waves))/57600000.
            lr = args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup,.1)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            if alternatives is not None:
                loss,stats = risk_loss(guide,waves,alternatives,args)
            else:
                loss,stats = step_loss(guide,teacher,lexical,waves,words,args)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(updates.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            group = risks if alternatives is not None else metrics
            group.append(torch.cat((stats,norm[None])))
            if step<=restored+3 or step%50==0 or step==last:
                if risks:
                    print("Sentence risk",step,torch.stack(risks).mean(0).cpu().numpy().astype(float).round(5).tolist(),flush=True)
                    risks.clear()
                summary = torch.stack(metrics).mean(0).cpu().numpy().astype(float).round(5).tolist() if metrics else []
                print("English step",step,summary,
                      "hours",round(hours,3),"draws",dict(seen),"peak",round(torch.cuda.max_memory_allocated()/2**30,3),
                      "time",round(monotonic()-start,2),flush=True)
                metrics.clear()
            if step%args.save_every==0 or step==last:
                snapshot(args,step,updates,opt,spec,plan)
            if samples and (step%args.validate_every==0 or step==args.steps):
                with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                    current = evaluate(guide,samples,args.batch)
                show(step,current,baseline)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("model","teacher","books","speeches","data","parliament","out"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("risk","speech","articles"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--mobile",action="store_true",help="Fit updates to a frozen quantized speech base")
    p.add_argument("--initial",type=Path,help="English attention checkpoint for a new search round")
    p.add_argument("--risk-count",type=int)
    p.add_argument("--risk-weight",type=float,default=.15)
    p.add_argument("--risk-temperature",type=float,default=1.5)
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    for key,val in (("rank",12),("batch",12),("steps",6000),("warmup",300),("seed",18519),
                    ("save-every",1000),("validate-every",1000),("limit",48)):
        p.add_argument("--"+key,type=int,default=val)
    for key,val in (("temperature",1.4),("soft",.8),("lr",.00012)):
        p.add_argument("--"+key,type=float,default=val)
    args = p.parse_args()
    if args.risk and not (args.speech and args.articles and args.risk_count):
        p.error("Provide --speech, --articles and --risk-count with --risk")
    run(args)
