#!/usr/bin/env python3
"""Distill conditional acoustic preferences into a shared prefix ranker and matched controls.

Usage: PYTHONPATH=src python scripts/train_spike_ranker.py --keyboard DIR --acoustic DIR --speech DIR \
  --teacher DIR --out DIR --steps 32 --preflight
"""
import argparse
import copy
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from clean_and_distill_phase1 import assert_allowed_teacher_model
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.ctc_teacher import FrameTeacher
from songyan_omni.frame_route import AcousticTaps
from songyan_omni.mobile import MobileModel
from songyan_omni.spike_ranker import candidates, aligned_supervision, tutor, SpikeRanker, objective
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream
from train_aligned import shares


def train(args, stream):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    checkpoint = torch.load(args.keyboard/"keyboard.pt", map_location="cpu", weights_only=True)
    print("Frozen keyboard",checkpoint["step"],checkpoint["spec"])
    del checkpoint
    keyboard = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt",tok).to(device,dtype=torch.bfloat16).eval()
    speech = SenseVoiceFeatures(args.acoustic,tok,device,equivalent=True,itn=False)
    taps = AcousticTaps(speech.encoder, (32,))
    print("Frozen SenseVoiceSmall", 1+len(speech.encoder.encoders)+len(speech.encoder.tp_encoders),
          speech.weight.shape, "full attention, LoRA off, speech_text_ffn_dim 0")
    aliases = torch.tensor([speech.equivalent.classes[i] for i in range(len(speech.destination))],device=device)
    assert_allowed_teacher_model(str(args.teacher))
    teacher = FrameTeacher(args.teacher,speech,device)
    reference = SpikeRanker(keyboard.net.cfg.d_model)
    heads = torch.nn.ModuleDict({k:copy.deepcopy(reference) for k in ("gated", "equal", "audio", "gold")}).cuda()
    heads["equal"].spec["routing"] = False
    heads["audio"].spec["context"] = False
    print("Per head",sum(p.numel() for p in reference.parameters()),reference.spec)
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, betas=(.9,.98), weight_decay=.01, fused=True)
    start, seconds = time.monotonic(), 0.
    totals = torch.zeros(10,device=device)
    for step in range(1,args.steps+1):
        waves, texts, languages, _ = stream.batch()
        seconds += sum(map(len,waves))/16000
        with torch.no_grad():
            hidden, _, lengths, _ = speech.encode(waves)
            seq, keep = speech.targets(texts,lengths)
            hidden, middle = hidden[keep], taps.states[32][keep]
            sizes = [lengths[i] for i in keep]
            raw = speech.logits(hidden)
            data = candidates(speech,keyboard,hidden,middle,raw,sizes)
            data["groups"] = aliases[data["ids"]]
            truth = aligned_supervision(speech,raw,sizes,seq,data,[languages[i] for i in keep])
            kd = tutor(teacher,data,truth,[waves[i] for i in keep],[texts[i] for i in keep],seq)
            del raw
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step,args.steps,min(80,args.steps//5),.1)
        metrics = [objective(data["scores"],data,truth,None)[0]]
        for name, head in heads.items():
            residual, lang = head(data)
            hard, soft = objective(data["scores"]+residual,data,truth,None if name=="gold" else kd)
            aux = F.cross_entropy(lang,truth["lang"],ignore_index=-1,reduction="none")
            mask = truth["valid"]
            prior = (aux*mask).sum()/mask.sum().clamp_min(1)
            loss = hard + .35*soft + .002*residual.square().mean()
            if head.spec["routing"]:
                loss = loss+.06*prior
            loss.backward()
            metrics.append(hard.detach())
            if name == "gated":
                agreement = soft.detach()
        norm = torch.nn.utils.clip_grad_norm_(heads.parameters(),2.,error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        valid = truth["valid"]
        mistakes = valid & (data["groups"][:,0] != truth["gold"].flatten())
        trust = kd[1].sum() if kd else norm.new_zeros(())
        totals += torch.stack([*metrics,agreement,norm,valid.sum(),mistakes.sum(),trust])
        if step in (1,16,args.steps) or step%100 == 0:
            report = dict(step=step,elapsed=round(time.monotonic()-start,2),
                          peak_gb=round(torch.cuda.max_memory_allocated()/1e9,3),hours=round(seconds/3600,3))
            for name,value in zip(["raw",*heads,"kd","norm","matched","wrong","trust"],(totals/step).tolist(),strict=True):
                report[name] = round(value,4)
            print(json.dumps(report),flush=True)
            print("Speech shares",shares(stream.counts), "teacher", dict(teacher.stats), flush=True)
        if not args.preflight and (step==args.steps or step%args.save_every==0):
            torch.save(dict(step=step,spec={k:h.spec for k,h in heads.items()},model=heads.state_dict()),
                       args.out/f"step_{step:06d}.pt")
    taps.close()


def main(args):
    args.out.mkdir(parents=True)
    (args.out/"run.json").write_text(json.dumps(vars(args),default=str))
    rates = dict(cmn=23,csw=35,en=20,regional_cmn=6,yue=16)
    stream = SpeechStream(args.speech,args.batch,workers=3,seed=args.seed,silence=0.,
                          concat=.1,hotwords=0.,dense_csw=.35,limit_seconds=18.,speech_shares=rates)
    try:
        train(args,stream)
    finally:
        stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("keyboard","acoustic","speech","teacher","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--save-every",type=int,default=600)
    p.add_argument("--seed",type=int,default=521607)
    p.add_argument("--lr",type=float,default=.0008)
    main(p.parse_args())
