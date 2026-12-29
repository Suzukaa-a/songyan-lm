#!/usr/bin/env python3
"""Distill the complete spoken alphabet through the same keyboard MoE with the native encoder fixed.

Usage: python scripts/train_aed_transfer.py --pool pool --speech pairedR4 --typing typing_fixed \
  --source artifacts/v10/tokenizer_v10.json --teacher experts/FireRed2 --heads native_heads.json \
  --counts spoken_counts.npy --out transferM --steps 3000
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.aed_transfer import (AedGuide, AedStudent, END, aed_labels, printable_symbols,
                                        transfer_targets, union_table)
from songyan_omni.ctc_refinement import vary_negative
from songyan_omni.language_routing import LanguageSupervision
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import SpeechStream, TypingStream
from songyan_omni.unified_moe import compute_ratio_gated_distill_loss


def assemble(args, guide, *, restored=None):
    device = next(guide.decoder.parameters()).device
    old = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    if restored:
        spec = restored["spec"]
        tok = SongyanUnifiedTokenizer.load(args.out/"tokenizer.json")
        native, shared, moved = spec["native"], spec["shared"], spec["moved"]
        pairs, choices = spec["pairs"], spec["choices"]
    else:
        native_text = printable_symbols(args.teacher/"dict.txt")
        tok, native, shared, moved = union_table(old, native_text, np.load(args.counts))
        # Middle ASR heads tracked time much more closely than sentence-level upper heads.
        pairs = list(zip((1,3,5,7,9,11,13), (1,3,4,5,6,7,9)))
        selection = json.loads(args.heads.read_text())
        choices = [selection[str(src)][:args.read_heads] for _,src in pairs]
        spec = dict(native=native, shared=shared, moved=moved, pairs=pairs, choices=choices,
                    encoder_window_mode="full", encoder_lora_active=False, speech_text_ffn_dim=128,
                    teacher="FireRedTeam/FireRedASR2-AED", revision="2304afed56eacfee6256dee5937ed22ffa0b64ec",
                    layers=14, width=512, code_rank=args.rank, vocabulary=24576)
    keyboard = MobileModel.from_checkpoint(args.pool/"keyboard.pt",tok)
    if (keyboard.net.cfg.n_layers,keyboard.net.cfg.d_model)!=(14,512):
        raise ValueError("This head alignment targets the M keyboard")
    keyboard.eval().requires_grad_(False).to(device=device,dtype=torch.bfloat16)
    model = AedStudent(keyboard,native,shared,pairs,choices,rank=spec["code_rank"]).to(device)
    model.prepare_heads(device)
    model.speech.initialize(guide,pairs,choices)
    for block in keyboard.net.layers:
        gate = block.moe.language_gate
        if gate is not None:
            gate.float().requires_grad_(True)
    if restored:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.copy_(restored["model"][name])
            keyboard.embed.weight[moved] = restored["adapter"].to(device=device,dtype=keyboard.embed.weight.dtype)
    else:
        # Infer new row vectors from the overlap instead of using unrelated old English spellings.
        with torch.no_grad():
            rows = model.speech.student_ids
            unseen = torch.isin(rows, torch.tensor(moved,device=device))
            source = guide.decoder.tgt_word_emb.weight[model.speech.teacher_ids].float()
            target = keyboard.embed.weight[rows].float()
            fit = source[~unseen]
            cross = fit.T @ target[~unseen]
            cov = fit.T @ fit
            cov.diagonal().add_(cov.diagonal().mean()*.05)
            predicted = source[unseen] @ torch.linalg.solve(cov, cross)
            predicted = F.normalize(predicted,dim=-1)*target[~unseen].norm(dim=-1).median()
            keyboard.embed.weight[rows[unseen]] = predicted.to(keyboard.embed.weight.dtype)
        tok.save(args.out/"tokenizer.json")
    print("Decoder",keyboard.spec,flush=True)
    print("Speech",len(shared)-2,"outputs",len(moved),"changed text rows",len(pairs),"attention layers",
          "frozen encoder",sum(p.numel() for p in guide.model.encoder.parameters()),
          "keyboard",sum(p.numel() for n,p in keyboard.named_parameters() if not n.startswith("net.audio_frontend")),
          "speech interface",sum(p.numel() for p in model.speech.parameters()),
          "trainable",sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    return model,spec


def speech_training(guide, model, batch, routing, step):
    waves,texts,languages,_ = batch
    device = model.keyboard.embed.weight.device
    with torch.no_grad():
        feats, _, mask = guide.encode(waves)
        x,y = aed_labels(guide.tokenizer,texts,device)
        logits, timing = transfer_targets(guide,feats,mask,x,y,model.choice_ids)
        interface = model.speech
        live = (y>=END) & (y<interface.index.numel())
        pos = live.flatten().nonzero().flatten()
        gold = interface.index[y.flatten()[pos]]-2
        targets = routing.targets(languages, y.size(1), pos, interface.student_ids[gold+2])
        teacher = logits.flatten(0,1)[pos].index_select(1,interface.teacher_ids[2:])
        # Silence has an unambiguous empty answer, including when a reference ASR hallucinates.
        quiet = y[:,0].eq(END)[pos//y.size(1)]
        teacher = torch.where(quiet[:,None],F.one_hot(gold,teacher.size(1)).to(teacher.dtype)*24.,teacher)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        table = interface.table(model.keyboard.embed.weight)
        memory = interface.memory(feats,mask,timing)
        z, result = model.step(interface.index[x],table,memory,valid=live,route=targets,positions=pos)
        loss, ce, kl, trust = compute_ratio_gated_distill_loss(z,teacher,gold,temperature=1.55,
                                                               kl_max_weight=.60, kl_min_ratio=0.)
        align = torch.stack([o.loss for o in timing.values()]).mean()
        first = pos.remainder(y.size(1)) == 0
        cost = F.cross_entropy(z.float(),gold,reduction="none")
        opening = (cost*first).sum()/first.sum().clamp_min(1)
        prior = result["router_prior_loss"]
        objective = loss + max(.18,.8-.62*step/900.)*align + .09*opening + .06*prior
    with torch.no_grad():
        acc = (z.argmax(-1)==gold).float().mean()
        correct = (teacher.argmax(-1)==gold).float().mean()
        return_values = dict(ce=ce,kl=kl,trust=trust,align=align,first=opening,lang=prior,acc=acc,teacher=correct)
    return objective,return_values


def text_training(keyboard, data, n):
    x,ix,y = data.batch(n,keyboard.embed.weight.device)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        hidden = keyboard.net(x,return_logits=False)["hidden"].flatten(0,1)[ix]
        z = keyboard.logits(hidden)
        ce = F.cross_entropy(z,y)
        return ce + .03*torch.logsumexp(z,dim=-1).square().mean(), ce.detach()


def snapshot(args, step, model, spec, opt):
    path = args.out/f"step_{step:06}.pt"
    state = {k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad}
    changed = model.keyboard.embed.weight[spec["moved"]].detach().cpu()
    item = dict(step=step,model=state,spec=spec,optimizer=opt.state_dict(),adapter=changed,
                seed=args.seed,batch=args.batch,shares=args.shares,schedule=args.steps,
                rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
    tmp = path.with_suffix(".partial")
    torch.save(item,tmp)
    tmp.replace(path)
    print("Saved",path,path.stat().st_size,flush=True)


def run(args, speech):
    device = torch.device("cuda")
    start = 0
    state = None
    if args.resume:
        state = torch.load(args.resume,map_location="cpu",mmap=True,weights_only=True)
        start = state["step"]
        if (state["seed"],state["batch"],state["shares"],state["schedule"]) != (args.seed,args.batch,args.shares,args.steps):
            raise ValueError("The data schedule does not match the checkpoint")
    else:
        args.out.mkdir(parents=True)
        (args.out/"config.json").write_text(json.dumps(vars(args),default=str,indent=2))
    guide = AedGuide(args.teacher,device)
    model,spec = assemble(args,guide,restored=state)
    routing = LanguageSupervision(model.keyboard.tok,device)
    typing = TypingStream(args.typing,seed=args.seed+13,token_limit=4096,
                          retokenize=(SongyanUnifiedTokenizer.load(args.source),model.keyboard.tok))
    reader, shared = [], []
    for name,param in model.named_parameters():
        if param.requires_grad:
            (shared if ".language_gate." in name else reader).append(param)
    opt = torch.optim.AdamW([dict(params=reader,base=args.lr),dict(params=shared,base=args.gate_lr)],
                            betas=(.9,.98),weight_decay=.01,fused=True)
    if state:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        # Data selection advances independently of the CUDA generator.
        print("Restoring",start,spec["pairs"],flush=True)
        for i in range(1,start+1):
            speech.batch()
            if i%2==0:
                typing.batch(args.text_batch,"cpu")
    stats = Counter()
    seconds = 0.
    t = monotonic()
    for step in range(start+1,args.steps+1):
        opt.zero_grad(set_to_none=True)
        rate = cosine_warmup_lr_scale(step,args.steps,args.warmup,.16)
        for group in opt.param_groups:
            group["lr"] = rate * group["base"]
        batch = speech.batch()
        rng = np.random.default_rng([args.seed,step])
        for i,lang in enumerate(batch[2]):
            if lang=="silence":
                batch[0][i] = vary_negative(batch[0][i],rng)
        seconds += sum(map(len,batch[0]))/16000.
        loss, results = speech_training(guide,model,batch,routing,step)
        loss.backward()
        if step%2==0:
            text,ce = text_training(model.keyboard,typing,args.text_batch)
            (.55*text).backward()
            stats["typing"] += float(ce)
            stats["texts"] += 1
        norm = torch.nn.utils.clip_grad_norm_(reader+shared, 3.,error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        stats.update({k:float(v.detach()) for k,v in results.items()})
        stats["n"] += 1
        if step in (1,10,50,args.steps) or step%100==0:
            n = sum(speech.counts.values())
            if step in (1,50,args.steps) or step%500==0:
                print("Draws", {k:round(v/n,4) for k,v in speech.counts.items()},
                      "sources", dict(speech.sources),"keys",dict(typing.counts),flush=True)
            print(json.dumps(dict(step=step,elapsed=round(monotonic()-t,2),hours=round(seconds/3600,2),
                                  grad=round(float(norm),3),lr=round(rate*args.lr,6),
                                  gpu_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
                                  typing=round(stats["typing"]/max(1,stats["texts"]),4),
                                  **{k:round(stats[k]/stats["n"],4) for k in results})),flush=True)
            stats.clear()
        if not args.preflight and (step%args.save_every==0 or step==args.steps):
            snapshot(args,step,model,spec,opt)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pool","speech","typing","source","teacher","heads","counts","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--save-every",type=int,default=500)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--resume",type=Path)
    p.add_argument("--seed",type=int,default=34951)
    p.add_argument("--batch",type=int,default=56)
    p.add_argument("--text-batch",type=int,default=112)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--read-heads",type=int,default=8)
    p.add_argument("--rank",type=int,default=128)
    p.add_argument("--warmup",type=int,default=100)
    p.add_argument("--lr",type=float,default=.0014)
    p.add_argument("--gate-lr",type=float,default=.00007)
    opt = p.parse_args()
    opt.shares = {"cmn":.22,"en":.30,"csw":.25,"yue":.18,"regional_cmn":.05}
    torch.manual_seed(opt.seed)
    torch.set_float32_matmul_precision("high")
    stream = SpeechStream(opt.speech,opt.batch,seed=opt.seed,workers=opt.workers,hotwords=0.,
                          silence=.085,concat=.17,long_form=.21,limit_seconds=34.,speech_shares=opt.shares)
    try:
        run(opt,stream)
    finally:
        stream.close()
