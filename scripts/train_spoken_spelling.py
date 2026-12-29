#!/usr/bin/env python3
"""Train a context model to rank acoustic spelling alternatives using paired speech.

Usage: python scripts/train_spoken_spelling.py --model experts/csc --data spellings --out spokenChoice
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from analyze_unified_csw import align
from evaluate_spoken_spellings import canonical, matching, readings, rows, wordpieces
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.spoken_spelling import SpellingFrame, SpellingUpdates, collate
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot

REVISION = "615e6e09ef9a69ec487bc7c641ec3a311e2c11b9"


def frame(vocab, text, peaks, cutoff):
    ids = [vocab["[CLS]"], *[vocab.get(c, vocab["[UNK]"]) for c in text], vocab["[SEP]"]]
    positions, candidates, scores, matches = [], [], [], []
    for index, (base, choices) in enumerate(zip(text, peaks, strict=True)):
        if base not in vocab or not readings(base, False):
            continue
        alternatives = {}
        for proposed, delta in choices.items():
            if delta > cutoff:
                continue
            char = canonical(proposed)
            if char != base and char in vocab and readings(char, False):
                alternatives[char] = min(alternatives.get(char, cutoff), delta)
        if not alternatives:
            continue
        order = sorted(alternatives, key=alternatives.get)[:7]
        positions.append(index+1)
        pad = [0]*(7-len(order))
        candidates.append([vocab[base], *[vocab[c] for c in order], *pad])
        scores.append([0., *[alternatives[c] for c in order], *pad])
        matches.append([3, *[matching(base,c) for c in order], *pad])
    return SpellingFrame(np.asarray(ids,np.int32), np.asarray(positions,np.int32),
                         np.asarray(candidates,np.int32).reshape(-1,8), np.asarray(scores,np.float32).reshape(-1,8),
                         np.asarray(matches,np.int32).reshape(-1,8))


def label(row, hyp, ref, vocab):
    # Align after constructing candidates. Gold characters missing from the acoustic
    # list provide no ranking signal, and must never be added to that list.
    tar = list("".join(tokenize_for_mer(ref)))
    pred = list("".join(tokenize_for_mer(hyp)))
    at = [i for i,c in enumerate(hyp) if c.isalnum()]
    if len(pred) != len(at) or len(tar)<4:
        return False
    loc, extra, distance = align(tar,pred)
    if distance > .35*len(tar) or len(extra)+loc.count(None) > .15*len(tar):
        return False
    labels = {at[p]+1:vocab.get(tar[i], -1) for i,p in enumerate(loc) if p is not None}
    targets = np.full(len(row.positions), -100, dtype=np.int32)
    for j, (pos, choices) in enumerate(zip(row.positions, row.options, strict=True)):
        wanted = labels.get(int(pos), -1)
        hit = np.flatnonzero(choices==wanted)
        if len(hit):
            targets[j] = int(hit[0])
    row.targets = targets
    return bool((targets>=0).any())


def bank(args, vocab):
    import random
    dev = defaultdict(list)
    for label_file in ("fleurs_dev","held"):
        for key, text, ref, sec, _, ac in rows(args.data/(label_file+".jsonl")):
            item = frame(vocab,text,ac,args.cutoff)
            dev[key].append((item, text, ref, sec))
    train = []
    sources = Counter()
    for path in [args.data, *args.extra]:
        for key, hyp, ref, _, source, ac in rows(path/"training.jsonl"):
            if key!="cmn":
                raise ValueError("Expected an isolated Mandarin training split")
            item = frame(vocab, hyp, ac, args.cutoff)
            if item.positions.size and label(item,hyp,ref,vocab):
                train.append(item)
                sources[source]+=1
    rng = random.Random(args.seed)
    rng.shuffle(train)
    y = np.concatenate([r.targets for r in train])
    print("Mandarin only",len(train),dict(sources),"positions",len(y),"covered",int((y>=0).sum()),
          "repairs",int((y>0).sum()),"dev",{k:len(x) for k,x in dev.items()},flush=True)
    return train,dev


def apply_updates(text, scores, item, alphabet, margin):
    result = list(text)
    for p, candidate, row in zip(item.positions,item.options,scores,strict=True):
        idx = int(row.argmax())
        if idx and row[idx] > margin:
            result[int(p)-1] = alphabet[candidate[idx]]
    return "".join(result)


@torch.inference_mode()
def evaluate(net, updates, alphabet, groups, step, margin):
    updates.eval()
    scores = {}
    for key, records in groups.items():
        records = sorted(records,key=lambda r:len(r[1]))
        before,after=[],[]
        for start in range(0,len(records),64):
            sub = records[start:start+64]
            items = [p[0] for p in sub]
            n = [len(x.positions) for x in items]
            if sum(n):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits = updates(net,collate(items,"cuda")).float().cpu()
                options = [v.numpy() for v in logits.split(n)]
            else:
                options = [[] for _ in sub]
            for (item,text,ref,_),z in zip(sub,options,strict=True):
                fixed = apply_updates(text,z,item,alphabet,margin)
                lang = "yue" if key=="yue" else "cmn"
                for metrics,words in ((before,text),(after,fixed)):
                    metrics.append(100*compute_normalized_mer(ref,words,lang=lang,yue_semantic_parity=False))
        delta = np.asarray(after)-np.asarray(before)
        scores[key] = [round(float(np.mean(before)),4), round(float(np.mean(after)),4),
                       int((delta<0).sum()),int((delta>0).sum())]
    print("Spelling validation",step,scores,flush=True)
    updates.train()


def train(args):
    from transformers import BertForMaskedLM
    clock = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.manual_seed(args.seed)
    cfg = json.dumps({k:v for k,v in vars(args).items() if k not in ("until","resume")},default=str,indent=2)
    args.out.mkdir(exist_ok=True,parents=True)
    if args.resume:
        if json.loads((args.out/"config.json").read_text())!=json.loads(cfg):
            raise ValueError("Use the same speech selections and training settings")
    else:
        with (args.out/"config.json").open("x") as out:
            out.write(cfg)
    alphabet = wordpieces(args.model/"vocab.txt")
    vocab = {c:i for i,c in enumerate(alphabet)}
    data,dev = bank(args,vocab)
    net = BertForMaskedLM.from_pretrained(args.model, local_files_only=True, weights_only=True,
                                          dtype=torch.bfloat16).eval().cuda()
    scorer = SpellingUpdates(net,args.rank,vocab["[MASK]"]).cuda()
    spec = dict(revision=REVISION,rank=args.rank,paths=scorer.adapter.paths,language="cmn",
                encoder_window_mode="full",encoder_lora_active=False,speech_text_ffn_dim=0,
                acoustic="transferM",vocab=len(vocab),max_candidates=8)
    schedule = dict(steps=args.steps,lr=args.lr,warmup=args.warmup)
    opt = torch.optim.AdamW([{"params":scorer.adapter.parameters()},
                             {"params":[scorer.weights,scorer.prior,scorer.visibility],"weight_decay":0.}],
                             lr=args.lr, fused=True, weight_decay=.01)
    print("Frozen speech and keyboard, BERT",len(net.bert.encoder.layer),"blocks, learned",
          sum(p.numel() for p in scorer.parameters()),"rank",args.rank,"time",round(monotonic()-clock,2),flush=True)
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (state["spec"],state["schedule"],state["seed"],state["batch"]) != (spec,schedule,args.seed,args.batch):
            raise ValueError("Incompatible spelling checkpoint")
        start = state["step"]
        scorer.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        print("Restored",start,len(opt.state),flush=True)
    end = args.until or args.steps
    if not start < end <= args.steps:
        raise ValueError("Check initial and final step")
    if not args.resume:
        evaluate(net,scorer,alphabet,dev,0,args.margin)
    meters = []
    # Neighbouring rows have similar lengths, but the members and their order
    # change each step. The sampler uses no hypotheses from evaluation.
    data.sort(key=lambda r:len(r.tokens))
    partitions = np.array_split(np.arange(len(data)),8)
    for step in range(start+1,end+1):
        rng=np.random.default_rng(args.seed+step)
        bucket=partitions[(step-1)%len(partitions)]
        sample=[data[i] for i in rng.choice(bucket,args.batch,replace=False)]
        tensors=collate(sample,"cuda")
        target=torch.as_tensor(np.concatenate([r.targets for r in sample]),device="cuda",dtype=torch.long)
        lr=args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup)
        opt.param_groups[0]["lr"]=lr
        opt.param_groups[1]["lr"]=lr*4
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores=scorer(net,tensors)
        loss=F.cross_entropy(scores,target)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(scorer.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        meters.append(loss.detach())
        if step<=start+3 or not step%100 or step==end:
            print("Choice step",step,"NLL",round(torch.stack(meters).mean().item(),5),"norm",round(float(norm),4),
                  "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,3),
                  "elapsed",round(monotonic()-clock,1),flush=True)
            meters.clear()
        if not step%args.save_every or step==end:
            snapshot(args,step,scorer,opt,spec,schedule)
        if not step%args.validate_every or step==args.steps:
            evaluate(net,scorer,alphabet,dev,step,args.margin)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("model","data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--extra",type=Path,nargs="*",default=[])
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--warmup",type=int,default=150)
    p.add_argument("--lr",type=float,default=.0005)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--cutoff",type=float,default=10.)
    p.add_argument("--margin",type=float,default=.65)
    p.add_argument("--save-every",type=int,default=500)
    p.add_argument("--validate-every",type=int,default=250)
    p.add_argument("--seed",type=int,default=74193)
    train(p.parse_args())
