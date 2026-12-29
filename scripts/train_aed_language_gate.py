#!/usr/bin/env python3
"""Conservative Mandarin/English routing from the independent speech encoder.

Usage: python scripts/train_aed_language_gate.py fit --train review --extension mix --long passages \
    --cache frames --vectors step_001000.pt --calibration calEnc24.pt --out language.pt
       python scripts/train_aed_language_gate.py score --source FireRedASR2-AED --panels development \
    --vectors step_001000.pt --calibration calEnc24.pt --out language.pt
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from eval_aed_windows import recordings, slices
from train_long_aed import CachedSpeech, batches
from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide

# Each head asks whether there is evidence against using its specialist.
# Mixed and regional utterances therefore protect the main speech decoder.
OTHER, MANDARIN, ENGLISH = 0, 1, 2


def speech_class(lang,text):
    letters = re.search("[a-zA-Z]",text)
    han = re.search("[\u3400-\u9fff]",text)
    if lang == "cmn" and han and not letters:
        return MANDARIN
    if lang == "en" and letters and not han:
        return ENGLISH
    return OTHER


def language_family(lang):
    # An isolated Latin name is handled by the CTC evidence. The acoustic
    # classifier learns language variety without treating a name as a dialect.
    return {"cmn":MANDARIN, "en":ENGLISH, "regional_cmn":OTHER, "yue":OTHER}.get(lang,-1)


def script_evidence(text):
    visible = re.sub("<[^<>]+>","",text)
    han = len(re.findall("[\u3400-\u9fff]",visible))
    words = re.findall("[a-zA-Z]+",visible)
    if han>=32 and len(words)<=1:
        return MANDARIN
    if not han and sum(map(len,words))>=32:
        return ENGLISH
    return OTHER


def reading_evidence(tokenizer, ids):
    # Match the exported vocabulary. A detokenizer can fuse separate names or
    # split one English word when the CTC path contains a silence symbol.
    pieces = (tokenizer.dict[i] for i in ids if i)
    visible = "".join(t.replace(tokenizer.SPM_SPACE, " ").lower() for t in pieces if not t.startswith("<"))
    terms = re.findall("[a-z]+", visible)
    return (script_evidence(visible), len(re.findall("[\u3400-\u9fff]",visible)),
            len(terms), terms[0] if len(terms)==1 else "")


class LanguageGate(nn.Module):
    def __init__(self,width=64,*,family=False):
        super().__init__()
        self.family = family
        self.down = nn.Linear(1280,width)
        self.up = nn.Linear(width,2)

    def forward(self,x,lengths):
        if self.family:
            # Region and accent persist throughout a recording. Pool before
            # classifying so a single outlier cannot override the whole clip.
            valid = torch.arange(x.size(1),device=x.device)[None,:] < lengths[:,None]
            pooled = x.float().masked_fill(~valid[:,:,None],0).sum(1)/lengths[:,None]
            return self.up(F.silu(self.down(pooled)))
        return self.evidence(x, lengths)[0]

    def evidence(self, x, lengths):
        valid = torch.arange(x.size(1),device=x.device)[None,:] < lengths[:,None]
        frames = self.up(F.silu(self.down(x.float())))
        # An isolated foreign word must remain visible inside a long clause.
        score = frames.masked_fill(~valid[:,:,None],-torch.inf).logsumexp(1)
        return score-lengths[:,None].float().log(), frames


def gate_targets(y):
    return y[:,None] != torch.tensor([MANDARIN, ENGLISH],device=y.device)


def calibrate(scores, classes):
    wrong = gate_targets(classes)
    # Abstain on ambiguous recordings. The cutoff uses no benchmark data.
    return torch.stack([scores[wrong[:,k],k].quantile(.01,interpolation="lower")for k in range(2)])


def choose(scores, threshold):
    eligible=scores<threshold
    single = eligible.sum(-1)==1
    return (eligible.long().argmax(-1)+1)*single


def frame_batch(data,ids):
    lengths = data.lengths[ids]
    columns = torch.arange(int(max(lengths)),device=data.device)
    frames = torch.as_tensor(lengths,device=data.device)
    starts = torch.as_tensor(data.starts[ids],device=data.device)
    loc = starts[:,None]+columns[None,:]*(columns[None,:] < frames[:,None])
    return data.frames[loc],frames


def pair_recordings(x, n, labels):
    # Keep both full recordings. Replacing the opening frames can erase
    # the only foreign word without changing the training target.
    partner = torch.arange(len(n),device=x.device).roll(1)
    lengths = n+n[partner]
    columns = torch.arange(x.shape[1]*2,device=x.device)[None,:]
    second = columns>=n[:,None]
    source = torch.where(second,partner[:,None],torch.arange(len(n),device=x.device)[:,None])
    offset = torch.where(second,columns-n[:,None],columns)
    return x[source,offset.clamp_max(x.shape[1]-1)], lengths, labels|labels[partner]


def fit(args, spec):
    device=torch.device("cuda")
    data=CachedSpeech(args,device)
    y=[]
    for base in (args.train,args.extension,args.long):
        with gzip.open(base/"references.jsonl.gz","rt") as stream:
            y.extend(language_family(lang) if args.family else speech_class(lang,text)
                     for _,_,lang,text in map(json.loads,stream))
    y=np.asarray(y)
    rng=np.random.default_rng(args.seed)
    ids=rng.permutation(np.r_[data.short,data.long])
    # Include English, Cantonese and regional utterances in calibration.
    cut=len(ids)//20
    dev=np.r_[data.held,data.dev,ids[:cut]]
    ids=ids[cut:]
    if args.family:
        ids=ids[y[ids]>=0]
        dev=dev[y[dev]>=0]
    print("Speech classes",Counter(y[ids].tolist()),"reserved",Counter(y[dev].tolist()),flush=True)
    truth=torch.as_tensor(y,device=device)
    model=LanguageGate(family=args.family).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02,fused=True)
    order=batches(ids,data.lengths,args.batch,args.seed)
    started=monotonic()
    for step in range(1,args.steps+1):
        rows=next(order)
        x,n=frame_batch(data,rows)
        labels=gate_targets(truth[rows])
        # Pair recordings to teach the gate that one switch is enough to keep
        # the general decoder, even when the rest of the speech is monolingual.
        if not args.family and step%3==0 and len(rows)>1:
            x,n,labels=pair_recordings(x,n,labels)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x,n)
        loss=F.binary_cross_entropy_with_logits(logits,labels.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step%200==0 or step==args.steps:
            print("Fit",step,round(float(loss),5),"time",round(monotonic()-started,1),flush=True)
    model.eval()
    with torch.no_grad():
        dev=dev[np.argsort(data.lengths[dev])]
        preds=torch.cat([model(*frame_batch(data,dev[i:i+args.batch]))for i in range(0,len(dev),args.batch)])
        cutoff=calibrate(preds,truth[dev])
        routes=choose(preds,cutoff)
        table=torch.bincount(3*truth[dev]+routes,minlength=9).view(3,3)
        print("Rows true, columns selected: other Mandarin English",table.tolist(),cutoff.tolist(),flush=True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    torch.save(dict(spec=spec,weights=model.state_dict(),threshold=cutoff,seed=args.seed,steps=args.steps,
                    batch=args.batch,train=args.train.name,extension=args.extension.name,long=args.long.name,
                    optimizer=optimizer.state_dict()),args.out)
    print("Saved",args.out,args.out.stat().st_size,flush=True)


@torch.inference_mode()
def score(args,spec):
    device=torch.device("cuda")
    guide=AedGuide(args.source,device)
    quantize_aed(guide.model,calibration=args.calibration)
    restore_aed_vectors(guide.model,args.vectors,args.calibration)
    enable_aed_activation8(guide.model)
    state=torch.load(args.out,map_location=device,weights_only=True)
    if state["spec"]!=spec:
        raise ValueError("Select the matching acoustic encoder")
    model=LanguageGate(family=args.family).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    for name in args.suites:
        pool=[]
        for idx,path in recordings(args.panels,name):
            wave,rate=sf.read(path,dtype="float32")
            if wave.ndim!=1 or rate!=16000:
                raise ValueError("Expected 16 kHz mono speech")
            for j,pcm in enumerate(slices(wave,35)):
                pool.append((idx,j,pcm))
        pool.sort(key=lambda item:len(item[2]))
        result=[]
        scripts=[]
        counts, terms, names = [], [], []
        for start in range(0,len(pool),args.batch):
            memory,n,_=guide.encode([row[2] for row in pool[start:start+args.batch]])
            result.append(model(memory,n.flatten()))
            if args.family:
                tokens=guide.model.ctc.ctc_lo(memory).argmax(-1).cpu()
                for row,count in zip(tokens,n.flatten().tolist(),strict=True):
                    ids=row[:count].unique_consecutive()
                    vote, han, nr, word = reading_evidence(guide.tokenizer,ids.tolist())
                    scripts.append(vote)
                    if args.diagnostics:
                        counts.append(han)
                        terms.append(nr)
                        names.append(word)
        logits=torch.cat(result)
        routes=choose(logits,state["threshold"])
        if args.family:
            votes=torch.as_tensor(scripts,device=device)
            routes=routes*(routes==votes)
        idx,part,audio=zip(*pool)
        stem = args.diagnostics or args.out.stem
        dest=args.panels/f"{stem}_{name}.npz"
        extra = dict(han=counts, terms=terms, single=names) if args.diagnostics else {}
        np.savez_compressed(dest,ids=idx,piece=part,frames=list(map(len,audio)),risk=logits.cpu().numpy(),
                            threshold=state["threshold"].cpu().numpy(),routes=routes.cpu().numpy(),
                            scripts=np.asarray(scripts,dtype=np.int8), **extra)
        print("Detected",name,len(pool),torch.bincount(routes,minlength=3).tolist(),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(required=True,dest="command")
    for name in ("fit","score"):
        s=cmd.add_parser(name)
        keys=("vectors","calibration","out")
        keys+=("train","extension","long","cache")if name=="fit"else("source","panels")
        for k in keys:
            s.add_argument("--"+k,type=Path,required=True)
        s.add_argument("--batch",type=int,default=48 if name=="fit"else 10)
        s.add_argument("--seed",type=int,default=80629)
        s.add_argument("--family",action="store_true",help="Require agreement of acoustic language and CTC script")
        if name=="fit":
            s.add_argument("--steps",type=int,default=4000)
        else:
            s.add_argument("--diagnostics",help="Write a separate report of isolated Latin words in Mandarin speech")
            s.add_argument("--suites",nargs="+",default=["natural","naturalEnglish","dialogue"])
    args=p.parse_args()
    if getattr(args, "diagnostics", None) and not args.family:
        p.error("Word diagnostics require --family")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    spec=dict(encoder="/".join(args.vectors.parts[-2:]),calibration=args.calibration.name)
    if args.family:
        spec["family"]=True
    (fit if args.command=="fit"else score)(args,spec)
