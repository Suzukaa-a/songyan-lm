#!/usr/bin/env python3
"""Measure how much CTC supervision conflicts with already correct recognition.

Usage: python scripts/audit_prefix_supervision.py --pool pool --acoustic sense_small --speech readSpeech
"""
import argparse
from collections import defaultdict, Counter
from itertools import groupby
from pathlib import Path

import torch
from torch.nn import functional as F

from songyan_omni.ctc_equivalence import spoken_word_starts
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.spoken_prefix import SpeechSequence
from songyan_omni.unified_batches import SpeechStream
from train_deliberation import load_models
from train_long_speech import heldout


def score_target(logits, labels, times):
    ids = torch.tensor([t for row in labels for t in row], device=logits.device, dtype=torch.long)
    return F.ctc_loss(logits.transpose(0,1), ids, times, list(map(len,labels)), reduction="none")


@torch.no_grad()
def check(model, data, result, name):
    waves, texts, languages, groups = zip(*data, strict=True)
    audio, sizes, _, _ = model.audio(waves, sound=False)
    s = model.s
    predicted = s.decode(audio, sizes)
    targets, keep = s.targets([spoken_word_starts(t) for t in texts], sizes)
    if not keep:
        return
    eq = s.equivalent
    times = [sizes[i] for i in keep]
    sequences = [[c for c,_ in groupby(row[:n]) if c] for row,n in
                 zip(model.classes[audio[keep].argmax(-1)].tolist(), times, strict=True)]
    lp = eq.merge(audio[keep]).log_softmax(-1)
    canonical = score_target(lp, targets, times)
    matched = score_target(lp, sequences, times)
    for j,i in enumerate(keep):
        reference = tokenize_for_mer(texts[i], lang=languages[i])
        hypothesis = tokenize_for_mer(predicted[i], lang=languages[i])
        exact = reference == hypothesis
        mismatch = int(sequences[j] != targets[j])
        row = result[name, groups[i]]
        row.update(clips=1, exact=int(exact), disagree=int(exact)*mismatch,
                   nll=canonical[j].item(), perfect_loss=canonical[j].item()*exact,
                   avoidable=max(0.,(canonical[j]-matched[j]).item())*exact,
                   tokens=len(targets[j]), matched_tokens=len(targets[j])*int(exact))
    for i in set(range(len(waves)))-set(keep):
        result[name, groups[i]]["skipped"] += 1


def run(args):
    draft = load_models(args.pool,args.acoustic)
    model = SpeechSequence(draft,128)
    totals = defaultdict(Counter)
    stream = SpeechStream(args.speech,30,seed=195301,workers=6,silence=.06,hotwords=0.,concat=.16,
                          long_form=.23,limit_seconds=34.,dense_csw=.2,
                          speech_shares=dict(cmn=22,csw=23,en=31,regional_cmn=6,yue=18))
    try:
        for i in range(args.batches):
            waves,texts,languages,_ = stream.batch()
            subset = [(w,t,k,r[0]["group"]) for w,t,k,r in zip(
                waves,texts,languages,stream.current_records,strict=True) if r and t.strip()]
            if subset:
                check(model,subset,totals,"train")
            if (i+1)%50==0:
                print("Batches",i+1,flush=True)
        held = [p for p in heldout(args.speech, args.dev) if p[-1]!="quiet" and p[1].strip()]
        for i in range(0,len(held),24):
            check(model,held[i:i+24],totals,"dev")
    finally:
        stream.close()
        draft.close()
    for name in ("train","dev"):
        totals[name,"all"]=sum((v for k,v in totals.items() if k[0]==name), Counter())
    print("sample group n skipped exact different_ids exact_nll_per_token total_nll_per_token loss_on_correct_pct avoidable_pct")
    for (name,group),r in sorted(totals.items()):
        print(name,group,r["clips"],r["skipped"],r["exact"],r["disagree"],
              round(r["perfect_loss"]/max(r["matched_tokens"],1),3),round(r["nll"]/max(r["tokens"],1),3),
              round(100*r["perfect_loss"]/max(r["nll"],.01),1),round(100*r["avoidable"]/max(r["nll"],.01),1),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("pool","speech","acoustic"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--batches",type=int,default=220)
    p.add_argument("--dev",type=int,default=270)
    run(p.parse_args())

