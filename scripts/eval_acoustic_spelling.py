#!/usr/bin/env python3
"""Score phonetic corrections on a frozen recognition pass, without feeding the reference to the model.

Usage: python scripts/eval_acoustic_spelling.py --pool pool --acoustic sense_small --source experts/funCTC \
    --base turnRouted/step_001400.pt --frozen-route temporalRoute/step_002000.pt phraseDepth/step_007500.pt \
    --duration activeDepth/step_001000.pt --model experts/csc --checkpoint spokenChoice/step_001000.pt \
    --dev /dev/shm/songyan/zhValidation --fleurs /dev/shm/songyan/fleurs --speech variedRouteSpeech
For measured native transcripts, replace development inputs with --golden public_eval --decisions verdict/nativeAttentionM
and --out verdict/acousticSpelling. The scoring pass uses floating-point acoustic alternatives.
"""
from argparse import ArgumentParser
from collections import defaultdict, Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from analyze_unified_csw import align
from audit_local_route import prefix
from audit_reading_fusion import spellings
from collect_phonetic_evidence import batches, development, selection
from eval_ctc_refinement import write_predictions
from train_shared_readout import fixed_speech
from train_spoken_spelling import SpellingUpdates, frame, wordpieces, collate, apply_updates
from validate_fleurs import comparison_text, entries
from songyan_omni.data_utils import compute_normalized_mer, to_simplified
from songyan_omni.golden import load_clips
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.speech_mode import EarlySpeechMode


def overlay(draft, choices, text):
    """Keep only alternatives aligned to unchanged words of the existing transcript."""
    simplified = to_simplified(text)
    if simplified == draft:
        return choices
    if len(simplified)!=len(text):
        return [{} for _ in text]
    pos, _, _ = align(simplified, draft)
    return [choices[j] if j is not None and draft[j]==c else {} for c,j in zip(simplified,pos,strict=True)]


def validation(args):
    exclude = {comparison_text(t) for _, t, _ in entries(args.fleurs/"cmn_hans_cn").values()}
    examples = sorted(development(args.dev,exclude),key=lambda row:len(row[0]))
    yield from batches(None,examples)
    exclude.update(comparison_text(row[1]) for row in examples)
    for folder in args.speech:
        cases = selection(folder/"dev.jsonl",exclude,allow_mixed=True)
        for group in batches(folder,cases):
            yield [(wave,text,folder.name+"_"+lang,source) for wave,text,lang,source in group]


def eligible(text, posterior):
    _, _, english, cantonese = posterior
    # The mixed expert also handles spontaneous Mandarin. Its activation
    # alone is not evidence of a switch to a different language.
    return (english < .2 and cantonese < .5 and
            sum("一"<=c<="鿿" for c in text)>=8)


@torch.inference_mode()
def collect(args, clips):
    gate = EarlySpeechMode.restore(torch.load(args.frozen_route[0],weights_only=True,map_location="cpu")).cuda().eval()
    if args.golden:
        original = {(r["split"],r["id"]):r["hyp"] for r in map(json.loads,(args.decisions/"predictions.jsonl").open())}
        ordered = sorted(clips,key=lambda c:c.seconds)
        stream = ([(c.load(),None,c.split,c.uid) for c in ordered[i:i+24]] for i in range(0,len(clips),24))
    else:
        stream = validation(args)
    with fixed_speech(args) as draft, prefix(draft,gate.depth) as captured:
        for samples in stream:
            captured.clear()
            z, lengths, _, _ = acoustic_forward(draft,[e[0] for e in samples])
            x,mask = captured
            valid = mask[:,0,4:].float()
            posterior = gate.local_scores(x,mask,40).softmax(-1)
            posterior = ((posterior*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)).tolist()
            values, indices = z.log_softmax(-1).topk(8,dim=-1)
            indices[...,0] = z.argmax(-1)
            for (wave,ref,group,key), n, ids, weights, probs in zip(samples,lengths,indices.tolist(),values.tolist(),posterior,strict=True):
                text, alts = spellings(draft.speech.pieces,ids[:n],weights[:n])
                if args.golden:
                    fixed = original[group,key]
                    alts = overlay(text,alts,fixed)
                    text = fixed
                yield group,key,text,alts,probs,ref
            del z, values, indices


@torch.inference_mode()
def review(args, items, ckpt):
    from transformers import BertForMaskedLM
    alphabet = wordpieces(args.model/"vocab.txt")
    vocab = {v:i for i,v in enumerate(alphabet)}
    net = BertForMaskedLM.from_pretrained(args.model,local_files_only=True,weights_only=True,dtype=torch.bfloat16).eval().cuda()
    z = torch.load(ckpt, weights_only=True,map_location="cpu")
    model = SpellingUpdates(net,z["spec"]["rank"],vocab["[MASK]"]).cuda().eval()
    model.load_state_dict(z["model"])
    selected = []
    text = [row[2] for row in items]
    for i,(_,_,hyp,alts,prob,_) in enumerate(items):
        if not eligible(hyp,prob):
            continue
        encoded = frame(vocab,hyp,alts,args.cutoff)
        if len(encoded.positions):
            selected.append((i,encoded))
    selected.sort(key=lambda pair:len(pair[1].tokens))
    for start in range(0,len(selected),48):
        batch=selected[start:start+48]
        inputs=[v for _,v in batch]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores=model(net,collate(inputs,"cuda")).float().cpu()
        for (i,item),cost in zip(batch,scores.split([len(v.positions) for v in inputs]),strict=True):
            text[i] = apply_updates(text[i],cost.numpy(),item,alphabet,args.margin)
    return text


def run(args):
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_float32_matmul_precision("high")
    t0=monotonic()
    clips=load_clips(args.golden) if args.golden else None
    items=list(collect(args,clips))
    print("Spelling gate",dict(Counter(r[0]for r in items if eligible(r[2],r[4]))),flush=True)
    for ckpt in args.checkpoint:
        fixed=review(args,items,ckpt)
        if args.golden:
            changed={(r[0],r[1]):(v,r[2]!=v) for r,v in zip(items,fixed,strict=True)}
            ordered=[changed[c.split,c.uid]for c in clips]
            write_predictions(args.out,clips,[v[0]for v in ordered],[dict(corrected=v[1]) for v in ordered],
                              monotonic()-t0)
            print("Frozen decisions",ckpt,sum(v[1]for v in ordered),flush=True)
        else:
            groups=defaultdict(list)
            for row,h in zip(items,fixed,strict=True):
                g,_,base,_,_,target=row
                lang="yue" if g.endswith("_yue") else "cmn"
                groups[g].append([100*compute_normalized_mer(target,t,lang=lang,yue_semantic_parity=False) for t in (base,h)])
            for name,rows in groups.items():
                a=np.asarray(rows)
                delta=a[:,1]-a[:,0]
                print("Filtered",ckpt,name,len(a),a.mean(0).round(4).tolist(),int((delta<0).sum()),int((delta>0).sum()),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("pool","acoustic","source","base","duration","model","golden","decisions","out","dev","fleurs"):
        p.add_argument("--"+name,type=Path,required=name in ("pool","acoustic","source","base","duration","model"))
    p.add_argument("--speech",nargs="+",type=Path)
    p.add_argument("--frozen-route",nargs=2,type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,nargs="+",required=True)
    p.add_argument("--margin",type=float,default=.65)
    p.add_argument("--cutoff",type=float,default=10.)
    args=p.parse_args()
    if args.golden:
        if not (args.decisions and args.out and len(args.checkpoint)==1):
            p.error("Final scoring requires one fixed model, stored predictions and an output directory")
    elif not (args.dev and args.fleurs and args.speech):
        p.error("Supply recordings for development")
    run(args)
