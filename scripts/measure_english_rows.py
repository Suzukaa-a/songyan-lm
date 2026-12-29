#!/usr/bin/env python3
"""Measure vocabulary transfer on held-out speakers using the deployed English weight precision.

Usage: python scripts/measure_english_rows.py --model experts/cohere2nano --tokenizer pool/tokenizer.json \
    --data sourceDev --parliament /dev/shm/songyan/parliament --search wordRisk \
    --update reportedEnglish/step_004800.pt --out rowTransfer
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from export_attention_english import piece_table
from profile_conformer_speech import development
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.english_risk import mobile_base
from songyan_omni.english_rows import frequencies, assign_rows, retain_english
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from train_english_distillation import restore_branch
from train_speech_bridge import REVISION, TranscriptionGuide


@torch.inference_mode()
def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True,exist_ok=True)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    guide = TranscriptionGuide(args.model)
    pieces = piece_table(guide.processor.tokenizer)
    counts,n = frequencies(args.search,REVISION)
    if n!=args.size:
        raise ValueError("Use all of the designated training recordings to allocate rows")
    total = sum(counts[i] for i,p in enumerate(pieces) if p)
    masks = {}
    for spare in args.budgets:
        rows,extra = assign_rows(tok,pieces,counts,spare)
        mask = torch.ones(len(pieces), device="cuda",dtype=torch.bool)
        mask[list(rows)] = False
        masks[spare] = mask
        print("Speech rows",spare,len(rows),len(extra),"coverage",
              round(sum(counts[i] for i in rows if pieces[i])/total,6),flush=True)
    if args.audit:
        # Keep the same training-only assignment throughout. Extra probes
        # distinguish missing spellings from broken byte or punctuation paths.
        ascii_mask = torch.tensor([bool(s) and not s.isascii() for s in pieces], device="cuda")
        masks["ascii"] = ascii_mask
        masks["observed"] = torch.tensor([bool(s) and not counts[i] for i,s in enumerate(pieces)], device="cuda")
        masks["deployed"] = torch.tensor([not retain_english(s,counts[i])
                                         for i,s in enumerate(pieces)], device="cuda")
        for label,mask in masks.items():
            print("Allowed",label,(~mask).sum().item(),flush=True)
        excluded = {k:m.cpu().numpy() for k,m in masks.items()}
        audit = defaultdict(Counter)
        omitted = defaultdict(Counter)
    mobile_base(guide.net.model)
    cases = development(args)
    results = defaultdict(list)
    for long_form in (False,True):
        if long_form:
            restore_branch(guide.net.model,args.update)
        chunk = [r for r in cases if (len(r[0][0])>=15*16000)==long_form]
        for i in range(0,len(chunk),args.batch):
            rows = chunk[i:i+args.batch]
            query = guide.inputs([r[0][0] for r in rows])
            memory,_ = guide.reference(query,0)
            def predict():
                ids = guide.net.generate(encoder_outputs=memory, decoder_input_ids=query.decoder_input_ids,
                                         attention_mask=query.attention_mask, max_length=256)
                text = guide.processor.decode(ids, skip_special_tokens=True,
                                              audio_chunk_index=query.audio_chunk_index)
                return text,ids[:,query.decoder_input_ids.shape[1]:].tolist()
            base,tokens = predict()
            variants = [base]
            streams = []
            for mask in masks.values():
                def restrict(_,inputs,scores):
                    return scores.masked_fill(mask,-torch.inf)
                with guide.net.proj_out.register_forward_hook(restrict):
                    hyps,generated = predict()
                    variants.append(hyps)
                    streams.append(generated)
            scores = []
            for ((_,ref,lang,key),_),hyps in zip(rows,zip(*variants,strict=True),strict=True):
                results[key].append([100*compute_normalized_mer(ref,h,lang=lang,yue_semantic_parity=False)
                                      for h in hyps])
                scores.append(results[key][-1])
            if args.audit:
                for j,((_,ref,lang,key),_) in enumerate(rows):
                    original = tokens[j]
                    if 3 in original:
                        original = original[:original.index(3)]
                    for k,(label,stream) in enumerate(zip(masks,streams,strict=True)):
                        s = stream[j]
                        stopped = 3 in s
                        if stopped:
                            s = s[:s.index(3)]
                        missed = [t for t in original if excluded[label][t]]
                        d = scores[j][k+1] - scores[j][0]
                        audit[key,label].update(n=len(original),removed=len(missed),affected=int(bool(missed)),
                                                degraded=int(d>0),unexplained=int(not missed and d>0),
                                                extreme=int(d>=25),truncated=int(not stopped),
                                                elongated=int(len(s)>1.5*len(original)+4))
                        if missed:
                            omitted[key,label][missed[0]] += 1
            if i%(args.batch*8)==0:
                print("Development",long_form,i+len(rows),len(chunk),round(monotonic()-start,1),flush=True)
    for name,values in sorted(results.items()):
        data = np.array(values)
        d = data[:,1:]-data[:,:1]
        print("Mapped",name,len(data),"mean",data.mean(0).round(4).tolist(),
              "better",(d<0).sum(0).tolist(),"worse",(d>0).sum(0).tolist(),flush=True)
    if args.audit:
        for (k,label),counts_by_key in audit.items():
            print("Missing",k,label,dict(counts_by_key),
                  [(t,pieces[t],ct) for t,ct in omitted[k,label].most_common(5)],flush=True)
    np.savez(args.out/"development.npz",**results)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("model","tokenizer","data","parliament","search","update","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--size",type=int,default=30724)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--limit",type=int,default=144)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--budgets",type=int,nargs="+",default=[0,1288])
    run(p.parse_args())
