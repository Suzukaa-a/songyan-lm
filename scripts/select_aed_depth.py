#!/usr/bin/env python3
"""Compare nested decoder depth choices on a fixed selection of training recordings.

Usage: python scripts/select_aed_depth.py --teacher experts/FireRed2 --speech pairedR4 --out depth.json
"""
import argparse
from pathlib import Path
import json
from time import monotonic
import numpy as np
import torch

from profile_aed_decoder import evaluate, classify
from songyan_omni.aed_transfer import AedGuide, aed_labels
from songyan_omni.unified_batches import SpeechStream


def training_audio(opts, guide):
    if opts.vectors:
        from train_mobile_aed_qat import Recordings, attach
        from songyan_omni.aed_quant import quantize_aed, restore_aed_vectors

        quantize_aed(guide.model, calibration=opts.calibration)
        restore_aed_vectors(guide.model, opts.vectors, opts.calibration)
        attach(guide, True)
        records = Recordings(opts.speech, opts.extension)
        rng = np.random.default_rng(30016)
        # Match language counts across candidates, without consulting any evaluation transcripts.
        groups = ("cmn", "csw", "en", "yue", "regional_cmn")
        selected = []
        count = opts.batch*opts.batches
        for k, lang in enumerate(groups):
            indices = [i for i in records.train if records.labels[i][2] == lang]
            selected.extend(rng.choice(indices, size=(count+k)//len(groups), replace=False))
        selected.sort(key=lambda i:len(records.pcm[i]))
        for offset in range(0, count, opts.batch):
            ids = selected[offset:offset+opts.batch]
            yield ([records.pcm[i] for i in ids], [records.labels[i][3] for i in ids],
                   [records.labels[i][2] for i in ids])
        return
    stream=SpeechStream(opts.speech, opts.batch,workers=6,seed=30016,hotwords=0.,silence=0.,
                        concat=.14,long_form=.16,speech_shares=dict(en=.30,cmn=.2,yue=.16,regional_cmn=.11,csw=.23))
    try:
        for _ in range(opts.batches):
            waves,texts,langs,_=stream.batch()
            yield waves,texts,langs
        print("Train counts",stream.counts,flush=True)
    finally:
        stream.close()


@torch.inference_mode()
def select(opts):
    start=monotonic()
    teacher=AedGuide(opts.teacher,torch.device("cuda"))
    dec=teacher.decoder
    batches=[]
    for waves,texts,langs in training_audio(opts,teacher):
        mem,_,mask=teacher.encode(waves)
        x,y=aed_labels(teacher.tokenizer,texts,mem.device)
        allowed=dec.ignored_target_position_is_0(x,dec.pad_id)
        h=dec.tgt_word_emb(x)*dec.scale+dec.positional_encoding(x)
        ref=teacher.predict(mem,mask,x).argmax(-1)
        if opts.vectors:
            groups = torch.tensor([[1.,float(l=="cmn"),float(l=="csw"),float(l=="en")]
                                   for l in langs],device=mem.device).T
        else:
            groups=torch.tensor([[1.,float(l=="en"),float(l=="yue"),float(len(w)>16*16000)]
                                 for l,w in zip(langs,waves,strict=True)],device=mem.device).T
        batches.append((h,mem,allowed,mask,y,ref,groups))
    keep=list(range(len(dec.layer_stack)))
    choices={}
    while len(keep)>=opts.limit:
        evidence=torch.zeros((len(keep)+1,4,4),device="cuda")
        for h,mem,allowed,mask,y,ref,groups in batches:
            seq=[h]
            for i in keep:
                seq.append(dec.layer_stack[i](seq[-1],mem,allowed,mask))
            evidence[-1] += groups@evaluate(classify(dec,seq[-1]),y,ref)
            if len(keep)==opts.limit:
                continue
            for j in range(1,len(keep)):
                state=seq[j]
                for i in keep[j+1:]:
                    state=dec.layer_stack[i](state,mem,allowed,mask)
                evidence[j]+=groups@evaluate(classify(dec,state),y,ref)
        summary=evidence[:,:,:3]/evidence[:,:,3:4].clamp_min(1)
        loss=summary[:,:,0]+.5*summary[:,:,2]
        cost=loss[:,0]*.65+loss[:,1]*.12+loss[:,2]*.11+loss[:,3]*.12
        if opts.vectors:
            # Rank by the reference transcript, with extra weight on Mandarin and code-switching.
            loss = summary[:,:,0]
            cost = loss[:,0]*.5 + loss[:,1]*.23 + loss[:,2]*.27
        j=int(cost[1:-1].argmin())+1 if len(keep)>opts.limit else None
        result=dict(keep=keep.copy(),loss=summary[-1].tolist(),remove=keep[j] if j else None)
        choices[str(len(keep))]=result
        opts.out.write_text(json.dumps(choices,indent=2))
        print("Keep",keep,"error",round(100*result["loss"][0][1],3),"change",
              round(100*result["loss"][0][2],3),"seconds",round(monotonic()-start),flush=True)
        if j is None:
            break
        keep.pop(j)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("teacher","speech","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--batch",type=int,default=20)
    p.add_argument("--batches",type=int,default=12)
    p.add_argument("--limit",type=int,default=3)
    p.add_argument("--vectors",type=Path)
    p.add_argument("--extension",type=Path)
    p.add_argument("--calibration",type=Path)
    select(p.parse_args())
