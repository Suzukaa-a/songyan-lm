#!/usr/bin/env python3
"""Evaluate speech-only CTC rescoring on a fixed set of attention hypotheses.

Usage: python scripts/compare_aed_beams.py --source FireRedASR2-AED --calibration cal.pt \
    --vectors step_001000.pt --panels development --out beams
"""
from argparse import ArgumentParser
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from prepare_commute_audio import excerpts
from songyan_omni.aed_quant import quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide
from train_mobile_aed_qat import attach


def score_ctc(scores, frames, targets, sizes, beam):
    # Restrict the loss to the symbols actually visited by a path. Preserve
    # the original softmax normalizer over the entire acoustic alphabet.
    symbols, remap = torch.unique(torch.cat([targets.flatten().new_zeros(1),targets.flatten()]),
                                  sorted=True,return_inverse=True)
    emission = scores.index_select(-1,symbols).repeat_interleave(beam,0)
    blank = (scores[:,:,0]*(torch.arange(scores.size(1),device=scores.device)[None,:]<frames[:,None])).sum(1)
    logp = -F.ctc_loss(emission.transpose(0,1).contiguous(),remap[1:].view_as(targets),
                       frames.repeat_interleave(beam),sizes,blank=0,reduction="none")
    return logp.view(-1,beam), blank


def proposals(engine, waves, beam):
    enc, frames, mask = engine.encode(waves)
    dec = engine.decoder
    rows = dec.batch_beam_search(enc, mask, beam_size=beam, nbest=beam,
                                 softmax_smoothing=1.25, length_penalty=.6)
    seqs = [x["yseq"] for row in rows for x in row]
    sizes = torch.tensor([len(x) for x in seqs],device=enc.device)
    padded = torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True,padding_value=0).long()
    ctc = engine.model.ctc.ctc_lo(enc).float().log_softmax(-1)
    likelihood, blank = score_ctc(ctc,frames,padded,sizes,beam)
    prefix = F.pad(padded, (1,0), value=dec.sos_id)
    target = F.pad(padded,(0,1)).scatter_(1,sizes[:,None],dec.eos_id)
    output = engine.predict(enc.repeat_interleave(beam,0),mask.repeat_interleave(beam,0),prefix)
    lp = (output.float()*.8).log_softmax(-1).gather(-1,target.unsqueeze(-1)).squeeze(-1)
    valid = torch.arange(lp.size(1),device=enc.device)[None,:]<=sizes[:,None]
    aed = (lp*valid).sum(1).view(-1,beam)
    penalty = ((5+sizes.view(-1,beam).float())/6)**.6
    # Reconsider only the original beams, leaving an empty input at the
    # attention decoder's discretion when CTC has no alignable path.
    joint = aed/penalty + .25*likelihood/penalty[:,:1]
    index = joint.argmax(1)
    ids = padded.cpu().tolist()
    texts = [re.sub(r"<blank>|<sil>","",engine.tokenizer.detokenize(tokens[:n])).strip().lower()
             for tokens,n in zip(ids,sizes.tolist(),strict=True)]
    words = np.asarray(texts).reshape(-1,beam)
    return dict(words=words,chosen=index.cpu().numpy(),aed=aed.cpu().numpy(),
                frames=frames.cpu().numpy(),ctc=likelihood.cpu().numpy(),blank=blank.cpu().numpy(),
                lengths=sizes.view(-1,beam).cpu().numpy())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    guide=AedGuide(args.source,torch.device("cuda"))
    quantize_aed(guide.model,calibration=args.calibration)
    restore_aed_vectors(guide.model,args.vectors,args.calibration)
    if args.activation:
        attach(guide,True)
    args.out.mkdir(exist_ok=True,parents=True)
    t=monotonic()
    for suite, conditions in [("ambient24",("original","opus12")),
                              ("street24",("original","metro5opus12","road5opus12")),
                              ("car24",("original","close"))]:
        for c in conditions:
            audio=excerpts(args.panels/suite,c)
            rows=np.random.default_rng(71852).permutation(len(audio))[:args.limit]
            for first in range(0,len(rows),192):
                dest=args.out/f"{suite}_{c}_{first:05d}.npz"
                if dest.exists():
                    continue
                block=rows[first:first+192]
                ids=block[np.argsort([len(audio[i])for i in block],kind="stable")]
                x=[proposals(guide,[audio[i] for i in ids[s:s+args.batch]],args.beam)
                   for s in range(0,len(ids),args.batch)]
                batch={k:np.concatenate([b[k] for b in x]) for k in x[0]}
                tmp=dest.with_suffix(".part")
                with tmp.open("wb")as f:
                    np.savez_compressed(f,ids=ids,sizes=[len(audio[i])for i in ids],**batch)
                tmp.replace(dest)
                print("Compared",suite,c,first+len(ids),"changed",int((batch["chosen"]>0).sum()),
                      "elapsed",round(monotonic()-t,1),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("panels","source","calibration","vectors","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--beam",type=int,default=4)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--activation",action="store_true")
    p.add_argument("--limit",type=int)
    run(p.parse_args())
