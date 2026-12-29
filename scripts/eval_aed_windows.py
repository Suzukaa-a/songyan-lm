#!/usr/bin/env python3
"""Measure duration, quantization, and acoustic routing on the same unlabelled PCM.

Usage: python scripts/eval_aed_windows.py --panels development --source FireRedASR2-AED \
    --vectors step_001000.pt --calibration cal.pt --label Phone --suites natural dialogue
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import json
import re

import numpy as np
import soundfile as sf
import torch

from prepare_commute_audio import CONDITIONS, excerpts
from songyan_omni.aed_quant import quantize_aed, restore_aed_vectors
from songyan_omni.aed_transfer import AedGuide, reuse_audio as _reuse_audio
from train_mobile_aed_qat import attach


def slices(pcm, seconds):
    """Mirror the quiet 80 ms cut used by the mobile decoder."""
    maximum = seconds*16000
    radius = min(2, seconds // 4) * 16000
    span = min(30 * 16000, maximum - radius)
    while len(pcm)>maximum:
        center = len(pcm)//(1+(len(pcm)-1)//span)
        where = np.arange(center - radius, center + radius + 1, 160)
        blocks = np.lib.stride_tricks.sliding_window_view(pcm,1280)[where-640]
        cut = int(where[np.einsum("ij,ij->i",blocks,blocks).argmin()])
        yield pcm[:cut]
        pcm = pcm[cut:]
    yield pcm


def recordings(folder, name, condition=None):
    if condition:
        panel = folder/name
        ids = np.load(panel/"ids.npy",allow_pickle=False)
        return list(zip(ids.tolist(),excerpts(panel,condition),strict=True))
    if name == "natural":
        return [(int(p.stem[6:]), p) for p in sorted((folder/name).glob("voice_*.flac"))]
    if name == "naturalEnglish":
        files = json.loads((folder/name/"selected.json").read_text())
        return [(i,folder/name/f)for i,(f,_,_)in enumerate(files)]
    root = folder/("csd_dev" if name=="dialogue" else "csd_replies")
    if name == "replies":
        # Only 1–8 second clips were extracted. The duration index also
        # includes longer recordings that are absent from this directory.
        selected = json.loads((root/"short.json").read_text())
        return [(int(i), root/f"clip_{int(i):05d}.wav") for i, _ in selected]
    files = json.loads((root/"sizes.json").read_text())
    return [(int(i),root/f"clip_{int(i):05d}.wav") for i,n in files.items()
            if n>560000]


def waveform(source):
    if isinstance(source,np.ndarray):
        return source
    audio,rate = sf.read(source,dtype="float32")
    if rate!=16000 or audio.ndim!=1:
        raise ValueError("Expected original mono 16 kHz PCM")
    return audio


def recognize(guide, waves, beam):
    memory, frames, mask = guide.encode(waves)
    ctc = guide.model.ctc.ctc_lo(memory).argmax(-1)
    with torch.no_grad(), _reuse_audio(guide.decoder):
        results = guide.decoder.batch_beam_search(memory, mask, beam_size=beam, nbest=1,
                                                 softmax_smoothing=1.25, length_penalty=.6)
    for row,n,(hyp,) in zip(ctc,frames.tolist(),results,strict=True):
        ids = row[:n].unique_consecutive()
        rough = guide.tokenizer.detokenize(ids[ids!=0].tolist())
        words = guide.tokenizer.detokenize(hyp["yseq"].tolist())
        yield re.sub("<blank>|<sil>", "", words).lower().strip(), re.sub("<[^<>]+>", "", rough)


def join(parts):
    text = ""
    for s in parts:
        if text and s and text[-1].isascii() and text[-1].isalnum() and s[0].isascii() and s[0].isalnum():
            text += " "
        text += s
    return text


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    guide = AedGuide(args.source,torch.device("cuda"))
    if args.calibration:
        quantize_aed(guide.model,calibration=args.calibration)
        if args.vectors:
            restore_aed_vectors(guide.model,args.vectors,args.calibration)
        attach(guide,True)
        if args.adapter:
            from songyan_omni.aed_adaptation import load_speech_adapter
            load_speech_adapter(guide.model,args.adapter,args.vectors,args.calibration)
    started = monotonic()
    for suite in args.suites:
        items = recordings(args.panels,suite,args.condition)
        if not items:
            raise ValueError(f"No original audio found in {suite}")
        order = np.random.default_rng(71852).permutation(len(items))
        dest = args.panels/"windows24"/args.label
        if args.condition:
            dest = dest/args.condition
        dest.mkdir(exist_ok=True,parents=True)
        for first in range(0,len(items),args.chunk):
            final = dest/f"{suite}_{first:05d}.npz"
            if final.exists():
                continue
            utterances, clips, ids, sizes = [], [], [], []
            for pos in order[first:first+args.chunk]:
                j,path = items[pos]
                audio = waveform(path)
                ids.append(j)
                sizes.append(len(audio))
                utterances.append([])
                for block in slices(audio,args.window):
                    clips.append((len(utterances)-1,len(utterances[-1]),block))
                    utterances[-1].append(None)
            clips.sort(key=lambda rec:len(rec[2]))
            routed = 0
            for offset in range(0,len(clips),args.batch):
                batch = clips[offset:offset+args.batch]
                rows = recognize(guide,[x for _,_,x in batch],args.beam)
                for (i,j,x),(text,rough) in zip(batch,rows,strict=True):
                    en = int(len(x)>=240000 and len(re.findall("[a-zA-Z]",rough))>=32
                             and not re.search("[\u3400-\u9fff]",rough))
                    utterances[i][j] = (text,en)
                    routed += en
            words = [join(t for t,_ in row) for row in utterances]
            tmp = final.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f,ids=ids,sizes=sizes,words=words,
                                    english=[sum(e for _,e in row) for row in utterances],
                                    pieces=list(map(len,utterances)),beam=args.beam,window=args.window)
            tmp.replace(final)
            print("Window",args.label,suite,first+len(words),"parts",len(clips),"routed",routed,
                  "elapsed",round(monotonic()-started,1),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("source","panels","calibration","vectors"):
        p.add_argument("--"+key,type=Path,required=key in ("source","panels"))
    p.add_argument("--label",required=True)
    p.add_argument("--condition",choices=CONDITIONS)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--suites",nargs="+",choices=("natural","naturalEnglish","dialogue","replies"),required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--chunk",type=int,default=80)
    p.add_argument("--window",type=int,choices=range(6,36),default=35)
    p.add_argument("--beam",type=int,choices=(1,2,3,4),default=3)
    args=p.parse_args()
    if args.vectors and not args.calibration:
        p.error("Use the calibration paired with these vectors")
    if args.adapter and not args.vectors:
        p.error("Select the acoustic checkpoint used to train this decoder update")
    run(args)
