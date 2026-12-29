#!/usr/bin/env python3
"""Apply a fixed keyboard review policy to unprompted transcripts with acoustic support.

Usage: python scripts/eval_keyboard_review.py --experiment lectureTransfer --golden public_eval \
  --base verdict/nativeAttentionM --cache frozenSpeech.jsonl --out verdict/keyboardReplay --causal
For a learned correction pass, replace --causal with --checkpoint pairedReading/step_NNNNNN.pt.
The cached CTC evidence uses the floating-point recognizer and must stay on the evaluation host.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch

from eval_acoustic_spelling import collect, eligible
from eval_ctc_refinement import write_predictions
from songyan_omni.data_utils import to_simplified
from songyan_omni.golden import load_clips
from songyan_omni.keyboard_review import AcousticReview, KeyboardReview
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from train_keyboard_review import Cases, keyboard
from train_switch_density import setup


def load_evidence(args,clips):
    settings = setup(args.experiment)
    settings.golden = args.golden
    settings.decisions = args.base
    if args.duration:
        settings.duration = args.duration
    identity = [str(args.base),str(settings.base),str(settings.duration),str(args.golden)]
    if not args.cache.exists():
        temp = args.cache.with_suffix(".partial")
        with temp.open("w") as f:
            print(json.dumps(identity),file=f)
            for split,key,hyp,alts,probs,_ in collect(settings,clips):
                text = to_simplified(hyp)
                if len(hyp)!=len(text) or not eligible(text,probs):
                    alts = []
                    text = hyp
                print(json.dumps([split,key,hyp,text,alts],ensure_ascii=False),file=f)
        temp.replace(args.cache)
    with args.cache.open() as f:
        if json.loads(next(f))!=identity:
            raise ValueError("Use the acoustic alternatives from the same recognition pass")
        results = {(s,k):(raw,text,choices) for s,k,raw,text,choices in map(json.loads,f)}
    return settings.pool,[results[c.split,c.uid] for c in clips]


def reassemble(before,working,answer):
    return "".join(z if y!=z else x for x,y,z in zip(before,working,answer,strict=True))


def typed(pool,items):
    from probe_typed_speech import evidence, rerank
    tok = SongyanUnifiedTokenizer.load(pool/"tokenizer.json")
    net = MobileModel.from_checkpoint(pool/"keyboard.pt",tok).eval().to("cuda",dtype=torch.bfloat16)
    values = evidence(net,tok,[(text,options) for _,text,options in items],64,"cuda")
    return [rerank(text,alts,.5,1.,2.,1) for (_,text,_),alts in zip(items,values,strict=True)]


def paired(args,pool,items):
    net,tok,table = keyboard(pool)
    state = torch.load(args.checkpoint,weights_only=True,map_location="cpu")
    acoustic = state["spec"]["mode"]=="acoustic_options"
    cls = AcousticReview if acoustic else KeyboardReview
    model = cls(net,state["spec"]["rank"]).cuda().eval()
    model.load_state_dict(state["model"])
    plan = state["schedule"]
    # Inference is independent of the references and of all split names.
    entries = [("",text,"",opts) for _,text,opts in items]
    if acoustic:
        from train_sound_choices import SoundCases
        batch = SoundCases(entries,tok,plan["stride"])
        policy = [(1.,args.margin)]
    else:
        batch = Cases(entries,tok,table,distance=plan["distance"],cutoff=plan["cutoff"])
        policy = [(plan["temperature"],args.margin)]
    return ["".join(v) for v in batch.predict(model,net,table.to("cuda"),settings=policy)[0]]


def run(args):
    t0 = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.2)
    torch.set_float32_matmul_precision("high")
    clips = load_clips(args.golden)
    pool,rows = load_evidence(args,clips)
    ids = [i for i,r in enumerate(rows) if r[-1]]
    batch = [rows[i] for i in ids]
    print("Eligible",len(ids),Counter(clips[i].split for i in ids),flush=True)
    reviewed = typed(pool,batch) if args.causal else paired(args,pool,batch)
    texts = [r[0] for r in rows]
    for index,hyp in zip(ids,reviewed,strict=True):
        texts[index] = reassemble(rows[index][0],rows[index][1],hyp)
    changed = [dict(corrected=(r[0]!=text)) for r,text in zip(rows,texts,strict=True)]
    write_predictions(args.out,clips,texts,changed,monotonic()-t0)
    print("Changed",sum(r["corrected"] for r in changed),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("experiment","golden","base","cache","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--duration",type=Path)
    policy=p.add_mutually_exclusive_group(required=True)
    policy.add_argument("--causal",action="store_true")
    policy.add_argument("--checkpoint",type=Path)
    p.add_argument("--margin",type=float,default=1.5)
    run(p.parse_args())
