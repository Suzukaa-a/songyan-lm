#!/usr/bin/env python3
"""Measure adaptation before and after folding, batching, CPU quantization, and keyboard ranking.

Usage: python scripts/compare_acoustic_paths.py --speech spokenR4 --pool pool \
    --acoustic sense_small --adapter narGuardM/step_000800.pt --native native_linux
Or: python scripts/compare_acoustic_paths.py --native nativeResearch --exports baseM foldedM \
    --data sourceDev --golden public_eval --narration spokenR4
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
import threading

import numpy as np
import torch

from eval_mobile_runtime import Session
from train_deliberation import load_models
from train_long_speech import heldout, upper_updates
from songyan_omni.attention_adaptation import fold_acoustic
from songyan_omni.data_utils import compute_normalized_mer,tokenize_for_mer
from songyan_omni.frame_route import reweight


def samples(root, count):
    limits = Counter()
    selected=[]
    for sample in heldout(root,count,join_limit=35*16000):
        name=sample[3]
        if name=="quiet" and limits[name]>=count:
            continue
        selected.append(sample)
        limits[name]+=1
    return selected


def report(cases, answers):
    groups=defaultdict(list)
    for (_,ref,lang,name),hyp in zip(cases,answers,strict=True):
        err = (float(bool(hyp.strip())) if name == "quiet" else
               compute_normalized_mer(ref,hyp,lang=lang,yue_semantic_parity=False))
        groups[name].append(err)
    return {k:round(float(np.mean(v))*100,3)for k,v in groups.items()}


def differences(cases,left,right):
    return sum(tokenize_for_mer(x,lang=lang)!=tokenize_for_mer(y,lang=lang)
               for x,y,(_,_,lang,_)in zip(left,right,cases,strict=True))


@torch.no_grad()
def torch_texts(draft, cases, batch):
    results = []
    s=draft.speech
    for i in range(0,len(cases),batch):
        group=cases[i:i+batch]
        states,_,lengths,_=s.encode([x[0] for x in group])
        route=draft.route(draft.taps.states,lengths)
        results.extend(s.decode(reweight(s.logits(states),s.languages,route),lengths))
    return results


def native_texts(opts, variant, cases, *, inspect=False, review="adaptive"):
    root = opts.native
    data = threading.local()
    sessions = []

    def prepare():
        session = Session(root/"libsongyan_mobile.so", root/variant/"keyboard.sym", 1024)
        sessions.append(session)
        session.attach(root/variant/"audio.syma")
        data.session = session

    def run(case):
        m = data.session
        def select(weight):
            text, stop = m.transcribe_ranked(opts.ctc_width, weight, opts.lm_bonus,
                                             opts.speech_lm, max_gap=opts.ctc_gap)
            if stop:
                raise ValueError("Incomplete ranked output on a validation recording")
            return text

        if inspect:
            m.prepare_audio(case[0])
            beam, single = select(0.), select(opts.lm_weight)
        m.prepare_audio(case[0], review=review)
        primary, stop = m.transcribe()
        if stop:
            raise ValueError("Incomplete speech output on a validation recording")
        if inspect:
            return primary, beam, single, select(0.), select(opts.lm_weight)
        return primary, select(opts.lm_weight)

    try:
        with ThreadPoolExecutor(opts.workers, initializer=prepare) as pool:
            return list(zip(*pool.map(run, cases)))
    finally:
        for session in sessions:
            session.close()


def inspect_dialogue(opts, records):
    from analyze_unified_csw import errors
    records = [(sample, speaker) for sample, speaker in records if sample[3] == "asc_mixed"]
    cases = [sample for sample, _ in records]
    labels = ("greedy", "beam", "keyboard", "review", "both")
    for model in opts.exports:
        outputs = native_texts(opts, model.resolve(), cases, inspect=True)
        totals = {}
        for label, answers in zip(labels, outputs, strict=True):
            scores = []
            for ((_, ref, lang, _), speaker), hyp in zip(records, answers, strict=True):
                counts = errors(tokenize_for_mer(ref, lang=lang), tokenize_for_mer(hyp, lang=lang))
                scores.append((speaker, counts))
            totals[label] = scores
            print("Mixed", model, label, report(cases, answers), flush=True)
        for name, other in (("greedy", "beam"), ("beam", "keyboard"), ("beam", "review"),
                            ("review", "both"), ("keyboard", "both"), ("greedy", "both")):
            edits = Counter()
            outcomes = Counter()
            speakers = Counter()
            for (spk, first), (_, last) in zip(totals[name], totals[other], strict=True):
                delta = last["edits"] - first["edits"]
                speakers[spk] += delta
                outcomes["fixed" if delta < 0 else "hurt" if delta else "even"] += 1
                for key in ("edits", "en_miss", "zh_miss", "insertions", "joined_correct"):
                    edits[key] += last[key] - first[key]
            print("Effect", model, name, other, dict(outcomes), dict(edits),
                  "speaker edits", sorted(speakers.values()), flush=True)


def validate_exports(opts):
    from validate_shared_speech import narration
    from validate_source_speech import conversation, readings

    if opts.inspect_dialogue:
        return inspect_dialogue(opts, conversation(opts.data, opts.golden))
    panels = [("Dialogue", [ex for ex, _ in conversation(opts.data, opts.golden)]),
              ("Narration", narration(opts.narration)),
              ("Read", [ex for ex, _ in readings(opts.data, opts.count)])]
    for panel, cases in panels:
        print("Clips", panel, Counter(x[3] for x in cases), flush=True)
        cases.sort(key=lambda x: -len(x[0]))
        for model in opts.exports:
            start = monotonic()
            primary, ranked = native_texts(opts, model.resolve(), cases)
            print("Packed", model, "primary", report(cases, primary), flush=True)
            print("Packed", model, "adaptive", report(cases, ranked), "changes",
                  differences(cases, primary, ranked), "seconds", round(monotonic()-start, 1), flush=True)


def main(opts):
    cases=samples(opts.speech,opts.count)
    print("Trials",Counter(item[3] for item in cases),flush=True)
    start=monotonic()
    payload=torch.load(opts.adapter,map_location="cpu",weights_only=True)
    for variant in ("reference","guard"):
        model=load_models(opts.pool,opts.acoustic)
        if variant=="guard":
            spec=payload["spec"]
            patch=upper_updates(model.speech.encoder,spec["rank"],spec["upper_layers"])
            patch.load_state_dict(payload["adapter"])
            hooked=torch_texts(model,cases,24)
            model.close()
            del model,patch
            model=load_models(opts.pool,opts.acoustic)
            fold_acoustic(model.speech.encoder.state_dict(),payload)
        batch=torch_texts(model,cases,24)
        if variant=="guard":
            print(variant,"hooked",report(cases,hooked),"changed after folding",differences(cases,hooked,batch),flush=True)
        single=torch_texts(model,cases,1)
        model.close()
        del model
        print(variant,"batch",report(cases,batch),flush=True)
        print(variant,"single",report(cases,single),"changed",differences(cases,batch,single),flush=True)
        greedy,ranked=native_texts(opts, variant, cases)
        print(variant,"quantized",report(cases,greedy),"changed",differences(cases,single,greedy),flush=True)
        print(variant,"production",report(cases,ranked),"changed",differences(cases,greedy,ranked),flush=True)
        print("Seconds",round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--inspect-dialogue", action="store_true", help="Separate beam search, keyboard and offset effects")
    p.add_argument("--exports", nargs="+", type=Path, help="Compare deployable packages on independent speech")
    for key in ("speech", "pool", "acoustic", "adapter", "data", "golden", "narration"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--workers",type=int,default=19)
    p.add_argument("--count",type=int,default=80)
    p.add_argument("--ctc-width", type=int, choices=range(1, 33), default=12)
    p.add_argument("--lm-weight", type=float, default=.1)
    p.add_argument("--lm-bonus", type=float, default=8.)
    p.add_argument("--ctc-gap", type=float, default=2.)
    p.add_argument("--speech-lm", action="store_true")
    args = p.parse_args()
    required = ("speech", "pool", "acoustic", "adapter")
    if args.exports:
        required = ("data", "golden") if args.inspect_dialogue else ("data", "golden", "narration")
    elif args.inspect_dialogue:
        p.error("--inspect-dialogue needs --exports")
    for k in required:
        if not getattr(args, k):
            p.error("--"+k+" is required for this comparison")
    if args.exports:
        validate_exports(args)
    else:
        main(args)
