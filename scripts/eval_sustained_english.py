#!/usr/bin/env python3
"""Evaluate a sustained-English veto using paired cached multilingual and specialist transcripts.

Usage: PYTHONPATH=src python scripts/eval_sustained_english.py --route FILE --tokenizer FILE --acoustic DIR \
  --input DIR --expert DIR --golden DIR --validation DIR --out DIR
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import monotonic

import torch

from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps, FrameRoute, preferred_script
from songyan_omni.golden import load_clips
from songyan_omni.spike_ranker import events
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def sustained(times, confidence):
    # A few short loanwords cannot justify switching the entire decoder.
    if len(times) < 12 or times[-1]-times[0] < 50:
        return False
    buckets = torch.tensor_split(confidence, len(times)//4)
    return all(chunk.mean().item() >= .7 for chunk in buckets) and confidence.mean().item() >= .9


def cached(root):
    with (root/"predictions.jsonl").open() as f:
        return {(r["split"],r["id"]): r for r in map(json.loads,f)}


@torch.inference_mode()
def run(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = SenseVoiceFeatures(args.acoustic,tok,torch.device("cuda"),itn=False)
    route = torch.load(args.route,map_location="cpu",weights_only=True)
    gate = FrameRoute(**route["spec"]["middle"]).cuda().eval()
    gate.load_state_dict({k.removeprefix("middle."):v for k,v in route["model"].items() if k.startswith("middle.")})
    taps = AcousticTaps(speech.encoder,gate.spec["depths"])

    def decisions(clips):
        result = {}
        for i in range(0,len(clips),16):
            batch = clips[i:i+16]
            hidden, _, sizes, _ = speech.encode([c.load() for c in batch])
            row, t, _, words = events(speech.logits(hidden),sizes)
            prob = preferred_script(gate(taps.states,sizes)).sigmoid()
            for k,c in enumerate(batch):
                times = t[(row==k) & (speech.languages[words]>=0)]
                result[c.split,c.uid] = sustained(times.tolist(),prob[k,times].cpu())
        return result

    dev = validation_clips(args.validation)
    selected = decisions(dev)
    print("Dev",Counter(c.split for c in dev if selected[c.split,c.uid]),"of",Counter(c.split for c in dev))
    expert = cached(args.expert)
    multi = cached(args.input)
    clips = load_clips(args.golden)
    start = monotonic()
    selected = decisions([c for c in clips if expert[c.split,c.uid]["english"]])
    results,stats = defaultdict(list),defaultdict(list)
    for c in clips:
        key = (c.split,c.uid)
        previous = multi[key]["hyp"]
        eligible = expert[key]["english"] and not re.search(r"[\u3400-\u9fff]", previous)
        for name, use in (("base",False), ("script",eligible), ("sustained",eligible and selected[key])):
            results[name].append(expert[key]["hyp"] if use else previous)
            stats[name].append({"english":bool(use)})
    for name, texts in results.items():
        taken = [c for c,r in zip(clips,stats[name],strict=True) if r["english"]]
        print(name,dict(Counter(c.split for c in taken)),round(sum(c.seconds for c in taken),1))
        write_predictions(args.out/name,clips,texts,stats[name],monotonic()-start)
    taps.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("acoustic","tokenizer","expert","input","route","out","golden","validation"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
