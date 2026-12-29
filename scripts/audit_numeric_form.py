#!/usr/bin/env python3
"""Compare the frozen acoustic model's written and literal prompts on the same utterances.

Usage: python scripts/audit_numeric_form.py --acoustic sense_small --pool pool \
    --base turnRouted/step_001400.pt --router temporalRoute/step_002000.pt \
    --expert phraseDepth/step_007500.pt --golden public_eval --fleurs DIR
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from eval_upper_expert import route_at_trunk
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert
from train_long_speech import detect, load_detector
from train_speech_mode import load_trunk
from validate_fleurs import recordings


def examples(args):
    for c in load_clips(args.golden):
        yield c.load(),c.text,c.lang,c.split
    reserved = set(map(tuple,json.loads((args.fleurs/"excluded.json").read_text())))
    for (wave,ref,lang,group), _, _ in recordings(args.fleurs,reserved):
        yield wave,ref,lang,"fleurs_"+lang


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.18)
    draft, trunk = load_trunk(args.pool,args.acoustic,args.base)
    speech = draft.speech
    detector = load_detector(args.pool/"voice.pt")
    cue = EarlySpeechMode.restore(torch.load(args.router,weights_only=True,map_location="cpu")).cuda().eval()
    upper = torch.load(args.expert,weights_only=True,map_location="cpu")
    specialist = UpperExpert.from_shared(speech.encoder,cue.depth,upper).cuda().eval()
    embeddings = torch.load(args.acoustic/"model.pt",weights_only=True,map_location="cpu",mmap=True)["embed.weight"]
    prompts = embeddings[[15,14]].cuda()
    if not torch.allclose(speech.query[3],prompts[0]):
        raise ValueError("Expected the literal reference query")
    cases = sorted(examples(args),key=lambda c:len(c[0]))
    metrics = defaultdict(list)
    with trunk.attach(speech.encoder) as routes, route_at_trunk(draft,cue,{1:specialist},"normal"):
        for i in range(0,len(cases),24):
            part = cases[i:i+24]
            outputs = []
            for prompt in prompts:
                speech.query[3].copy_(prompt)
                routes.clear()
                z,sizes,h,q = acoustic_forward(draft,[r[0] for r in part])
                live = (detect(detector,h,q,sizes) >= math.log(.0001/.9999)).tolist()
                outputs.append([text if active else "" for text,active in zip(speech.decode(z,sizes),live,strict=True)])
                del z
            for (wave,ref,lang,group),spoken,written in zip(part,*outputs,strict=True):
                # A test of blind selection made from the two outputs alone.
                proposed = written if re.search(r"[0-9]",written) else spoken
                scores = [compute_normalized_mer(ref,hyp,lang=lang,yue_semantic_parity=False)*100.
                          for hyp in (spoken,written,proposed)]
                has_digit = any(c.isdigit() for c in ref)
                if group.startswith("halluc_"):
                    scores = [100.*bool(hyp) for hyp in (spoken,written,proposed)]
                row = scores + [100.*has_digit,100.*bool(re.search("[0-9]",written)),100.*(spoken!=proposed)]
                metrics[group].append(row)
                if len(wave)>=240000:
                    metrics[group+" 15+"].append(row)
                    metrics[group+(" 15+ digits" if has_digit else " 15+ words")].append(row)
            if not i%720:
                print("Prompt comparison",i+len(part),len(cases),flush=True)
    print("Number columns literal written auto pct_ref_digits pct_written_digits pct_changed",flush=True)
    for group, rows in sorted(metrics.items()):
        print("Number scores",group,len(rows),np.round(np.mean(rows,axis=0),3).tolist(),flush=True)
    draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool","acoustic","base","router","expert","golden","fleurs"):
        p.add_argument("--"+key,required=True,type=Path)
    run(p.parse_args())

