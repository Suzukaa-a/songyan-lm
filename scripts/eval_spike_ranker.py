#!/usr/bin/env python3
"""Compare a trained acoustic spike scorer to the same recordings without language or text context.

Usage: PYTHONPATH=src python scripts/eval_spike_ranker.py --model FILE --keyboard DIR --acoustic DIR --golden DIR --out DIR
"""
import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

import torch

from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps
from songyan_omni.golden import load_clips, load_switch_panel
from songyan_omni.mobile import MobileModel
from songyan_omni.spike_ranker import candidates, contextual_path, SpikeRanker
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


@torch.inference_mode()
def run(args):
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    keyboard = MobileModel.from_checkpoint(args.keyboard/"keyboard.pt",tok).to(device,dtype=torch.bfloat16).eval()
    speech = SenseVoiceFeatures(args.acoustic,tok,device,itn=False)
    taps = AcousticTaps(speech.encoder, (32,))
    payload = torch.load(args.model,map_location="cpu",weights_only=True)
    heads = torch.nn.ModuleDict({k:SpikeRanker(**spec) for k,spec in payload["spec"].items()})
    heads.load_state_dict(payload["model"])
    heads.cuda().eval()
    print("Loaded",payload["step"],payload["spec"])
    if args.validation:
        clips = validation_clips(args.validation)
    else:
        clips = load_switch_panel(args.panel) if args.panel else load_clips(args.golden)
    out, changes = defaultdict(list), defaultdict(list)
    start = monotonic()
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        hidden, _, sizes, _ = speech.encode([c.load() for c in batch])
        raw = speech.logits(hidden)
        data = candidates(speech,keyboard,hidden,taps.states[32],raw,sizes)
        paths = dict(raw=raw.argmax(-1))
        for name, head in heads.items():
            delta = head(data)[0]
            paths[name] = contextual_path(raw, data, delta)
        for mode in ("flat","mute"):
            delta = heads["gated"](data,**{mode:True})[0]
            paths[mode] = contextual_path(raw, data, delta)
        for name, paths_batch in paths.items():
            diff = (paths_batch != paths["raw"]).tolist()
            for row, n, flags in zip(paths_batch.tolist(), sizes, diff, strict=True):
                out[name].append(tok.decode(collapse_path(row[:n], speech.destination)).strip())
                changes[name].append(dict(changed=sum(flags[:n])))
        if i%(args.batch*24)==0:
            print(i,round(monotonic()-start,2))
    for name, texts in out.items():
        write_predictions(args.out/name,clips,texts,changes[name],monotonic()-start)
    taps.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","keyboard","acoustic","out"):
        p.add_argument("--"+name,type=Path,required=True)
    grp = p.add_mutually_exclusive_group(required=True)
    for name in ("golden","panel","validation"):
        grp.add_argument("--"+name,type=Path)
    p.add_argument("--batch",type=int,default=16)
    run(p.parse_args())
