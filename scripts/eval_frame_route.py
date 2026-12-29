#!/usr/bin/env python3
"""Compare acoustic routes without supplying language labels or reference text.

Usage: PYTHONPATH=src python scripts/eval_frame_route.py --route FILE --acoustic DIR --tokenizer FILE --golden DIR --out DIR
"""
import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from eval_ctc_refinement import validation_clips, write_predictions
from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.frame_route import AcousticTaps, FrameRoute, alternatives, choose, reweight
from songyan_omni.golden import load_clips, load_switch_panel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


@torch.inference_mode()
def run(args):
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    payload = torch.load(args.route, map_location="cpu", weights_only=True)
    heads = torch.nn.ModuleDict({k:FrameRoute(**s) for k,s in payload["spec"].items()})
    heads.load_state_dict(payload["model"])
    heads.cuda().eval()
    print("Loaded", payload["step"], payload["spec"], flush=True)
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    if args.adapter:
        from songyan_omni.attention_adaptation import fold_acoustic
        delta = torch.load(args.adapter, map_location="cpu", weights_only=True)
        fold_acoustic(speech.encoder.state_dict(), delta, scale=args.strength)
        print("Applied acoustic update", delta["step"], delta["spec"], args.strength)
    taps = AcousticTaps(speech.encoder, payload["spec"]["middle"]["depths"])
    if args.validation:
        clips = validation_clips(args.validation)
    else:
        clips = load_switch_panel(args.panel) if args.panel else load_clips(args.golden)
    sparse = []
    results, stats = defaultdict(list), defaultdict(list)
    start = monotonic()
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        hidden, _, sizes, _ = speech.encode([c.load() for c in batch])
        taps.states[payload["spec"]["final"]["depths"][0]] = hidden
        raw = speech.logits(hidden)
        options = alternatives(raw, speech.languages)
        paths = {"raw":options[0]}
        for name, head in heads.items():
            route = head(taps.states, sizes)
            if args.lattice and name == "middle":
                values = reweight(raw, speech.languages, route)
                scores, cols = values[:, :, 1:].topk(args.lattice, dim=-1)
                ids = speech.ids[cols+1]
                relative = torch.cat((values[:, :, :1], scores), -1) - scores[:, :, :1]
                for k, n in enumerate(sizes):
                    sparse.append((ids[k, :n].cpu().numpy().astype(np.uint16),
                                   relative[k, :n].half().cpu().numpy()))
                del values
            paths[name] = choose(options, route, scale=.5, threshold=1.)
            paths[name+"_strong"] = choose(options, route, scale=1.)
        for name, tensor in paths.items():
            changes = (tensor != paths["raw"])
            for row, n, diff in zip(tensor.tolist(), sizes, changes.tolist(), strict=True):
                results[name].append(tok.decode(collapse_path(row[:n], speech.destination)).strip())
                stats[name].append(dict(changes=sum(diff[:n])))
        if not i % (args.batch*20):
            print("Scored", i, round(monotonic()-start,2))
    taps.close()
    for name, texts in results.items():
        write_predictions(args.out/name, clips, texts, stats[name], monotonic()-start)
    if sparse:
        np.savez(args.out/"middle"/"lattice.npz", sizes=[len(x) for x, _ in sparse],
                 ids=np.concatenate([x for x, _ in sparse]), scores=np.concatenate([s for _, s in sparse]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("route", "tokenizer", "acoustic", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--panel", type=Path)
    data.add_argument("--validation", type=Path)
    data.add_argument("--golden", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--strength", type=float, default=1.)
    p.add_argument("--lattice", type=int, default=0)
    p.add_argument("--batch", type=int, default=24)
    run(p.parse_args())
