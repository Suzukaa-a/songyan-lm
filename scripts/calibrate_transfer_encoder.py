#!/usr/bin/env python3
"""Calibrate a mixed Q8 and Q4 speech encoder on training audio, then compare locked development sets.

Usage: python scripts/calibrate_transfer_encoder.py --pool pool --base sense_small --source experts/funCTC \
    --parent turnRouted/step_001400.pt --frozen-route temporalRoute/step_002000.pt phraseDepth/step_007500.pt \
    --packed durationM1000 --speech shortRouteSpeech --dev sourceDev --golden public_eval --out packedTransfer
"""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from pathlib import Path
from time import monotonic

import torch

from export_acoustic_transfer import apply_transfer_update, export
from probe_encoder_transfer import Transfer
from songyan_omni.acoustic_blend import layer_index, source_weights
from songyan_omni.acoustic_quant import calibrated_group32, second_moments
from train_acoustic_blend import held, evaluate
from train_shared_speech import frozen_routing
from train_speech_mode import load_trunk


def calibrate(speech, root, batches, *, eligible=None):
    stats = second_moments(speech, root, batches, eligible=eligible)
    groups = defaultdict(list)
    for name, module in speech.encoder.named_modules():
        if module in stats and layer_index(name) > 0:
            groups[tuple(module.weight.shape)].append((name, module))
    result = {}
    for shape, layers in groups.items():
        ws = torch.stack([layer.weight.float() for _, layer in layers])
        gram = torch.stack([stats.pop(layer) for _, layer in layers])
        codes, scales = calibrated_group32(ws, gram)
        for i, (name, _) in enumerate(layers):
            result[name] = (codes[i], scales[i])
        print("Four-bit projections", shape, len(layers), round(torch.cuda.max_memory_allocated()/2**30, 3), flush=True)
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(.36)
    torch.manual_seed(31154)
    start = monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    draft, trunk = load_trunk(args.pool, args.base, args.parent)
    speech = draft.speech
    encoder = speech.encoder
    transfer = Transfer(speech, source_weights(args.source))
    transfer.apply(*args.range, args.mix)
    apply_transfer_update(encoder.state_dict(), args)
    frozen = Namespace(frozen_route=args.frozen_route, base=args.parent, expert_after=50)
    with trunk.attach(encoder) as traces, frozen_routing(encoder, frozen):
        projections = calibrate(speech, args.speech, args.batches)
        print("Calibrated",len(projections),"seconds", round(monotonic()-start, 2),flush=True)
        samples = held(args)
        evaluate(args,draft,samples,traces,"reference")
        for span in args.span:
            first, stop = map(int, span.split("-"))
            if not 1 <= first < stop <= 70:
                raise ValueError("Leave the input projection in eight bits")
            transfer.apply(*args.range,args.mix)
            apply_transfer_update(encoder.state_dict(), args)
            calibrated = {}
            for name, (codes, scales) in projections.items():
                if first <= layer_index(name) < stop:
                    w = encoder.get_submodule(name).weight
                    restored = codes.unflatten(1,(-1,32))*scales.float().unsqueeze(-1)
                    w.copy_(restored.flatten(1))
                    calibrated["encoder."+name+".weight"] = (codes.cpu(),scales.cpu())
            tag = f"q4_{first}_{stop}"
            evaluate(args,draft,samples,traces,tag)
            if args.pack:
                options = Namespace(**vars(args))
                options.out = args.out/tag
                export(options, span=(first,stop),projections=calibrated)
            print("Finished", tag, "seconds", round(monotonic()-start, 2),flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool","base","source","speech","parent","packed","dev","golden","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--frozen-route",nargs=2,type=Path,required=True)
    p.add_argument("--batches",type=int,default=48)
    p.add_argument("--update",type=Path)
    p.add_argument("--english",type=Path)
    p.add_argument("--span",nargs="+",default=["1-70","10-70","10-50"])
    p.add_argument("--pack",action="store_true")
    p.set_defaults(mix=.25, range=(1,50), learned=None)
    run(p.parse_args())
