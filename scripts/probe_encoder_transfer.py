#!/usr/bin/env python3
"""Test acoustic parameter transfer on conversation validation, keeping the same CTC readout.

Usage: python scripts/probe_encoder_transfer.py --base sense_small --source experts/funCTC \
    --tokenizer pool/tokenizer.json --dev sourceDev --golden public_eval --out encoderTransfer
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from songyan_omni.acoustic_blend import layer_index, source_weights
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from validate_source_speech import conversation, readings


class Transfer:
    def __init__(self, speech, source):
        base = speech.encoder.state_dict()
        if source.keys() != base.keys():
            raise ValueError("These acoustic checkpoints use different layer names")
        self.pairs = [(layer_index(k), w, w.detach().clone(), source[k].to(w)) for k,w in base.items()]

    @torch.no_grad()
    def apply(self, lo, hi, amount):
        for i, weight, base, target in self.pairs:
            if lo <= i < hi:
                torch.lerp(base, target, amount, out=weight)
            else:
                weight.copy_(base)


def features(net, rows, batch):
    for i in range(0,len(rows),batch):
        group = rows[i:i+batch]
        waves = [torch.as_tensor(item[0][0]) for item in group]
        duration = torch.tensor([len(w) for w in waves])
        x, files = net.frontend(pad_sequence(waves,batch_first=True), duration)
        prompt = net.query[None].expand(len(waves),-1,-1)
        batch_input = torch.cat((prompt,x.cuda()),1)
        yield batch_input, files.cuda()+4, [(item[0][1], item[0][2], item[0][3]) for item in group]


def errors(net, cached):
    rates = defaultdict(list)
    for x, lengths, rows in cached:
        y, sizes = net.encoder(x,lengths)[:2]
        if isinstance(y,tuple):
            y = y[0]
        preds = net.decode(net.logits(y[:,4:]), (sizes-4).tolist())
        for (text,lang,key), hyp in zip(rows, preds, strict=True):
            rates[key].append(100*compute_normalized_mer(text,hyp,lang=lang,yue_semantic_parity=False))
    return {k:np.asarray(v) for k,v in rates.items()}


def panel(args):
    rows = list(conversation(args.dev,args.golden))
    if args.books:
        rows.extend(readings(args.dev,args.books))
    if args.meeting:
        from validate_meeting_duration import recordings
        for speaker, wave, _, text, _ in recordings(args.meeting):
            rows.append(((wave,text,"cmn","meeting"), speaker))
    counts = Counter(row[0][3] for row in rows)
    print("Speech panel", dict(counts), flush=True)
    return sorted(rows,key=lambda pair:-len(pair[0][0]))


def proposals(args):
    yield 0, 0, 0.
    for span in args.range:
        lo, hi = map(int, span.split("-"))
        if not 0 <= lo < hi <= 70:
            raise ValueError("Use a zero-based range with exclusive end, between 0 and 70")
        for alpha in args.mix:
            yield lo, hi, alpha


@torch.inference_mode()
def probe(args):
    start = monotonic()
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    net = SenseVoiceFeatures(args.base,tok,torch.device("cuda"),itn=False)
    state = Transfer(net,source_weights(args.source))
    examples = panel(args)
    cached = list(features(net,examples,args.batch))
    print("Cached",len(cached),len(state.pairs),"readout",len(net.destination),
          "seconds",round(monotonic()-start,1),flush=True)
    all_rates = {}
    baseline = None
    for lo, hi, alpha in proposals(args):
        state.apply(lo,hi,alpha)
        name = f"{lo}_{hi}_{alpha:g}"
        rates = errors(net,cached)
        if baseline is None:
            baseline = rates
        for key,v in rates.items():
            all_rates[name+"_"+key] = v
        print("Transfer", name, {k: [round(float(v.mean()),3),round(float((v-baseline[k]).mean()),3)]
                                 for k,v in sorted(rates.items())}, "seconds", round(monotonic()-start,1),
              "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez(args.out/"validation.npz",**all_rates)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("base","source","tokenizer","dev","golden","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--meeting",type=Path)
    p.add_argument("--books",type=int,default=48)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--range",nargs="+",default=["0-50","1-50","1-31","31-50","50-70","1-70"])
    p.add_argument("--mix",type=float,nargs="+",default=[-.1,.1,.25,.5])
    probe(p.parse_args())
