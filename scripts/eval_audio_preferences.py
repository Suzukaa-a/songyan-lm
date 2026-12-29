#!/usr/bin/env python3
"""Check a speech-only MoE update against the same first-pass decoder.

Usage: python scripts/eval_audio_preferences.py --experiment lectureTransfer --golden public_eval \
    --base verdict/nativeAttentionM --checkpoint audioChoice/step_002000.pt --out verdict/audioChoice
No reference or file name is visible to the model. The acoustic peaks are computed in
floating point. This comparison does not include the quantization of the extra layers.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from analyze_unified_csw import align
from eval_ctc_refinement import write_predictions
from eval_keyboard_review import reassemble
from prepare_audio_preferences import observe, student_slots
from songyan_omni.audio_preferences import AudioPreference
from songyan_omni.data_utils import compute_normalized_mer, to_simplified
from songyan_omni.golden import load_clips
from train_keyboard_review import keyboard
from train_shared_readout import fixed_speech
from train_switch_density import setup


def create_scorer(pool, context_encoder, rank, bottleneck):
    if context_encoder is None:
        net,tok,_ = keyboard(pool)
        return net,tok,AudioPreference(net,rank,bottleneck).cuda()
    from transformers import BertForMaskedLM
    from audit_spelling_context import wordpieces
    from songyan_omni.contextual_preference import ContextualPreference
    from songyan_omni.keyboard_review import Pronunciations
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer
    tok = SongyanUnifiedTokenizer.load(pool/"tokenizer.json")
    table = Pronunciations.from_tokenizer(tok)
    alphabet = wordpieces(context_encoder/"vocab.txt")
    net = BertForMaskedLM.from_pretrained(context_encoder, local_files_only=True, weights_only=True,
                                            dtype=torch.bfloat16).eval().requires_grad_(False)
    if (net.config.num_hidden_layers, net.config.hidden_size, net.config.vocab_size)!=(12,768,len(alphabet)):
        raise ValueError("Select the Chinese contextual spelling encoder")
    scorer = ContextualPreference(net,tok,alphabet,table.phone,rank,bottleneck)
    return net.cuda(),tok,scorer.cuda()


def align_choices(item, before):
    text, options, features = item
    y = to_simplified(before)
    if y == text:
        return y, options, features
    if len(y) != len(before):
        return before, [{} for _ in before], None
    match, _, _ = align(y, text)
    mapped = [options[p] if p is not None and text[p] == y[i] else {} for i,p in enumerate(match)]
    return y, mapped, features[[p if p is not None else 0 for p in match]] if len(features) else None


def compile_batch(tok, examples, start):
    records = []
    locations, alternatives, margins, features = [], [], [], []
    for i,(item,before) in enumerate(examples):
        text, options, states = align_choices(item, before)
        tokens, slots = student_slots(tok, text, options)
        if not slots or len(tokens)>384:
            continue
        for index,pos,order,ids,costs in slots:
            locations.append((len(records),pos))
            alternatives.append(ids+[0]*(8-len(ids)))
            margins.append(costs+[0.]*(8-len(costs)))
            features.append(states[index])
        records.append((start+i,before,text,tokens,slots))
    if not records:
        return None
    length = max(len(r[3]) for r in records)
    inputs = ([r[3]+[0]*(length-len(r[3])) for r in records], [i*length+p for i,p in locations],
              np.asarray(features), alternatives, margins)
    return records, tuple(torch.as_tensor(x) for x in inputs)


@torch.inference_mode()
def prepare(cfg, tok, cases, guesses=None):
    prepared, before = [], []
    with fixed_speech(cfg) as draft:
        for i in range(0,len(cases),24):
            part = cases[i:i+24]
            rows = observe(draft, [r[0] for r in part])
            base = [r[0] for r in rows] if guesses is None else guesses[i:i+len(rows)]
            before.extend(base)
            batch = compile_batch(tok, zip(rows,base,strict=True), i)
            if batch:
                prepared.append(batch)
    print("Utterances with alternatives",sum(len(r) for r,_ in prepared),"of",len(cases),flush=True)
    return prepared, before


@torch.inference_mode()
def predict(net, model, prepared, before, margins):
    outputs = [list(before) for _ in margins]
    model.eval()
    for records,data in prepared:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores = model(net, *(x.cuda() for x in data)).float()
        gain, index = scores[:,1:].max(1)
        changes = torch.stack((gain-scores[:,0], index+1),1).tolist()
        for margin, result in zip(margins,outputs,strict=True):
            j = 0
            for i,original,text,_,slots in records:
                chosen = list(text)
                for position,_,order,_,_ in slots:
                    diff,alternative = changes[j]
                    if diff > margin:
                        chosen[position] = order[int(alternative)]
                    j += 1
                result[i] = reassemble(original,text,chosen)
    return outputs


def summarize(tag, cases, before, after):
    groups = defaultdict(list)
    for (_,ref,lang,key),prev,hyp in zip(cases,before,after,strict=True):
        groups[key].append([100*compute_normalized_mer(ref,x,lang=lang,yue_semantic_parity=False)
                            for x in (prev,hyp)])
    values = {}
    for k,v in groups.items():
        x = np.asarray(v)
        delta = x[:,1]-x[:,0]
        values[k] = [*x.mean(0).round(4).tolist(), int((delta<0).sum()), int((delta>0).sum())]
    print("Acoustic choice",tag,values,flush=True)


def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.set_float32_matmul_precision("high")
    cfg = setup(args.experiment)
    state = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    spec = state["spec"]
    path = Path(spec["parent"]) if spec["mode"]=="speech_context" else None
    net,tok,model = create_scorer(cfg.pool,path,spec["rank"],spec["bottleneck"])
    model.load_state_dict(state["model"])
    saved = {(r["split"],r["id"]):r["hyp"] for r in map(json.loads,(args.base/"predictions.jsonl").open())}
    clips = sorted(load_clips(args.golden),key=lambda c:c.seconds)
    cases = [(c.load(), c.text, c.lang, c.split) for c in clips]
    base = [saved[c.split,c.uid] for c in clips]
    prepared, before = prepare(cfg,tok,cases,base)
    answer, = predict(net,model,prepared,before,[args.margin])
    summarize(state["step"],cases,before,answer)
    changed = [dict(changed=(a!=b)) for a,b in zip(before,answer,strict=True)]
    write_predictions(args.out,clips,answer,changed,monotonic()-start)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","golden","base","checkpoint","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--margin",type=float,default=.75)
    run(p.parse_args())
