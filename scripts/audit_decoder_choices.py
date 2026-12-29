#!/usr/bin/env python3
"""Compare frozen CTC proposals with audio-conditioned decoder preferences at the same position.

Usage: PYTHONPATH=src:scripts:experts/FireRedASR2S python scripts/audit_decoder_choices.py \
    --teacher experts/FireRed2 --golden public_eval --cache /dev/shm/songyan/frozennativeAttentionM.jsonl
The decoder sees the existing first-pass transcript with a causal mask. No reference text
enters the candidate search. Report only aggregate counts.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from analyze_unified_csw import align
from eval_keyboard_review import reassemble
from songyan_omni.aed_transfer import AedGuide, aed_labels, printable_symbols
from songyan_omni.data_utils import compute_normalized_mer, to_simplified
from songyan_omni.golden import CLEAN_SPLITS, load_clips


def han(char):
    return len(char) == 1 and "一" <= char <= "鿿"


def token_locations(text, tokens, alphabet):
    # A Latin word may take more than one token. Keep unfamiliar Han positions
    # in the alignment, but require a matching decoder token before scoring.
    left = [(i,c) for i,c in enumerate(text) if han(c)]
    right = [(i,alphabet[t]) for i,t in enumerate(tokens) if t in alphabet and han(alphabet[t])]
    loc, _, _ = align([c for i,c in left], [c for i,c in right])
    return [(left[i][0], right[j][0]) for i,j in enumerate(loc) if j is not None and left[i][1] == right[j][1]]


def propose(text, alternatives, token_ids, alphabet, columns, logits):
    rows = []
    for index, step in token_locations(text, token_ids, alphabet):
        base = text[index]
        if base not in columns:
            continue
        choices = {}
        for word,cost in alternatives[index].items():
            char = to_simplified(word)
            if char != base and char in columns:
                choices[char] = min(choices.get(char, float("inf")), cost)
        if choices:
            rows.append((index,step,base,choices))
    for index,step,base,choices in rows:
        yield index, [(char,float(logits[step,columns[char]]-logits[step,columns[base]]),cost)
                      for char,cost in choices.items()]


def alternatives(before, text, proposals):
    # The first column is the unchanged decode. The other columns differ only
    # in how much they trust the acoustic margin for the old character.
    yield before
    for scale,threshold in ((0.,0.), (.5,1.), (1.,1.)):
        result = list(text)
        for i,candidates in proposals:
            score,word = max((gain-scale*cost,c) for c,gain,cost in candidates)
            if score > threshold:
                result[i] = word
        yield reassemble(before,text,result)


@torch.inference_mode()
def measure(args):
    t0 = monotonic()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.20)
    guide = AedGuide(args.teacher, torch.device("cuda"))
    symbols = printable_symbols(args.teacher/"dict.txt")
    alphabet = {i:raw.decode() for i,raw in symbols.items()}
    columns = {c:i for i,c in alphabet.items() if han(c)}
    print("Speech decoder", len(guide.decoder.layer_stack), sum(p.numel() for p in guide.decoder.parameters()),
          "Han", len(columns), flush=True)
    with args.cache.open() as f:
        print("Acoustic origin", json.loads(next(f)), flush=True)
        entries = {(s,k):(raw,text,alts) for s,k,raw,text,alts in map(json.loads,f)}
    clips = [c for c in load_clips(args.golden) if c.split in CLEAN_SPLITS]
    clips.sort(key=lambda c:-c.seconds)
    eligible = [c for c in clips if any(entries[c.split,c.uid][2])]
    options = {}
    seen = Counter()
    for i in range(0,len(eligible),args.batch):
        batch = eligible[i:i+args.batch]
        data = [entries[c.split,c.uid] for c in batch]
        memory, _, mask = guide.encode([c.load() for c in batch])
        x,y = aed_labels(guide.tokenizer,[r[1] for r in data], memory.device)
        logits = guide.predict(memory,mask,x).cpu().float().numpy()
        for c, (raw,text,alts), ids, scores in zip(batch,data,y.tolist(),logits,strict=True):
            proposals = list(propose(text, alts, ids, alphabet, columns, scores))
            options[c.split,c.uid] = list(alternatives(raw,text,proposals))
            seen[c.split] += len(proposals)
        if i % (args.batch*20) == 0:
            print("Compared",i+len(batch),"of",len(eligible),round(monotonic()-t0,1),flush=True)
    errors = defaultdict(list)
    for c in clips:
        key = c.split,c.uid
        paths = options.get(key, [entries[key][0]]*4)
        errors[c.split].append([100*compute_normalized_mer(c.text,t,lang=c.lang,yue_semantic_parity=False) for t in paths])
    for key, rates in errors.items():
        a = np.asarray(rates)
        diff = a[:,1:]-a[:,:1]
        print("AED preference", key, len(a), "tested", seen[key], np.round(a.mean(0),4).tolist(),
              "improved", (diff<0).sum(0).tolist(), "worsened", (diff>0).sum(0).tolist(), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("teacher","golden","cache"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--batch",type=int,default=12)
    measure(p.parse_args())
