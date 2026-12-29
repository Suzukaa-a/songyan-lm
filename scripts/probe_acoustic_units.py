#!/usr/bin/env python3
"""Check how well the frozen speech model reads text assembled from recorded training units.

Usage: python scripts/probe_acoustic_units.py --pool pool --acoustic sense_small \
    --base turnRouted/step_001400.pt --speech readSpeech --typing typing_fixed \
    --source-tokenizer artifacts/v10/tokenizer_v10.json --count 3072
"""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
from time import monotonic

import numpy as np
import torch

from songyan_omni.acoustic_units import UnitPool, record_states, replay_states, words
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.unified_batches import read_record
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from train_speech_mode import load_trunk


def recordings(source, seed, count):
    buckets = defaultdict(list)
    with (source/"train.jsonl").open() as f:
        for r in map(json.loads, f):
            if (r["group"] in ("cmn","en") and r.get("source") in
                    ("fsicoli/common_voice_22_0:zh-CN","fsicoli/common_voice_22_0:en")
                    and not r.get("val_bucket") and not r.get("is_synth") and not r.get("is_csw")
                    and 2. < r["duration"] < 12.):
                buckets[r["group"]].append(r)
    rng = random.Random(seed)
    selected = [r for lang in ("cmn","en") for r in rng.sample(buckets[lang],count)]
    return sorted(selected, key=lambda r: r["duration"])


def typing_text(root, source_tokenizer, seed, count, *, languages=("cmn","en","csw")):
    # Decode the archive before mapping text to the mobile vocabulary.
    tok = SongyanUnifiedTokenizer.load(source_tokenizer)
    idx = np.memmap(root/"index.u32", dtype="<u4", mode="r").reshape(-1,4)
    data = np.memmap(root/"ids.u16", dtype="<u2", mode="r")
    groups = json.loads((root/"typing.json").read_text())["groups"]
    rng = np.random.default_rng(seed)
    for lang in languages:
        where, = np.where((idx[:,3]==groups[lang]) & (idx[:,1]-idx[:,2]>=6))
        for i in rng.choice(where, min(count,len(where)), replace=False):
            offset, n, start, _ = map(int,idx[i])
            text = words(tok.decode(data[offset+start:offset+min(n,start+70)].tolist()))
            if 5 <= len(text) <= 170:
                yield lang, text


def homophones(speech, bank):
    from pypinyin import lazy_pinyin, Style
    by_phone = defaultdict(list)
    for k in bank.examples:
        text = speech.pieces[k].strip()
        if re.fullmatch(r"[\u3400-\u9fff]",text):
            pron = lazy_pinyin(text,style=Style.TONE3, neutral_tone_with_five=True)[0]
            by_phone[pron].append(k)
    return {k:[t for t in values if t!=k] for values in by_phone.values() if len(values)>1 for k in values}


@torch.no_grad()
def check(speech, bank, typing, source_tokenizer, seed, size=100):
    rng = random.Random(seed)
    choices = homophones(speech,bank)
    picked, considered = defaultdict(list), Counter()
    text = list(typing_text(typing,source_tokenizer,seed,1600))
    targets, rows = speech.targets([t for _,t in text],[520]*len(text))
    for i,seq in zip(rows,targets,strict=True):
        lang, phrase = text[i]
        if not 5<=len(seq)<=65:
            continue
        considered[lang] += 1
        if all(t in bank.examples for t in seq):
            picked[lang].append((seq,phrase))
    print("Readable training text",dict(considered),{k:len(v) for k,v in picked.items()},
          "possible substitutions",len(choices),flush=True)
    for lang, items in picked.items():
        rng.shuffle(items)
        for swap in ([False] if lang=="en" else [False,True]):
            data = []
            for seq, ref in items[:size]:
                alt = choices if swap else None
                features = bank.make(seq, "en" if lang=="en" else "cmn",rng,alt)
                data.append((features,ref))
            data.sort(key=lambda p: len(p[0]))
            metrics = {}
            for j, depth in enumerate(bank.levels):
                errors = []
                for i in range(0,len(data),10):
                    part = data[i:i+10]
                    z, sizes = replay_states(speech,depth,[x[:,j] for x,_ in part])
                    decoded = speech.decode(z,sizes)
                    errors.extend(compute_normalized_mer(r,h,lang="en" if lang=="en" else "cmn",
                                  yue_semantic_parity=False) for (_,r),h in zip(part,decoded,strict=True))
                metrics[depth]=round(100*float(np.mean(errors)),2)
            print("Recorded units",lang,"same-tone" if swap else "original",len(data),metrics,flush=True)


def save_pool(bank, speech, args):
    if len(bank.levels) != 1:
        raise ValueError("Choose one injection depth when saving a training pool")
    import os
    from pypinyin import pinyin, Style
    groups = defaultdict(list)
    for t in bank.examples:
        piece = speech.pieces[t].strip()
        if re.fullmatch(r"[\u3400-\u9fff]",piece):
            readings = pinyin(piece, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True)[0]
            if len(readings)==1:
                groups[readings[0]].append(t)
    alternatives = {k:[t for t in entries if speech.pieces[t].strip()!=speech.pieces[k].strip()]
                    for entries in groups.values() if len(entries)>1 for k in entries}
    alternatives = {k:v for k,v in alternatives.items() if v}
    keys, pieces, lengths = [], [], []
    for k, seq in bank.examples.items():
        for x in seq:
            keys.append(k)
            pieces.append(x[:,0])
            lengths.append(len(x))
    result = dict(features=torch.cat(pieces), lengths=lengths, labels=keys,
                  queries={k:torch.stack([v[:,0] for v in seq]) for k,seq in bank.seeds.items()},
                  same_tone=alternatives, step=int(args.base.stem.split("_")[-1]), depth=bank.levels[0])
    args.out.mkdir(parents=True, exist_ok=True)
    temporary=args.out/"units.partial"
    torch.save(result,temporary)
    os.replace(temporary,args.out/"units.pt")
    print("Recorded units saved",list(result["features"].shape),len(alternatives),
          (args.out/"units.pt").stat().st_size,flush=True)


@torch.no_grad()
def run(args):
    start = monotonic()
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    speech = draft.speech
    bank = UnitPool(args.levels, seed=args.seed, limit=args.limit)
    rows = recordings(args.speech,args.seed,args.count)
    print("Training sources",dict(Counter(r["source"] for r in rows)),flush=True)
    real = defaultdict(list)
    with (ThreadPoolExecutor(4) as workers, trunk.attach(speech.encoder) as routes,
          record_states(speech.encoder,args.levels) as taps):
        for i in range(0,len(rows),args.batch):
            part = rows[i:i+args.batch]
            waves = list(workers.map(lambda r: read_record(args.speech,r),part))
            texts = [r["text"] for r in part]
            langs = [r["group"] for r in part]
            routes.clear()
            h, _, sizes, _ = speech.encode(waves)
            scores = speech.logits(h)
            if len(real["cmn"])<40 or len(real["en"])<40:
                for r,ans in zip(part,speech.decode(scores,sizes),strict=True):
                    real[r["group"]].append(compute_normalized_mer(r["text"],ans,lang=r["group"],yue_semantic_parity=False))
            bank.collect(speech,scores,sizes,texts,taps,langs)
            if i==0 or (i//args.batch+1)%80==0:
                print("Recorded bank",i+len(part),len(bank.examples),bank.count.total(),
                      "seconds",round(monotonic()-start,2),flush=True)
    print("Speech control",{k:(len(v),round(100*float(np.mean(v)),2)) for k,v in real.items()},
          "stored",sum(map(len,bank.examples.values())),flush=True)
    if args.out:
        save_pool(bank, speech, args)
    with trunk.attach(speech.encoder):
        check(speech,bank,args.typing,args.source_tokenizer,args.seed)
    print("Complete",round(monotonic()-start,2),"GB",round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
    draft.close()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for field in ("pool","acoustic","base","speech","typing","source-tokenizer"):
        p.add_argument("--"+field,required=True,type=Path)
    p.add_argument("--out",type=Path,help="Cache training-only frame features for a single chosen depth")
    p.add_argument("--seed",type=int,default=7193)
    p.add_argument("--count",type=int,default=3072)
    p.add_argument("--levels",nargs="+",type=int,default=[10,30,46])
    p.add_argument("--limit",type=int,default=8)
    p.add_argument("--batch",type=int,default=16)
    run(p.parse_args())
