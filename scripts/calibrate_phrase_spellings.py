#!/usr/bin/env python3
"""Estimate how much homophone correction a public phrase index supports, without prompts.

Usage: python scripts/calibrate_phrase_spellings.py --articles wideTraining --names names \
 --train train.jsonl --output phrase.json --measure dev.jsonl
Use --load phrase.json for other splits. Projection requires pyahocorasick.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from math import log1p
from pathlib import Path
import random
import re
from time import monotonic

import torch

from calibrate_reading_fusion import assess, fit
from eval_name_inventory import whole_names


def intervals(text, table):
    for start, key in whole_names(text, table):
        if len(key) <= 8:
            yield start, key


def project(articles, names, texts, table):
    # A scan of the isolated corpus keeps only the postings that inference would
    # request. Neither references nor words from other hypotheses contribute votes.
    import ahocorasick
    trie = ahocorasick.Automaton()
    for text in texts:
        for _, key in intervals(text, table):
            if key not in trie:
                trie.add_word(key, key)
    if not len(trie):
        return {}, {}
    trie.make_automaton()
    labels = defaultdict(Counter)
    with gzip.open(names/"index.tsv.gz", "rt", encoding="utf-8") as f:
        for line in f:
            key, word, votes = line.split("\t")
            if key in trie:
                labels[key][word] = int(votes)
    spans = defaultdict(Counter)
    start = monotonic()
    for file in sorted(articles.glob("train-*.jsonl.gz")):
        with gzip.open(file, "rt", encoding="utf-8") as src:
            for _, text in map(json.loads, src):
                sounds = text.translate(table)
                for end, key in trie.iter(sounds):
                    spans[key][text[end+1-len(key):end+1]] += 1
        print("Phrase index",file.name,len(trie),len(spans),len(labels),
              round(monotonic()-start,1),flush=True)
    if not spans:
        raise ValueError("No isolated training passages matched")
    return spans, labels


def collect(text, table, spans, labels):
    # Single-character decisions can use multi-character evidence. Disallow
    # free substitution of an entire name that has no matching written context.
    support = [defaultdict(lambda: [0.]*9) for _ in text]
    for start, key in intervals(text, table):
        size = len(key)
        before = text[start:start+size]
        for bank, offset in ((spans, 0), (labels, 5)):
            for word, count in bank.get(key, {}).items():
                delta = [j for j, (a,b) in enumerate(zip(before,word,strict=True)) if a != b]
                if len(delta) > min(2,size-2):
                    continue
                for j in (delta or range(size)):
                    record = support[start+j][word[j]]
                    # Equal spelling outside this position offers the same
                    # evidence to the proposed and the original character.
                    neighbours = size-max(1,len(delta))
                    record[offset] = max(record[offset],neighbours)
                    record[offset+1] = max(record[offset+1],log1p(count))
                    record[offset+2] = max(record[offset+2],neighbours*log1p(count))
                    record[offset+3] += 1.
                    if not offset and 0<j<size-1:
                        record[4] = max(record[4],neighbours)
    return support


def options(text, peaks, support, acoustic):
    out=[]
    for pos, choices in enumerate(support):
        original = choices.get(text[pos],[0.]*9)
        for candidate, stats in choices.items():
            if candidate == text[pos]:
                continue
            a = [log1p(v) if j in (3,8) else v for j,v in enumerate(stats)]
            b = [log1p(v) if j in (3,8) else v for j,v in enumerate(original)]
            values = a + b + [float(x>y) for x,y in zip(a,b)]
            values.extend([float(text.count(candidate)>0),float(text.count(text[pos])>1)])
            if acoustic:
                cost = peaks[pos].get(candidate,12.)
                best = min(peaks[pos].values(),default=12.)
                values.extend((min(cost,12.),min(cost,2.),min(best,12.),float(cost==best and cost<12.)))
            out.append((pos,candidate,values))
    return out


def compare_budgets(args):
    from audit_reading_fusion import long_chinese
    rule = json.loads(args.load.read_text())["text"]
    table = str.maketrans(json.loads((args.names/"phones.json").read_text()))
    rows = []
    for path in args.measure:
        with path.open() as f:
            for row in map(json.loads,f):
                if long_chinese(row[2],row[4],row[5]):
                    rows.append(row)
    spans, names = project(args.articles,args.names,(r[2] for r in rows),table)
    for minimum in (1,4,12,32,0):
        kept = {k:{t:n for t,n in words.items() if n>=minimum} for k,words in spans.items()} if minimum else {}
        candidates = [options(row[2],[],collect(row[2],table,kept,names),False) for row in rows]
        print("Phrase cutoff",minimum,sum(map(len,candidates)),flush=True)
        assess(rows,candidates,rule,training=True)


def native_review(args):
    """Test the fixed text rule on complete, unprompted transcripts."""
    import numpy as np
    from calibrate_reading_fusion import select
    from songyan_omni.data_utils import to_simplified, compute_normalized_mer
    from songyan_omni.golden import load_clips, score, CLEAN_SPLITS
    table = str.maketrans(json.loads((args.names/"phones.json").read_text()))
    rule = json.loads(args.load.read_text())["text"]
    clips = load_clips(args.golden)
    corpora = {}
    active = set()
    for folder in args.native:
        with (folder/"predictions.jsonl").open() as source:
            rows = {(r["split"],r["id"]):r["hyp"] for r in map(json.loads,source)}
        hypotheses = [rows[c.split,c.uid] for c in clips]
        corpora[folder] = hypotheses
        for c, text in zip(clips,hypotheses,strict=True):
            if eligible(text,c.seconds):
                active.add(to_simplified(text))
    bank = project(args.articles,args.names,active,table)
    corrections = {}
    for text in sorted(active):
        candidates = options(text,[],collect(text,table,*bank),False)
        corrections[text] = select(text,candidates,rule)
    for folder,raw in corpora.items():
        final = []
        for c, original in zip(clips,raw,strict=True):
            simplified = to_simplified(original)
            corrected = corrections[simplified] if eligible(original,c.seconds) else simplified
            final.append(original if corrected==simplified else corrected)
        base = score(clips,raw)
        report = score(clips,final)
        rng = np.random.default_rng(912786)
        draws = []
        for group in CLEAN_SPLITS:
            edits = []
            for c,b,h in zip(clips,raw,final,strict=True):
                if c.split != group:
                    continue
                def value(t):
                    return compute_normalized_mer(c.text,t,lang=c.lang,yue_semantic_parity=False)
                edits.append((value(h)-value(b))*100 if h!=b else 0.)
            arr = np.asarray(edits)
            draws.append(rng.choice(arr,(3000,len(arr))).mean(1))
            if arr.any():
                print("Phrase score",folder.name,group,len(arr),
                      [round(s["splits"][group]["mer_pct"],4) for s in (base,report)],
                      int((arr<0).sum()),int((arr>0).sum()),
                      np.quantile(draws[-1],[.025,.975]).round(4).tolist(),flush=True)
        print("Phrase score",folder.name,"clean",len(raw),
              [round(s["clean7_mer_pct"],4) for s in (base,report)],
              np.quantile(np.mean(draws,axis=0),[.025,.975]).round(4).tolist(),flush=True)


def eligible(text,seconds):
    return seconds>=15. and not re.search("[A-Za-z]",text) and len(re.findall("[一-鿿]",text))>=24


def run(args):
    torch.set_num_threads(1)
    table=str.maketrans(json.loads((args.names/"phones.json").read_text()))
    batches={}
    for file in ([args.train] if args.train else [])+args.measure:
        with file.open() as f:
            batches[file]=list(map(json.loads,f))
    if args.train and any(not x[0].startswith('train_') for x in batches[args.train]):
        raise ValueError("Expected only training recordings")
    bank = project(args.articles,args.names,(r[2] for rows in batches.values() for r in rows),table)
    rules = {} if args.train else json.loads(args.load.read_text())
    for file,rows in batches.items():
        print("Phrase batch",file.name,len(rows),flush=True)
        supports=[collect(r[2],table,*bank) for r in rows]
        for key,acoustic in (("text",False),("peaks",True)):
            if acoustic and not args.train and args.text_only:
                continue
            if file==args.train:
                order=list(range(len(rows)))
                random.Random(925115).shuffle(order)
                seen=sorted(set(order)-set(order[::5]))
                valid=order[::5]
            else:
                valid=list(range(len(rows)))
            guesses=[options(r[2],r[-1],s,acoustic) for r,s in zip(rows,supports,strict=True)]
            print("Phrase mode",key,sum(map(len,guesses)),flush=True)
            if file==args.train:
                rules[key]=fit([rows[j] for j in seen],[guesses[j] for j in seen])
            assess([rows[j] for j in valid],[guesses[j] for j in valid],rules[key],training=file==args.train)
            del guesses
        del supports
        if file==args.train:
            args.output.write_text(json.dumps(rules))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--articles",type=Path,required=True)
    p.add_argument("--names",type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--train",type=Path)
    source.add_argument("--load",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--measure",type=Path,nargs="+",default=[])
    p.add_argument("--golden",type=Path)
    p.add_argument("--native",type=Path,nargs="+")
    p.add_argument("--budgets",action="store_true")
    p.add_argument("--text-only",action="store_true")
    args=p.parse_args()
    if args.train and not args.output:
        p.error("Specify --output for calibration")
    if args.budgets:
        if not args.load or not args.measure or args.native:
            p.error("Budgets require development outputs and a frozen rule")
        compare_budgets(args)
    elif args.native:
        if not args.golden or not args.load or args.measure:
            p.error("Native evaluation needs --load and --golden only")
        native_review(args)
    else:
        run(args)

