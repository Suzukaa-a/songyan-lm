#!/usr/bin/env python3
"""Attribute recognition errors to spelling, pronunciation, insertions and omissions.

Usage: python scripts/diagnose_sound_errors.py --golden DIR --lexicon artifacts/v10 \
 --cmu artifacts/omni_study/cmudict/cmudict.dict --predictions MODEL_DIR ...
All predictions must already be fixed. Emits aggregate percentages only.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
from pathlib import Path
import re

from analyze_unified_csw import align, language
from songyan_omni.data_utils import VerifiedPhoneticViterbi, tokenize_for_mer
from songyan_omni.golden import load_clips
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def mandarin(keys, directory):
    # Only keep the words needed to read these fixed transcripts on a laptop.
    valid = frozenset(SongyanUnifiedTokenizer.load(directory/"tokenizer_v10.json").pinyin_to_id)
    lookup = {}
    with gzip.open(directory/"v9_word_py.tsv.gz", "rt") as f:
        for line in f:
            word, _, rest = line.partition("\t")
            if word not in keys:
                continue
            pronunciation, score, *_ = rest.split("\t")
            phones = tuple(pronunciation.split())
            if len(phones) == len(word) and all(p in valid for p in phones):
                if word not in lookup or float(score) > lookup[word][1]:
                    lookup[word] = (phones, float(score))
    return VerifiedPhoneticViterbi(lookup, valid)


def english(path):
    lookup = defaultdict(set)
    with path.open() as f:
        for line in f:
            head, *pron = line.split("#", 1)[0].split()
            lookup[head.split("(")[0]].add(tuple(re.sub("[012]", "", p) for p in pron))
    return lookup


def sounds(tokens, zh, en):
    result = []
    for kind, group in groupby(tokens, language):
        if kind != "zh":
            result.extend(en.get(t, ()) for t in group)
            continue
        text = "".join(group)
        phones = zh.convert(text)
        if phones is None:
            phones = [(zh.convert(c) or [None])[0] for c in text]
        result.extend({(p,)} if p else () for p in phones)
    return result


def error_classes(ref, hyp, zh, en):
    a, b = sounds(ref, zh, en), sounds(hyp, zh, en)
    pos, extra, _ = align(ref, hyp)
    count = Counter(insert=len(extra))
    for i, j in enumerate(pos):
        if j is None:
            count["delete"] += 1
        elif ref[i] != hyp[j]:
            if language(ref[i]) != language(hyp[j]):
                count["script"] += 1
            elif not a[i] or not b[j]:
                count["unknown"] += 1
            elif not set(a[i]).isdisjoint(b[j]):
                count["same"] += 1
            elif language(ref[i]) == "en" and any(align(x, y)[2] == 1 for x in a[i] for y in b[j]):
                count["one_phone"] += 1
            else:
                count["other"] += 1
    return count


def run(opts):
    splits = ("ascend_csw", "cs_dialogue_test", "contextasr_cmn", "contextasr_en")
    clips = [c for c in load_clips(opts.golden) if c.split in splits]
    results, words = {}, set()
    def tokenize(text, lang):
        tokens = tokenize_for_mer(text, lang=lang)
        for k, group in groupby(tokens, language):
            if k == "zh":
                s = "".join(group)
                words.update(s[i:j] for i in range(len(s)) for j in range(i+1, min(i+6, len(s))+1))
        return tokens
    refs = [tokenize(c.text, c.lang) for c in clips]
    for path in opts.predictions:
        hyps = {(v["split"], v["id"]): v["hyp"] for v in map(json.loads, (path/"predictions.jsonl").open())}
        results[path.name] = [tokenize(hyps[c.split, c.uid], c.lang) for c in clips]
    zh, en = mandarin(words, opts.lexicon), english(opts.cmu)
    keys = ("same", "one_phone", "unknown", "script", "other", "delete", "insert")
    print("pp MER", *keys, flush=True)
    for split in splits:
        for name, data in results.items():
            total = Counter()
            n = 0
            for c, ref, hyp in zip(clips, refs, data, strict=True):
                if c.split != split:
                    continue
                errs = error_classes(ref, hyp, zh, en)
                total.update({k: 100*v/len(ref) for k, v in errs.items()})
                n += 1
            print(split, name, round(sum(total.values())/n, 3), *(round(total[k]/n, 3) for k in keys), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("golden", "lexicon", "cmu"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--predictions", type=Path, nargs="+", required=True)
    run(p.parse_args())
