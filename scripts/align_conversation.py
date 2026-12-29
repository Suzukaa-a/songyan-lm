#!/usr/bin/env python3
"""Create bilingual training prompts by exchanging aligned phrases of public Tatoeba translations.

Usage: python scripts/align_conversation.py --root public_text/tatoeba
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import re

import numpy as np

from prepare_bilingual_speech import VOICES, normalize


ZH_FN = set("""我 你 他 她 我们 你们 他们 这 这个 那 那个 那些 什么 谁 哪里 哪 这里 那里 就 有 很 没
么 只 怎么 为什么 一些 一 已经 是 也 了 在 给 为 的 去 说 觉得 没有 里面 上 下 个 要 而 更 多
被 吗 呢 吧 好 会 告诉 让 去 不能 也许 还 过 能 想 可以 什么时候 知道 和 着 这么""".split())
EN_FN = set("""that the then at to its there here are have can how were had and been not all need why
more many with because whom through could any again had has must these their for your mine where here
are might never very does when over also are which really this once only too always hers asked who whether
was some want tell should ever really came did going been has will said say something another about
than has much our will what wants anything won't isn't don't didn't can't you him she her his they would
tom mary john boston australia them every there father mother""".split())
EDGE = set("""is am are be been have was has had were for the a an because yet that if don't doesn't i by
i'm as not since must will would that at from he in they or and of his her it she you me him why
we should very did with to this all my mary tom your their our but does so just some than also its which""".split())
PUNCT = set(".,!?，。？！；、”“ ")


def encode(sentences):
    index = {}
    ids = []
    for words in sentences:
        ids.extend(index.setdefault(word, len(index)) for word in words)
    return np.asarray(ids, np.int32)


def estimates(target_position, combination, group, weight, iterations=7):
    # IBM Model 1 with a weak diagonal position prior. Fit each direction independently.
    score = weight.copy()
    for _ in range(iterations):
        z = np.bincount(target_position, weights=score)
        posterior = score / z[target_position]
        counts = np.bincount(combination, weights=posterior)
        mass = np.bincount(group, weights=counts)
        table = counts / mass[group]
        score = table[combination] * weight
    return table, posterior


def fit(segments):
    left = encode(a for a, _ in segments)
    right = encode(b for _, b in segments)
    n = np.array([len(a) for a, _ in segments], dtype=np.int32)
    m = np.array([len(b) for _, b in segments], dtype=np.int32)
    pos = np.repeat(np.arange(len(segments), dtype=np.int32), n*m)
    offsets = np.cumsum(n*m, dtype=np.int64)
    local = np.arange(len(pos), dtype=np.int32) - (offsets-n*m)[pos]
    x = local // m[pos]
    y = local % m[pos]
    a = (np.cumsum(n)-n)[pos]+x
    b = (np.cumsum(m)-m)[pos]+y
    weight = np.exp(-1.75*np.abs((x+.5)/n[pos] - (y+.5)/m[pos]))
    pairs, index = np.unique(left[a].astype(np.int64)*len(right)+right[b], return_inverse=True)
    index = index.astype(np.int32)
    first, p = estimates(b, index, pairs//len(right), weight)
    second, q = estimates(a, index, pairs%len(right), weight)
    seen = np.bincount(index)
    # A pair that appears only once has no independent support.
    support = np.sqrt(first * second) * np.minimum(seen/4., 1.)
    signal = np.sqrt(p*q) * support[index]
    return signal, offsets


def phrase_options(zh, en, scores):
    # Only replace complete words with reciprocal alignments, with no crossing links.
    right = scores.argmax(1)
    left = scores.argmax(0)
    pairs = [(i, int(j)) for i,j in enumerate(right)
             if left[j] == i and scores[i, j] >= .065 and zh[i] not in PUNCT]
    chars = sum(len(w) for w in zh if w not in PUNCT)
    for k, (i, j) in enumerate(pairs):
        for t in range(k, min(k+4, len(pairs))):
            u = pairs[t][0]+1
            segment = sorted(b for _, b in pairs[k:t+1])
            j0, j1 = segment[0], segment[-1]+1
            chosen = en[j0:j1]
            if u-i > 4 or j1-j0 > 5 or any(w in PUNCT for w in zh[i:u]):
                continue
            if chosen[0] in EDGE or chosen[-1] in EDGE:
                continue
            if not any(len(w) >= 3 and w not in EN_FN and "'" not in w for w in chosen):
                continue
            if any(s in ("tom", "mary") for s in chosen):
                continue
            if any((i <= a < u) != (j0 <= b < j1) for a,b in pairs):
                continue
            if " ".join(zh[i:u]) in ZH_FN or not any(w not in ZH_FN for w in zh[i:u]):
                continue
            remainder = chars-sum(len(w) for w in zh[i:u])
            if remainder < 3 or not .06 <= len(chosen)/(remainder+len(chosen)) <= .55:
                continue
            if u < len(zh) and zh[u] in ("着", "了", "过") and chosen[-1].endswith(("ed", "ing")):
                continue
            # Phrases may include one weakly aligned function word in the middle.
            if len(chosen) > len(segment)+1 or u-i > len(segment)+1:
                continue
            confidence = min(scores[a,b] for a,b in pairs[k:t+1])
            text = normalize("".join(zh[:i])+" "+" ".join(chosen)+" "+"".join(zh[u:]))
            yield float(confidence), tuple(chosen), text


def construct(args):
    import jieba
    pairs, rows = [], []
    with gzip.open(args.root/"translations_training.jsonl.gz","rt") as source:
        for row in map(json.loads, source):
            i, chinese, a, j, english, b = row
            first = [w for w in jieba.cut(chinese, HMM=False) if w.strip()]
            second = re.findall("[a-z]+(?:'[a-z]+)?", english.lower().replace("’", "'"))
            if first and second:
                pairs.append((first, second))
                rows.append(row)
    signal, offsets = fit(pairs)
    print("Pairs", len(pairs), "word comparisons", len(signal), flush=True)
    rng = random.Random(args.seed)
    proposals = []
    for k, ((zh, en), end) in enumerate(zip(pairs, offsets, strict=True)):
        scores = signal[end-len(zh)*len(en):end].reshape(len(zh),len(en))
        for confidence, phrase, text in phrase_options(zh, en, scores):
            priority = confidence**.35 * (1.+.2*min(len(phrase), 4))*rng.uniform(.8, 1.2)
            proposals.append((priority, k, phrase, text))
    chosen, phrases, words, credits = set(), Counter(), Counter(), set()
    output, lengths = [], Counter()
    for _, k, phrase, text in sorted(proposals, reverse=True):
        i, chinese, user_c, j, english, user_e = rows[k]
        if i in credits or text in chosen or phrases[phrase] >= args.per_phrase:
            continue
        if "汤姆" in text and rng.random() > .08:
            continue
        chosen.add(text)
        credits.add(i)
        words.update(phrase)
        phrases[phrase] += 1
        lengths[len(phrase)] += 1
        output.append(dict(origin="tatoeba", origin_id=i+"-"+j, text=text, voice=rng.choice(VOICES),
                           construction="aligned", credits=dict(cmn=user_c, eng=user_e)))
    rng.shuffle(output)
    filename = args.root / "switches.jsonl.gz"
    with gzip.open(filename, "wt", compresslevel=4) as f:
        for row in output:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print("Prompts", len(output), "phrases", len(phrases), "words", len(words), "lengths", lengths,
          "bytes", filename.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--per-phrase", type=int, default=24)
    p.add_argument("--seed", type=int, default=4703)
    construct(p.parse_args())
