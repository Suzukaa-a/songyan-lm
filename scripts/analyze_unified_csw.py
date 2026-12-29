#!/usr/bin/env python3
"""Compare paired language switches, English spans and Mandarin characters on the same utterances.

Usage: PYTHONPATH=src python scripts/analyze_unified_csw.py --golden DIR --predictions DIR ... --out FILE
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.golden import load_clips

SPLITS = ("ascend_csw", "cs_dialogue_test")
HESITATIONS = set("呃嗯啊诶噢哦喔欸") | {
    "um", "uh", "erm", "er", "eh", "ah", "hmm", "hm", "mm", "mmm", "mhm", "uhm", "oh",
}
NEGATION_MARKERS = set("不没别勿未无甭") | {"no", "not", "never", "none", "nothing", "without", "cannot"}
NEGATIVE_STEMS = set("ain aren can couldn didn doesn don hadn hasn haven isn mustn needn shan shouldn wasn weren won wouldn".split())
SPOKEN_NUMERALS = set("零〇一二两三四五六七八九十百千万亿")


def body(tokens):
    """Ignore at most one initial hesitation, preserving standalone replies."""
    if tokens and tokens[0] in HESITATIONS and any(t not in HESITATIONS for t in tokens[1:]):
        return tokens[1:]
    return tokens


def negations(tokens):
    for i, word in enumerate(tokens):
        # MER splits both straight and curly apostrophes: "didn’t" becomes "didn", "t".
        if word == "t" and i and tokens[i-1] in NEGATIVE_STEMS:
            yield "not"
        elif word.endswith("n't"):
            yield "not"
        elif word in NEGATION_MARKERS:
            yield word


def content_errors(ref, hyp):
    # Keep the original benchmark intact. Re-align after stripping the
    # optional prefix so errors at the language boundary remain observable.
    a, b = body(ref), body(hyp)
    stats = errors(a, b)
    stats["skipped_ref_onset"] = len(ref) - len(a)
    stats["skipped_hyp_onset"] = len(hyp) - len(b)
    # Markers flag clips for listening. They do not determine semantic parity.
    for name, extract in (
        ("digits", lambda ts: (w for w in ts if any(ch.isdigit() for ch in w))),
        ("spoken_numerals", lambda ts: (w for w in ts if w in SPOKEN_NUMERALS)),
        ("negation", negations),
    ):
        left, right = list(extract(a)), list(extract(b))
        if left or right:
            stats[name+"_clips"] = 1
            stats[name+"_changed"] = int(left != right)
    return stats


def language(token):
    if re.search("[a-z]", token):
        return "en"
    return "num" if token.isdigit() else "zh"


def align(ref, hyp):
    """Levenshtein alignment with diagonal tie break. Keep insertion slots separate."""
    n, m = len(ref), len(hyp)
    cost = [list(range(m+1))]
    for i, token in enumerate(ref, start=1):
        row = [i]
        for j, other in enumerate(hyp, start=1):
            row.append(min(row[-1]+1, cost[-1][j]+1, cost[-1][j-1]+(token != other)))
        cost.append(row)
    pos, insert = [None] * n, []
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i-1][j-1] + (ref[i-1] != hyp[j-1]):
            pos[i-1] = j-1
            i, j = i-1, j-1
        elif i and cost[i][j] == cost[i-1][j] + 1:
            i -= 1
        else:
            insert.append((i, j-1))
            j -= 1
    return pos, insert, cost[-1][-1]


def profile(ref):
    kinds = list(map(language, ref))
    transitions = [i for i in range(1, len(kinds)) if {kinds[i-1], kinds[i]} == {"zh", "en"}]
    spans = [(m.start(), m.end()) for m in re.finditer("e+", "".join(k[0] for k in kinds))]
    return kinds, transitions, spans


def errors(ref, hyp):
    kinds, edges, spans = profile(ref)
    pos, extra, distance = align(ref, hyp)
    exact = [j is not None and ref[i] == hyp[j] for i, j in enumerate(pos)]
    stats = Counter(units=len(ref), edits=distance, clips=1, exact_clips=int(ref == hyp),
                    transitions=len(edges), spans=len(spans), insertions=len(extra),
                    both=int(bool(edges)), runaway=int(len(hyp) > 2.2 * len(ref) and len(hyp)-len(ref) >= 8))
    for i, lang in enumerate(kinds):
        stats[lang] += 1
        if not exact[i]:
            stats[lang+"_miss"] += 1
            j = pos[i]
            if j is None:
                stats[lang+"_deleted"] += 1
            else:
                stats[lang+"_to_"+language(hyp[j])] += 1
    for _, j in extra:
        stats[language(hyp[j])+"_inserted"] += 1
    for i in edges:
        stats["into_"+kinds[i]] += 1
        stats["first_"+kinds[i]+"_correct"] += int(exact[i])
        if not exact[i]:
            # This is an observed substitution, not a claim about the causal gate decision.
            other = "deleted" if pos[i] is None else "to_"+language(hyp[pos[i]])
            stats["first_"+kinds[i]+"_"+other] += 1
        if exact[i-1] and exact[i] and pos[i] == pos[i-1] + 1:
            stats["joined_correct"] += 1
    for a, b in spans:
        if all(exact[a:b]) and pos[b-1] - pos[a] == b-a-1:
            stats["span_correct"] += 1
    return stats


def summarize(stats):
    c = Counter()
    for row in stats:
        c.update(row)
    metrics = {}
    for name, numerator, denominator in [
        ("micro_mer", "edits", "units"), ("english_miss", "en_miss", "en"),
        ("chinese_miss", "zh_miss", "zh"), ("switch_exact", "joined_correct", "transitions"),
        ("first_english_correct", "first_en_correct", "into_en"),
        ("first_chinese_correct", "first_zh_correct", "into_zh"),
        ("first_english_deleted", "first_en_deleted", "into_en"),
        ("first_english_as_han", "first_en_to_zh", "into_en"),
        ("first_english_other_english", "first_en_to_en", "into_en"),
        ("span_exact", "span_correct", "spans"), ("sentence_exact", "exact_clips", "clips"),
    ]:
        if c[denominator]:
            metrics[name] = round(100 * c[numerator] / c[denominator], 3)
    metrics["mer"] = round(float(np.mean([100 * r["edits"]/max(r["units"], 1) for r in stats])), 3)
    metrics["counts"] = dict(c)
    return metrics


def compare(rows, reference, other):
    delta = np.array([(b["edits"] - a["edits"]) / max(a["units"], 1) for a, b in zip(reference, other, strict=True)])
    # Speaker IDs are exposed for CS-Dialogue. ASCEND only supplies per-clip IDs in this manifest.
    groups = defaultdict(list)
    for r, change in zip(rows, delta, strict=True):
        speaker = re.search(r"_U(\d+)_", r.uid)
        groups[speaker[1] if speaker else r.uid].append(change)
    sizes = np.array([len(v) for v in groups.values()])
    sums = np.array([sum(v) for v in groups.values()])
    draws = np.random.default_rng(93207).integers(0, len(groups), (4000, len(groups)))
    ci = np.quantile(100 * sums[draws].sum(1) / sizes[draws].sum(1), [.025, .975])
    return dict(delta_pp=round(100 * delta.mean(), 3), ci95_pp=ci.round(3).tolist(),
                groups=len(groups), wins=int((delta < 0).sum()), losses=int((delta > 0).sum()),
                ties=int((delta == 0).sum()))


def data_profile(texts):
    n = en = units = switches = english_clips = both = 0
    for text in texts:
        ref = tokenize_for_mer(text)
        kinds, edges, _ = profile(ref)
        n += 1
        en += kinds.count("en")
        units += len(ref)
        switches += len(edges)
        english_clips += "en" in kinds
        both += "en" in kinds and "zh" in kinds
    return dict(clips=n, with_english=english_clips, mixed=both, avg_switches=round(switches/max(1,n), 3),
                english_share_pct=round(100*en/max(1,units), 3))


def analyze(clips, runs):
    results = {}
    for split in SPLITS:
        rows = [c for c in clips if c.split == split]
        refs = [tokenize_for_mer(c.text, lang=c.lang) for c in rows]
        block = {"reference": data_profile(c.text for c in rows)}
        baseline = None
        for name, predictions in runs.items():
            hyps = [tokenize_for_mer(predictions[c.split, c.uid], lang=c.lang) for c in rows]
            stats = [errors(a, b) for a, b in zip(refs, hyps, strict=True)]
            result = summarize(stats)
            content = [content_errors(a, b) for a, b in zip(refs, hyps, strict=True)]
            result["content"] = summarize(content)
            if baseline is None:
                baseline = stats, content
            else:
                result["paired"] = compare(rows, baseline[0], stats)
                result["content"]["paired"] = compare(rows, baseline[1], content)
            block[name] = result
        results[split] = block
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--training", type=Path)
    args = ap.parse_args()
    runs = {}
    for path in args.predictions:
        preds = {(row["split"], row["id"]): row["hyp"] for row in map(json.loads, (path / "predictions.jsonl").open())}
        runs[path.name] = preds
    results = analyze(load_clips(args.golden), runs)
    if args.training:
        results["mixed_training"] = data_profile(r["text"] for r in map(json.loads, args.training.open()) if r["is_csw"])
    args.out.write_text(json.dumps(results, indent=2))
    for split, block in results.items():
        print(split)
        for key, val in block.items():
            if not isinstance(val, dict):
                print(key, val)
                continue
            brief = {k: v for k, v in val.items() if k not in ("counts", "content")}
            if "content" in val:
                brief["content_mer"] = val["content"]["mer"]
            print(key, brief)


if __name__ == "__main__":
    main()
