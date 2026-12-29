#!/usr/bin/env python3
"""Index whole monolingual training clips for a bilingual acoustic context experiment.

Usage: python scripts/prepare_whole_switches.py --speech readSpeech --dev sourceDev \
    --narration spokenR4 --out switchContext
Filter the proposed joint transcripts against the separate evaluation index before training.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import re

from pack_dialogue_training import protected
from songyan_omni.data_utils import tokenize_for_mer, to_simplified
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript


def eligible(record):
    key = record["group"]
    if (key not in ("cmn", "en") or key != record["lang"] or record.get("is_csw")
            or record.get("is_synth") or record.get("val_bucket") or record.get("is_regional")
            or not .8 <= record["duration"] <= 6.5 or "turn" in record or "span" in record):
        return
    if is_blacklisted_source(record["source"]) or uses_qwen_asr_transcript(record):
        raise ValueError("Unexpected transcript or audio source")
    units = tokenize_for_mer(record["text"])
    if key == "en" and 2 <= len(units) <= 9 and all(re.fullmatch("[a-z]+(?:'[a-z]+)?", t) for t in units):
        return " ".join(units)
    if key == "cmn" and 4 <= len(units) <= 18 and all(re.fullmatch("[一-鿿]", t) for t in units):
        return "".join(units)


def proposals(speech, held, rng, counts):
    pools = defaultdict(list)
    with (speech/"train.jsonl").open() as f:
        for i, item in enumerate(map(json.loads, f)):
            text = eligible(item)
            if text and not held.is_leaked(text, audio_id=item["member"])[0]:
                pools[item["lang"]].append((i, item["member"], text, item["duration"]))
    # Keep the two directions equally likely. Each clip is used at most once per
    # epoch, so short phrases cannot dominate merely because they fit many pairs.
    for lang, rows in pools.items():
        rng.shuffle(rows)
        counts[lang] = len(rows)
    for cn, en in zip(pools["cmn"], pools["en"]):
        if cn[3] + en[3] > 10.5:
            counts["long"] += 1
            continue
        zh_first = rng.getrandbits(1)
        a, b = (cn, en) if zh_first else (en, cn)
        text = a[2]+" "+b[2]
        if held.is_leaked(text)[0] or held.is_leaked(to_simplified(text))[0]:
            counts["dev_overlap"] += 1
            continue
        counts["zh_en" if zh_first else "en_zh"] += 1
        counts["multiword"] += int(len(en[2].split()) >= 3)
        counts["ms"] += round((a[3]+b[3])*1000)
        yield [a[:2], b[:2], text]


def run(args):
    held = protected(args.speech, args.dev)
    with (args.narration/"dev.jsonl").open() as dev:
        for row in map(json.loads, dev):
            held.add_sample(row["text"], row["member"])
    counts = Counter()
    args.out.mkdir(parents=True)
    path = args.out/"proposals.jsonl.gz"
    with gzip.open(path, "wt", compresslevel=4) as out:
        for choice in proposals(args.speech, held, random.Random(84219), counts):
            print(json.dumps(choice, ensure_ascii=False, separators=(",", ":")), file=out)
    print("Whole context proposals", dict(counts), "bytes", path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("speech", "dev", "narration", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
