#!/usr/bin/env python3
"""Find internal hesitations in otherwise well-matched, complete training utterances.

Usage: python scripts/prepare_verbatim_speech.py --speech readSpeech --review fullVoiceAudit \
    --dev sourceDev --narration spokenR4 --held holdoutSG --out verbatimSpeech
Keep the original transcript. The output is a candidate list for a separate audio check.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from analyze_unified_csw import profile
from mine_dialogue_turns import parse_dialogue
from mine_spoken_switches import records, render
from pack_dialogue_training import protected
from songyan_omni.data_utils import tokenize_for_mer, to_simplified


FILLERS = frozenset("啊嗯呃哦噢欸诶") | {"uh", "um", "hmm"}
DISCOURSE = {"那个", "这个", "就是"}
UNSAFE_REPEAT = re.compile(r"[不无非没未别勿唔零一二两三四五六七八九十百千万亿\d]")


def insertion_kind(ref, i, extra):
    # Neither sound at a cut has two matching anchors. Adjacent repetition is
    # restricted to short, non-numeric Chinese units to avoid revising negation.
    if not 0 < i < len(ref) or not 1 <= len(extra) <= 2:
        return
    phrase = "".join(extra)
    if all(w in FILLERS for w in extra):
        return "hesitation"
    if phrase in DISCOURSE:
        return "discourse"
    if UNSAFE_REPEAT.search(phrase) or not re.fullmatch("[一-鿿]{1,2}", phrase):
        return
    if ref[max(0, i-len(extra)):i] == extra or ref[i:i+len(extra)] == extra:
        return "repeat"


def candidate(ref, review):
    if review["dropped"] or review["edits"] > max(1, .12*len(ref)):
        return
    eligible = []
    for pos, tokens in review["added"]:
        kind = insertion_kind(ref, pos, tokens)
        if kind:
            eligible.append((pos, tokens, kind))
    # Keep local edits only when most of the utterance is accounted for.
    if not eligible or len(eligible) > 3 or review["edits"] - sum(len(t) for _, t, _ in eligible) > 1:
        return
    alt = ref.copy()
    for pos, tokens, _ in sorted(eligible, reverse=True):
        alt[pos:pos] = tokens
    if tokenize_for_mer(render(alt)) != alt:
        return
    return render(alt), eligible


def selection(args, stats):
    import pyarrow.parquet as pq

    held = protected(args.speech, args.dev)
    with (args.narration/"dev.jsonl").open() as f:
        for row in map(json.loads, f):
            held.add_sample(row["text"], row["member"])
    paths = sorted(args.held.glob("test-*.parquet"))
    if len(paths) != 17:
        raise ValueError("Supply all 17 conversation test partitions")
    for file in paths:
        for text in pq.read_table(file, columns=["answer"]).column("answer").to_pylist():
            words, turns, _ = parse_dialogue(text)
            held.add_sample(text)
            if words:
                held.add_sample(render(words))
                for lo, hi in turns:
                    held.add_sample(render(words[lo:hi]))
    with gzip.open(args.review/"review.jsonl.gz", "rt") as f:
        proposals = {r["line"]: r for r in map(json.loads, f)}
    for i, row in records(args.speech):
        if i not in proposals:
            continue
        p = proposals.pop(i)
        ref = tokenize_for_mer(row["text"])
        if (p["member"] != row["member"] or len(ref) != p["units"] or row.get("val_bucket")
                or "span" in row or "turn" in row):
            raise ValueError("Audit does not match this intact training split")
        stats["audited"] += 1
        stats["units"] += len(ref)
        decision = candidate(ref, p)
        if not decision:
            continue
        text, changes = decision
        if any(held.is_leaked(s, audio_id=row["member"])[0]
               for s in (row["text"], to_simplified(row["text"]), text, to_simplified(text))):
            stats["held"] += 1
            continue
        switches = profile(ref)[1]
        stats["selected"] += 1
        stats["seconds"] += round(row["duration"], 1)
        stats["exact_remainder"] += int(p["edits"] == sum(len(t) for _, t, _ in changes))
        for pos, tokens, kind in changes:
            stats[kind] += 1
            stats["inserted"] += len(tokens)
            stats["switch"] += int(pos in switches)
        yield [[i, row["member"]], row["text"], text, changes]
    if proposals:
        raise ValueError("The reviewed speech contains unknown training records")


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    path = args.out/"proposals.jsonl.gz"
    with gzip.open(path, "wt", compresslevel=5) as f:
        for item in selection(args, stats):
            print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=f)
    stats["seconds"] = round(stats["seconds"])
    print("Verbatim", dict(stats), "bytes", path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("speech", "review", "dev", "narration", "held", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
