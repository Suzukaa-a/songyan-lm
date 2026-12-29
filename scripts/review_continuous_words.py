#!/usr/bin/env python3
"""Compare natural pauses with the original captions using two independent acoustic encoders.

Usage: python scripts/review_continuous_words.py --speech spokenPassage uncutTraining fastContinuous \
    --teacher experts/FireRed2 --paraformer DIR --out candidateWords
Only proposed additions are saved, separately from the original transcripts. Check held-out overlap before use.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import torch

from analyze_unified_csw import align
from mine_spoken_switches import render
from prepare_verbatim_speech import insertion_kind
from songyan_omni.cross_tokenizer import FireRedAcoustics
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.speech_curriculum import continuous_training
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import read_record


def anchored(ref, hyp):
    """Require an exact match on both sides, including timing relative to repeated words."""
    pos, extras, edits = align(ref, hyp)
    if edits > .22*len(ref):
        return set()
    candidates = defaultdict(list)
    for i, j in reversed(extras):
        candidates[i].append(hyp[j])
    result = set()
    for slot, tokens in candidates.items():
        if not 2 <= slot <= len(ref)-2:
            continue
        left, right = pos[slot-1], pos[slot]
        if left is None or right is None:
            continue
        if pos[slot-2] != left-1 or pos[slot+1] != right+1:
            continue
        if ref[slot-2:slot+2] != hyp[left-1:left+1]+hyp[right:right+2]:
            continue
        if right-left == len(tokens)+1:
            result.add((slot, tuple(tokens)))
    return result


def reconciled(text, first, second):
    ref = tokenize_for_mer(text)
    a = anchored(ref, tokenize_for_mer(first))
    b = anchored(ref, tokenize_for_mer(second))
    changes = []
    for slot, words in sorted(a & b):
        # Leave negations, quantities, ordinary content and mixed-language spelling alone.
        kind = insertion_kind(ref, slot, list(words))
        if not kind:
            phrase = "".join(words)
            if not re.fullmatch("(?:的|地|得|了|着|嘛|呢|吧|哎|哈|啦|呀|哇|啊|哟|唉|额|哼|然后|所以|那么|就是说)", phrase):
                continue
            kind = "spoken"
        changes.append((slot, words, kind))
    if not changes or sum(len(t) for _, t, _ in changes) > max(3, .07*len(ref)):
        return None
    result = ref.copy()
    for slot, words, _ in reversed(changes):
        result[slot:slot] = words
    restored = render(result)
    if tokenize_for_mer(restored) != result:
        return None
    return restored, changes


def switches(roots):
    """Keep only complete bilingual training utterances, including their original archive offsets."""
    for root in roots:
        with (root/"train.jsonl").open() as stream:
            for r in map(json.loads, stream):
                if r["group"] != "csw" or r.get("is_synth") or "turn" in r or "span" in r:
                    continue
                if r.get("val_bucket") or is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r):
                    raise ValueError("Unexpected source for review")
                if not re.search("yodas|MERaLiON", r["source"], re.IGNORECASE):
                    continue
                r["tar"] = str((root/"real_shards"/r["tar"]).resolve(strict=True))
                yield r


@torch.inference_mode()
def run(args):
    from funasr import AutoModel
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.16)
    args.out.mkdir(exist_ok=True)
    if args.switches:
        cases = sorted(switches(args.speech), key=lambda r: r["duration"])
        print("Caption sources", dict(Counter(r["source"] for r in cases)), flush=True)
    else:
        cases = [r for k, r in continuous_training(args.speech) if k in ("cmn", "csw")]
    print("Caption inputs", len(cases), flush=True)
    para = AutoModel(model=str(args.paraformer), device="cuda:0", disable_update=True, disable_pbar=True,
                     disable_log=True, trust_remote_code=False)
    teacher = FireRedAcoustics(args.teacher, torch.device("cuda"))
    counts = Counter()
    start = monotonic()
    path = args.out/"proposals.jsonl.gz"
    with gzip.open(path, "wt", compresslevel=3) as f, ThreadPoolExecutor(4) as pool:
        for i in range(0, len(cases), args.batch):
            part = cases[i:i+args.batch]
            waves = list(pool.map(lambda r: read_record(Path("."), r), part))
            predictions = para.generate(input=waves, batch_size=args.batch)
            other = teacher.transcribe_ctc(waves, None)
            for row, p, q in zip(part, predictions, other, strict=True):
                change = reconciled(row["text"], p.get("text", ""), q)
                if not change:
                    continue
                proposal, edits = change
                counts["rows"] += 1
                counts[row["group"]] += 1
                for _, inserted, kind in edits:
                    counts[kind] += len(inserted)
                print(json.dumps([row["source"], row["id"], row["text"], proposal, edits],
                                 ensure_ascii=False, separators=(",", ":")), file=f)
            if i % (20*args.batch) == 0:
                print("Caption matches", i+len(part), len(cases), dict(counts), round(monotonic()-start, 2),
                      flush=True)
    print("Caption additions", dict(counts), path.stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--speech", type=Path, nargs="+", required=True)
    for name in ("teacher", "paraformer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--switches", action="store_true", help="Audit natural mixed training recordings")
    p.add_argument("--batch", type=int, default=18)
    run(p.parse_args())
