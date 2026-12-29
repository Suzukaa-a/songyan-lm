#!/usr/bin/env python3
"""Score a fixed set of unlabelled Mandarin development candidates with the shared keyboard.

Usage: python scripts/eval_homophone_pairs.py prepare --recordings dev.jsonl --index spelling.sykl \
    --queries queries.json.gz --labels local_metrics.npz
Then score --queries FILE --keyboard pool --initial UPDATE [--checkpoint STEP] --out scores.npz
or native --queries FILE --mobile keyboard.sym --lib LIB --tokenizer FILE --out scores.npz.
Use report --scores scores.npz --labels local_metrics.npz. Reference costs stay with the evaluator.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from songyan_omni.data_utils import _levenshtein, tokenize_for_mer
from songyan_omni.mobile_qat import prepare_keyboard
from songyan_omni.tokenizer import BOS_ID, EOS_ID
from songyan_omni.unified_batches import collate_text
from train_homophone_pairs import load_candidate


def prepare(args):
    from analyze_unified_csw import align
    from eval_phonetic_decode import (HAN, WordIndex, characters, plain, read_rows, sounds,
                                       tones, word_paths)
    index = WordIndex(args.index)
    tasks, groups, priors, lengths, edits, baselines, choices, locations = [], [], [], [], [], [], [], []
    for k, (split, _, ref, draft, acoustic) in enumerate(read_rows(args.recordings)):
        spans, _, joint = word_paths(index, draft, acoustic, 6, 3, 12)
        syllables = [plain(next(iter(col))) if s.codes else s.raw
                     for s in spans for col in (s.codes or [None])]
        labels = tokenize_for_mer(ref)
        lengths.append(max(1, len(labels)))
        baselines.append(_levenshtein(labels, tokenize_for_mer(draft)))
        for text, prior, cost in joint:
            tasks.append(["", syllables, text])
            edits.append(_levenshtein(labels, tokenize_for_mer(text)))
            priors.append([prior, cost])
            groups.append(k)
        if not HAN.fullmatch(draft):
            continue
        pos, _, _ = align(tokenize_for_mer(draft), labels)
        # Use only the emitted spelling for the prompt, including both neighbors.
        # Keep unlabelled and deleted positions in the query stream as well.
        voice = sounds(draft)
        for i, values in enumerate(characters(draft, acoustic)):
            alt = sorted((gap, c) for c, gap in values.items()
                         if c != draft[i] and gap <= 7. and voice[i] in tones(c))[:3]
            if not alt:
                continue
            a, b = max(0, i-3), min(len(draft), i+8)
            prompts = [plain(code) for code in voice[a:b]]
            for cost, c in [(0., draft[i]), *alt]:
                span = draft[a:i]+c+draft[i+1:b]
                choices.append([draft[max(0, a-20):a], prompts, span])
                locations.append((k, i, cost, pos[i] is not None and labels[pos[i]] == c))
    index.close()
    print("Development", len(lengths), "paths", len(tasks), "alternatives", len(choices))
    with gzip.open(args.queries, "wt", encoding="utf8") as f:
        json.dump(tasks+choices, f, ensure_ascii=False, separators=(",", ":"))
    np.savez_compressed(args.labels, groups=groups, edits=edits, lengths=lengths, baseline=baselines,
                        priors=priors, locations=locations)


@torch.inference_mode()
def score(net, tasks, device, typed, budget):
    tok = net.tok
    rows = []
    for left, phones, text in tasks:
        if typed:
            prefix = tok.encode_ime_pinyin(left, phones, "", add_eos=False)
            ids = tok.encode(text) + [EOS_ID]
        else:
            prefix = [BOS_ID, *tok.encode(left)]
            ids = tok.encode(text)
        rows.append((prefix+ids, len(prefix)))
    result = np.zeros(len(rows), dtype=np.float32)
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i][0]))
    start = 0
    while start < len(rows):
        n = max(1, budget//len(rows[order[start]][0]))
        indices = order[start:start+n]
        inputs, offsets, labels = collate_text([rows[i] for i in indices], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = net.net(inputs, return_logits=False)["hidden"].flatten(0, 1)
            z = net.logits(h.index_select(0, offsets))
        ll = z.gather(1, labels[:, None]).squeeze(1) - z.logsumexp(-1)
        sums = ll.new_zeros(len(indices)).scatter_add_(0, offsets // inputs.shape[1], ll)
        result[indices] = sums.cpu().numpy()
        start += n
    return result


def evaluate(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model = load_candidate(args.keyboard, args.initial, args.checkpoint).float().to(device)
    prepare_keyboard(model)
    with gzip.open(args.queries, "rt", encoding="utf8") as f:
        tasks = json.load(f)
    outputs = {}
    for typed in (False, True):
        key = "typed" if typed else "plain"
        values = score(model, tasks, device, typed, args.tokens)
        outputs[key] = values
        print(key, len(values), float(values.mean()), flush=True)
    if args.review_queries:
        # The Mandarin reader proposes whole units with different boundaries.
        # Score only their written context, without a phonetic prompt.
        with gzip.open(args.review_queries, "rt", encoding="utf8") as f:
            additional = json.load(f)
        outputs["review"] = score(model, additional, device, False, args.tokens)
        print("review", len(additional), flush=True)
    np.savez_compressed(args.out, **outputs)


def native_scores(net, tok, tasks, *, typed):
    # Keep one prefix per set of alternatives, just like sym_transcribe_ranked.
    # A composition may use the same left context as an adjacent composition.
    values = np.zeros(len(tasks), dtype=np.float32)
    start = 0
    while start < len(tasks):
        left, sounds, _ = tasks[start]
        stop = start+1
        while stop < len(tasks) and stop-start < 128 and tasks[stop][:2] == tasks[start][:2]:
            stop += 1
        prefix = tok.encode_ime_pinyin(left, sounds, "", add_eos=False) if typed else [BOS_ID, *net.encode(left)]
        offset = net.forward(prefix)
        values[start:stop] = net.rank(offset, [text for _, _, text in tasks[start:stop]],
                                       normalize=True, eos=typed)
        if start//2000 != stop//2000:
            print("Ranked", "typed" if typed else "plain", stop, len(tasks), flush=True)
        start = stop
    return values


def native_evaluate(args):
    from eval_mobile_runtime import Session
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer

    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    with gzip.open(args.queries, "rt", encoding="utf8") as f:
        tasks = json.load(f)
    net = Session(args.lib, args.mobile, 512)
    try:
        np.savez_compressed(args.out, plain=native_scores(net, tok, tasks, typed=False),
                            typed=native_scores(net, tok, tasks, typed=True))
    finally:
        net.close()


def report(args):
    labels = np.load(args.labels)
    ids, edits, sizes = labels["groups"], labels["edits"], labels["lengths"]
    lexical, acoustic = labels["priors"].T
    original = 100*labels["baseline"]/sizes
    cuts = np.r_[0, np.flatnonzero(np.diff(ids))+1, len(ids)]
    spans = [slice(i, j) for i, j in zip(cuts, cuts[1:])]
    locations = labels["locations"]
    boundaries = np.r_[0, np.flatnonzero((np.diff(locations[:, :2], axis=0) != 0).any(1))+1, len(locations)]
    contrasts = [slice(i, j) for i, j in zip(boundaries, boundaries[1:])]
    print("Greedy CTC", len(original), round(float(original.mean()), 4))
    for name in args.scores:
        print("Evaluation", name)
        for mode, values in np.load(name).items():
            if mode == "review":
                continue
            base, alt = values[:len(ids)], values[len(ids):]
            for kind, totals in (("lm", base), ("joint", .5*base-.25*lexical-acoustic)):
                best = [s.start+int(np.argmax(totals[s])) for s in spans]
                errors = 100*edits[best]/sizes
                print(mode, kind, round(float(errors.mean()), 4), int((errors < original).sum()),
                      int((errors > original).sum()))
            counts = Counter()
            for s in contrasts:
                target = locations[s, 3]
                if not target.any():
                    continue
                gold = int(target.argmax())
                pred = int(alt[s].argmax())
                counts["original" if gold == 0 else "alternative"] += 1
                counts["retained" if gold == 0 else "corrected"] += int(pred == gold)
            print(mode, dict(counts))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command, fields, op in [("prepare", ("recordings", "index", "queries", "labels"), prepare),
                                ("score", ("queries", "keyboard", "initial", "out"), evaluate),
                                ("native", ("queries", "tokenizer", "mobile", "lib", "out"), native_evaluate),
                                ("report", ("labels",), report)]:
        p = sub.add_parser(command)
        p.set_defaults(run=op)
        for field in fields:
            p.add_argument("--"+field, type=Path, required=True)
        if command == "score":
            p.add_argument("--checkpoint", type=Path)
            p.add_argument("--device", default="cuda")
            p.add_argument("--tokens", default=3072, type=int)
            p.add_argument("--review-queries", type=Path, help="Unlabelled alternatives from the Mandarin reader")
        if command == "report":
            p.add_argument("--scores", type=Path, nargs="+", required=True)
    options = parser.parse_args()
    options.run(options)
