#!/usr/bin/env python3
"""Compare the detachable keyboard with acoustic search on held-out speech.

Usage: python scripts/audit_keyboard_search.py --pool pool --acoustic sense_small \
    --base turnRouted/step_001400.pt --data sourceDev --golden public_eval --speech readSpeech

The 18-character context matches native decoding. The second setting gives the same
keyboard all surrounding words. Reference-guided edits measure opportunity separately.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import monotonic
import math

import torch

from eval_unified_typing import rank
from eval_upper_expert import load_evaluation_trunk
from songyan_omni.ctc_beam import block_candidates
from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from train_long_speech import detect, heldout, load_detector
from validate_source_speech import conversation, readings


def candidates(tok, ids, scores, width):
    frames = [(s[0], [(k, p) for k, p in zip(row, s[1:], strict=True) if s[0] <= 8 and p >= -8])
              for row, s in zip(ids, scores, strict=True)]
    groups = block_candidates(frames, tok.decode, width, 40)
    chunks = []
    for group in groups:
        top = max(group.values())
        chunks.append([(part, score-top) for part, score in sorted(group.items(), key=lambda p:-p[1])
                       if score >= top-8])
    return chunks


def contexts(chunks):
    best = [chunk[0][0] for chunk in chunks]
    for index, chunk in enumerate(chunks):
        left, right = "".join(best[:index]), "".join(best[index+1:])
        yield [(part, acoustic, (left[-18:]+part+right[:18]).strip(), (left+part+right).strip())
               for part, acoustic in chunk]


def choose(groups, lm, *, gap=2., weight=.1, bonus=8., full=False):
    def score(item):
        logp, length = lm[item[3 if full else 2]]
        return item[1] + weight*(logp+bonus*length)
    return "".join(max((p for p in g if p[1] >= -gap), key=score)[0] if len(g) > 1 else g[0][0]
                   for g in groups)


def assisted(groups, errors, gap):
    # This is a diagnostic, not a decoder. Greedy edits give a lower bound on
    # available corrections even if a word falls across two acoustic blocks.
    parts = [g[0][0] for g in groups]
    for i, group in enumerate(groups):
        before, after = "".join(parts[:i]), "".join(parts[i+1:])
        parts[i] = min((p[0] for p in group if p[1] >= -gap), key=lambda s: errors(before+s+after))
    return "".join(parts)


def measure(draft, cases, results):
    tok = draft.speech.tokenizer
    choices = list(dict.fromkeys(item[k] for *_, groups in cases for g in groups if len(g) > 1
                                 for item in g for k in (2, 3) if item[k]))
    lm = {"": (0., 0)}
    if choices:
        values, _, _ = rank(draft.keyboard, tok, [("", v) for v in choices], 16)
        lm.update((v, (score, len(tok.encode(v)))) for v, score in zip(choices, values, strict=True))
    for text, lang, group, raw, groups in cases:
        truth = tokenize_for_mer(text, lang=lang)
        cache = {}

        def errors(hyp):
            if hyp not in cache:
                cache[hyp] = 100*distance(truth, tokenize_for_mer(hyp, lang=lang))/max(1, len(truth))
            return cache[hyp]

        options = dict(greedy=raw, acoustic=choose(groups, lm, weight=0.), local=choose(groups, lm),
                       wide=choose(groups, lm, gap=8.), full=choose(groups, lm, gap=8., full=True),
                       stronger=choose(groups, lm, gap=8., full=True, weight=.35),
                       best2=assisted(groups, errors, 2.), best8=assisted(groups, errors, 8.))
        for key, value in options.items():
            results[group][key].append(errors(value))


@torch.inference_mode()
def run(args):
    draft, trunk = load_evaluation_trunk(args)
    detector = load_detector(args.pool/"voice.pt")
    samples = [ex for ex, _ in conversation(args.data, args.golden)]
    samples.extend(x for x, _ in readings(args.data, args.books))
    samples.extend(x for x in heldout(args.speech, 2000, join_limit=32*16000)
                   if x[-1] in ("en_long", "cmn_long", "csw_long"))
    samples.sort(key=lambda ex: len(ex[0]))
    results = defaultdict(lambda: defaultdict(list))
    begin = monotonic()
    with trunk.attach(draft.speech.encoder) as routes:
        for i in range(0, len(samples), args.batch):
            batch = samples[i:i+args.batch]
            routes.clear()
            z, sizes, h, q = acoustic_forward(draft, [ex[0] for ex in batch])
            accepted = detect(detector, h, q, sizes) >= math.log(.0001/.9999)
            predictions = draft.speech.decode(z, sizes)
            top, loc = z[..., 1:].topk(8, dim=-1)
            ids = draft.speech.ids[loc+1].tolist()
            scores = (torch.cat((z[..., :1], top), -1)-top[..., :1]).tolist()
            del z
            cases = []
            for (_, text, lang, group), raw, keep, seq, value, n in zip(
                    batch, predictions, accepted.tolist(), ids, scores, sizes, strict=True):
                chunks = candidates(draft.speech.tokenizer, seq[:n], value[:n], args.width) if keep else []
                cases.append((text, lang, group, raw if keep else "", list(contexts(chunks))))
            measure(draft, cases, results)
            if not i or not i%(args.batch*10):
                print("Compared", i+len(batch), len(samples), round(monotonic()-begin, 1), flush=True)
    draft.close()
    for group, stats in sorted(results.items()):
        print("Keyboard", group, len(stats["greedy"]), {k:round(sum(v)/len(v), 3) for k,v in stats.items()},
              flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("pool", "acoustic", "base", "data", "golden", "speech", "shared"):
        parser.add_argument("--"+name, type=Path, required=name != "shared")
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--books", type=int, default=80)
    run(parser.parse_args())
