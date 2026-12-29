#!/usr/bin/env python3
"""Locate single-edit improvements that the first-pass CTC lattice has already discarded.

Usage: python scripts/audit_speech_alternatives.py --pool pool --speech readSpeech --acoustic sense_small \
    --data sourceDev --golden public_eval --base turnRouted/step_001400.pt --router speechMode/step_000800.pt

The recognizer sees validation audio only. Substitutions, insertions and removals are
tested independently, using references only after decoding. These counts are a
diagnostic for the first view, not a recognition score or a realizable oracle.
"""

from argparse import ArgumentParser
from collections import defaultdict, Counter
from pathlib import Path
from time import monotonic
import math

import torch

from analyze_unified_csw import align, language
from eval_upper_expert import load_evaluation_trunk, restore, route_at_trunk
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.surface_ctc import SurfaceCTC
from train_long_speech import heldout, detect, load_detector
from validate_source_speech import conversation, readings


def edits(ref, hyp):
    positions, extras, _ = align(ref, hyp)
    next_position = len(hyp)
    for i in reversed(range(len(ref))):
        pos = positions[i]
        word = ref[i]
        if pos is None:
            yield language(word)+"_missing", hyp[:next_position]+[word]+hyp[next_position:]
        else:
            if hyp[pos] != word:
                yield language(word)+"_as_"+language(hyp[pos]), hyp[:pos]+[word]+hyp[pos+1:]
            next_position = pos
    for _, pos in extras:
        yield language(hyp[pos])+"_extra", hyp[:pos]+hyp[pos+1:]


def restricted(logits):
    """Keep blank plus up to eight nonblank labels under the mobile search cutoffs."""
    peaks, labels = logits[..., 1:].topk(8, dim=-1)
    gap = logits[..., :1] - peaks[..., :1]
    valid = (gap <= 8.) & (peaks - peaks[..., :1] >= -8.)
    z = torch.full_like(logits, -1.e30)
    z[..., 0] = logits[..., 0]
    z.scatter_(-1, labels+1, torch.where(valid, peaks, -1.e30))
    return z


def impact(surface, logits, hypotheses):
    # Keep the entire rest of the utterance fixed, but sum over all tokenizations
    # and frame assignments of each alternative, including optional punctuation.
    scores = []
    for start in range(0, len(hypotheses), 10):
        rows = hypotheses[start:start+10]
        lengths = [len(logits)]*len(rows)
        x = logits.unsqueeze(0).expand(len(rows), -1, -1)
        scores.extend(surface.losses(x, lengths, rows).tolist())
    if not math.isfinite(scores[0]):
        return [None]*(len(scores)-1)
    return [v-scores[0] for v in scores[1:]]


def examine(surface, z, ref, hyp, stats):
    candidates = list(edits(ref, hyp))
    stats["all"]["n"] += 1
    if not candidates:
        return
    options = [hyp] + [t for _, t in candidates]
    values = [" ".join(t) for t in options]
    raw = impact(surface, z, values)
    limited = impact(surface, restricted(z), values)
    weight = 100/max(1, len(ref))
    for (action, _), full, sparse in zip(candidates, raw, limited, strict=True):
        for key in (action, "all"):
            total = stats[key]
            total["count"] += 1
            total["error"] += weight
            if full is None or sparse is None:
                total["unscored"] += weight
                continue
            if not math.isfinite(full):
                total["impossible"] += weight
            elif not math.isfinite(sparse):
                total["pruned"] += weight
            else:
                total["kept"] += weight
            for gap in (2, 5, 10):
                if full <= gap:
                    total["near"+str(gap)] += weight
                if sparse <= gap:
                    total["left"+str(gap)] += weight


@torch.no_grad()
def run(args):
    draft, trunk = load_evaluation_trunk(args)
    router, experts = restore(args, draft)
    detector = load_detector(args.pool/"voice.pt")
    surface = SurfaceCTC(draft.speech.pieces)
    samples = [ex for ex, _ in conversation(args.data, args.golden)]
    if args.books:
        samples.extend(x for x, _ in readings(args.data, 80))
    if args.long:
        samples.extend(x for x in heldout(args.speech, 2000, join_limit=32*16000)
                       if x[-1] in ("en_long", "cmn_long", "csw_long"))
    samples.sort(key=lambda ex:len(ex[0]))
    results = defaultdict(lambda: defaultdict(Counter))
    begin = monotonic()
    with trunk.attach(draft.speech.encoder) as routes, route_at_trunk(draft, router, experts, "normal"):
        for i in range(0, len(samples), args.batch):
            batch = samples[i:i+args.batch]
            routes.clear()
            z, sizes, h, q = acoustic_forward(draft, [ex[0] for ex in batch])
            accepted = detect(detector, h, q, sizes) >= math.log(.0001/.9999)
            predictions = draft.speech.decode(z, sizes)
            for (_, text, lang, group), raw, enabled, y, t in zip(
                    batch, predictions, accepted.tolist(), z, sizes, strict=True):
                ref = tokenize_for_mer(text, lang=lang)
                hyp = tokenize_for_mer(raw if enabled else "", lang=lang)
                examine(surface, y[:t], ref, hyp, results[group])
            if not i or not i%(args.batch*15):
                print("Audited", i+len(batch), "of", len(samples), round(monotonic()-begin, 2), flush=True)
    draft.close()
    columns = "error near2 near5 near10 left2 left5 left10 pruned impossible unscored".split()
    print("Group, edit, count", columns, flush=True)
    for group, counts in sorted(results.items()):
        for key, vals in sorted(counts.items(), key=lambda pair:-pair[1]["error"]):
            print(group, key, vals["count"], *(round(vals[x]/counts["all"]["n"], 3) for x in columns), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("pool", "acoustic", "base", "data", "golden", "router", "speech", "shared", "mixed", "english"):
        parser.add_argument("--"+name, type=Path, required=name not in ("shared", "mixed", "english"))
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--books", action="store_true")
    run(parser.parse_args())
