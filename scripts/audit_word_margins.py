#!/usr/bin/env python3
"""Measure lost and repeated word evidence in full speech without cutting any waveform.

Usage: python scripts/audit_word_margins.py --speech readSpeech --data sourceDev --golden public_eval \
    --pool pool --acoustic sense_small --base turnRouted/step_001400.pt --shared sharedDepth/step_002500.pt
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch

from analyze_unified_csw import align, errors, profile, summarize
from audit_ctc_omissions import PARTICLES
from eval_upper_expert import load_evaluation_trunk
from mine_spoken_switches import records, render
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.unified_batches import read_record
from validate_source_speech import conversation


def events(text):
    words = tokenize_for_mer(text)
    kinds, switches, _ = profile(words)
    boundaries = {i for j in switches for i in (j-1, j)}
    for i, word in enumerate(words):
        if word in PARTICLES:
            group = "filler"
        elif i in boundaries:
            group = kinds[i]
        elif i in (0, len(words)-1):
            group = "edge"
        else:
            continue
        yield group, i, render(words[:i]+words[i+1:]), render(words[:i]+[word]+words[i:])


def log_prior(logp, sizes):
    # A padded minibatch must give each recording exactly its own prior.
    t = torch.arange(logp.size(1), device=logp.device)
    n = torch.as_tensor(sizes, device=logp.device)
    valid = t[None, :] < n[:, None]
    mass = torch.bmm(valid[:, None].to(logp.dtype), logp.exp())
    return (mass/n[:, None, None]).clamp_min(1.e-8).log()


def corrected_margins(graph, logp, lengths, texts, pairs, stats, batch):
    truth = graph.from_log_probs(logp, lengths, texts)
    for start in range(0, len(pairs), batch):
        group = pairs[start:start+batch]
        ids, _, _, removed, added = zip(*group)
        rows = logp[list(ids)]
        lens = [lengths[i] for i in ids]
        original = truth[list(ids)]
        drop = graph.from_log_probs(rows, lens, removed) - original
        repeat = graph.from_log_probs(rows, lens, added) - original
        margins = torch.stack([drop, repeat], -1).tolist()
        for (_, name, miss, _, _), delta in zip(group, margins):
            if np.isfinite(delta).all():
                stats[name].append([miss, *delta])


def evaluate(draft, trunk, graph, dataset, batch, powers):
    results = {a:(defaultdict(list), []) for a in powers}
    with trunk.attach(draft.speech.encoder) as routes:
        for j in range(0, len(dataset), batch):
            waves, texts = zip(*dataset[j:j+batch])
            routes.clear()
            z, lengths, _, _ = acoustic_forward(draft, waves)
            raw = z.log_softmax(-1, dtype=torch.float32)
            prior = log_prior(raw, lengths)
            del z
            original = draft.speech.decode(raw, lengths)
            pairs = []
            for i, (ref, hyp) in enumerate(zip(texts, original, strict=True)):
                tokens = tokenize_for_mer(ref)
                pos, _, _ = align(tokens, tokenize_for_mer(hyp))
                for group, index, lost, repeated in events(ref):
                    pairs.append((i, group, pos[index] is None, lost, repeated))
            for power, (stats, paths) in results.items():
                logp = raw-power*prior if power else raw
                corrected_margins(graph, logp, lengths, texts, pairs, stats, batch)
                guesses = draft.speech.decode(logp, lengths) if power else original
                paths.extend(errors(tokenize_for_mer(ref), tokenize_for_mer(hyp))
                             for ref, hyp in zip(texts, guesses, strict=True))
                del logp
            del raw
    return results


def report(tag, results):
    for power, (stats, paths) in results.items():
        m = summarize(paths)
        c = m["counts"]
        print("Prior", tag, power, "greedy", m["mer"], "switch", m.get("switch_exact"),
              "deleted", c.get("en_deleted", 0)+c.get("zh_deleted", 0), "inserted", c["insertions"], flush=True)
        report_markers(f"{tag} {power}", stats)


def report_markers(tag, stats):
    for group, values in stats.items():
        lost, drop, repeat = np.asarray(values).T
        errors = drop[lost > 0]
        print("Markers", tag, group, len(drop), "omitted", int(lost.sum()),
              "P(drop/dup better), pct", np.round([(drop < 0).mean()*100, (repeat < 0).mean()*100], 2).tolist(),
              "drop q10,med", np.quantile(drop, [.1, .5]).round(2).tolist(),
              "miss q25,med,q75", np.quantile(errors, [.25, .5, .75]).round(2).tolist() if len(errors) else [],
              flush=True)


@torch.inference_mode()
def run(args):
    draft, trunk = load_evaluation_trunk(args)
    try:
        graph = SurfaceCTC(draft.speech.pieces)
        validation = [(w, t) for (w, t, _, group), _ in conversation(args.data, args.golden) if group == "asc_mixed"]
        validation.sort(key=lambda row: len(row[0]))
        report("unseen", evaluate(draft, trunk, graph, validation, args.batch, args.powers))
        if not args.count:
            return
        items = list(records(args.speech))
        selected = random.Random(695).sample(items, min(args.count, len(items)))
        training = [(read_record(args.speech, r), r["text"]) for _, r in selected]
        training.sort(key=lambda row: len(row[0]))
        report("training", evaluate(draft, trunk, graph, training, args.batch, args.powers))
    finally:
        draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("speech", "data", "golden", "pool", "acoustic", "base", "shared"):
        p.add_argument("--"+name, type=Path, required=name!="shared")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--count", type=int, default=640)
    p.add_argument("--powers", type=float, nargs="+", default=[0.],
                   help="Compare sequence-prior corrections with the same frozen acoustic scores")
    run(p.parse_args())
