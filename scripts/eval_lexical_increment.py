#!/usr/bin/env python3
"""Cross keyboard word retrieval and MoE scoring at a fixed speech beam size.

Usage: python scripts/eval_lexical_increment.py --recordings speech.json.gz --index spelling.sykl \
    --native build --keyboard keyboard.sym --out ablation.npz
For pipeline traces, add --labels labels.json.gz, in the order of the original panel.
This measures re-selection within fixed-length CTC character spans, separately
from insertions/deletions and the independent bilingual review pass.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from threading import local
from time import perf_counter

import numpy as np

from eval_mobile_runtime import Session
from eval_phonetic_decode import HAN, WordIndex, read_rows, word_paths
from songyan_omni.data_utils import _levenshtein, tokenize_for_mer
from songyan_omni.tokenizer import BOS_ID


class OnlyPeaks:
    """Keep all the same acoustic arcs, without adding dictionary word arcs."""
    def lookup(self, key):
        return ()


def from_trace(path, labels):
    with gzip.open(labels, "rt") as f:
        refs = json.load(f)
    with gzip.open(path, "rt") as f:
        rows = json.load(f)
    for row in rows:
        if not row["beam"]:
            continue
        n, target, lang = refs[row["index"]][:3]
        if n != row["samples"] or row["stop"]:
            raise ValueError("Inconsistent trace")
        parts, peaks = [], []
        for block in row["beam"]:
            raw = block[0][0]
            parts.append(raw)
            for i, c in enumerate(raw):
                # These are block log-score differences. Only project a
                # one-character substitution back onto a single position.
                options = {c: 0.}
                for alt, _, delta in block:
                    if len(alt) == len(raw) and alt[:i] == raw[:i] and alt[i+1:] == raw[i+1:]:
                        options[alt[i]] = min(-delta, options.get(alt[i], np.inf))
                peaks.append(options)
        draft = "".join(parts)
        if HAN.fullmatch(draft) and 3 <= len(draft) <= 64:
            yield row["index"], n, target, draft, peaks


def run(args):
    data = list(from_trace(args.recordings, args.labels) if args.labels else read_rows(args.recordings))
    index = WordIndex(args.index)
    peak = OnlyPeaks()
    library = args.native / ("libsongyan_mobile.dylib" if sys.platform == "darwin" else "libsongyan_mobile.so")
    session = Session(library, args.keyboard, 512)
    workers = []
    thread = local()

    def evaluate(item):
        i, (_, n, target, draft, peaks) = item
        if not hasattr(thread, "net"):
            thread.net = session.new_context(512)
            workers.append(thread.net)
        net = thread.net
        started = perf_counter()
        arms = [word_paths(lex, draft, peaks, 6, 3, args.width)[2] for lex in (peak, index)]
        words = list(dict.fromkeys(t for arm in arms for t, _, _ in arm if t))
        ranked = perf_counter()
        if not words or len(words) == 1:
            lm = {draft: 0.}
        else:
            start = net.forward([BOS_ID])
            lm = dict(zip(words, net.rank(start, words, normalize=True), strict=True))
        lm[""] = -np.inf
        timing = (ranked-started, perf_counter()-ranked, len(words))
        ref = tokenize_for_mer(target)
        @lru_cache(maxsize=32)
        def errors(text):
            return _levenshtein(ref, tokenize_for_mer(text))
        out = [data[i][0] if args.labels else i, len(ref), errors(draft)]
        scores = np.full((2, args.width, 4), np.nan, dtype=np.float32)
        for j, arm in enumerate(arms):
            # Keep the complete frozen pool for new scoring rules. Reference
            # costs are only added after all candidate scores are final.
            for k, (text, prior, gap) in enumerate(arm):
                scores[j,k] = prior, gap, lm[text], errors(text)
            for gain in (0., .5):
                # Preserve the weighting of the earlier 707-utterance probe.
                best = max(arm, key=lambda r: (gain*lm[r[0]] if gain else 0.)-.25*r[1]-r[2])
                out.append(errors(best[0]))
            out.append(int(scores[j, :len(arm), 3].min()))
        return out, timing, scores

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            results = []
            for row in pool.map(evaluate, enumerate(data)):
                results.append(row)
                if len(results)%100 == 0:
                    print("Evaluated", len(results), "of", len(data), flush=True)
    finally:
        for s in workers:
            s.close()
        session.close()
        index.close()
    if not results:
        raise ValueError("No scoreable reference")
    rows, timing, scores = zip(*results)
    y = np.asarray(rows, dtype=np.int32)
    if (y[:, 1] == 0).any():
        raise ValueError("No scoreable reference")
    labels = ["initial", "peaks", "peaks_lm", "peaks_oracle", "lexical", "lexical_lm", "lexical_oracle"]
    np.savez_compressed(args.out, indices=y[:, 0], units=y[:, 1], errors=y[:, 2:], names=labels,
                        timing=timing, scores=scores)
    seconds = np.array(timing)
    print("Width", args.width, "unique hypotheses", round(seconds[:,2].mean(),1),
          "search and rank ms", (seconds[:,:2].mean(0)*1000).round(2))
    for name, column in zip(labels, y[:, 2:].T, strict=True):
        print(name, len(y), "MER", round(100*np.mean(column/y[:, 1]), 4), "edits", int(column.sum()),
              "exact", int(np.sum(column==0)), "improved", int(np.sum(column<y[:, 2])),
              "worsened", int(np.sum(column>y[:, 2])), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("recordings", "index", "native", "keyboard", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--width", type=int, default=12)
    run(parser.parse_args())
