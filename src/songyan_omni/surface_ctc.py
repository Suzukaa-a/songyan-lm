"""Sum CTC alignments over wordpiece paths preserving the transcript's word boundaries."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from .ctc_equivalence import spelling, transcript
from .data_utils import _PUNCT_RE, tokenize_for_mer


@dataclass
class Lattice:
    labels: list[int]
    predecessors: list[list[int]]
    end: int

    def successors(self):
        out = [[] for _ in self.labels]
        for dst, arcs in enumerate(self.predecessors):
            for src in arcs:
                out[src].append(dst)
        return out


def ctc_graph(blank, arcs):
    # One nonblank state per arc preserves the actual row for CTC repeat suppression.
    # Case variants may follow each other even when normalized spellings match.
    incoming = [[] for _ in blank]
    labels = list(blank)
    for _, end, label in arcs:
        incoming[end].append(len(labels))
        labels.append(label)
    back = [[i, *group] for i, group in enumerate(incoming)]
    for start, _, label in arcs:
        back.append([len(back), start, *(j for j in incoming[start] if labels[j] != label)])
    return Lattice(labels, back, len(blank)-1)


class SurfaceCTC:
    """Speech text graph. Word-initial spaces cannot join two distinct English words."""

    def __init__(self, pieces, *, partial_han=False):
        rows = defaultdict(list)
        self.partial_han = partial_han
        self.unknown_han = len(pieces)+2
        self.boundary = len(pieces)
        self.separator = self.boundary+1
        self.space_ids = []
        for label, piece in enumerate(pieces[1:], 1):
            key = spelling(piece)
            if not key.strip() or _PUNCT_RE.fullmatch(key):
                self.space_ids.append(label)
            else:
                rows[key].append(label)
        self.rows = dict(rows)
        self.script = np.zeros(self.boundary+3, dtype=np.uint8)
        for key, ids in rows.items():
            if len(key) == 1 and "\u3400" <= key <= "\u9fff":
                self.script[ids] = 1
            elif key.isascii() and any("a" <= c <= "z" for c in key):
                self.script[ids] = 2
        if self.partial_han:
            self.han_rows = frozenset(index for key, values in rows.items()
                                      if len(key) == 1 and "\u3400" <= key <= "\u9fff"
                                      for index in values)
        self.longest = max(map(len, self.rows))

    @lru_cache(maxsize=32768)
    def _word(self, word, require_separator):
        # The standalone delimiter consumes one frame. Leading-space pieces
        # consume the delimiter and part of the next word in a single frame.
        arcs = []
        shift = int(require_separator)
        if shift:
            arcs.append((0, 1, self.separator))
        for i in range(len(word)):
            for j in range(i+1, min(i+self.longest, len(word))+1):
                key = word[i:j]
                for k in self.rows.get(key, ()):
                    arcs.append((i+shift, j+shift, k))
                if i == 0 and word.isascii():
                    for k in self.rows.get(" "+key, ()):
                        arcs.append((0, j+shift, k))
        if self.partial_han and not arcs and len(word) == 1 and "\u3400" <= word <= "\u9fff":
            arcs.append((0, 1, self.unknown_han))
        return arcs

    def graph(self, text):
        blank, arcs = [self.boundary], []
        prev = False
        for word in tokenize_for_mer(transcript(text)):
            latin = word.isascii()
            delimiter = latin and prev
            if delimiter:
                blank[-1] = 0
            offset = len(blank)-1
            blank.extend([0]*(len(word)+int(delimiter)))
            blank[-1] = self.boundary
            arcs.extend((offset+i, offset+j, k) for i, j, k in self._word(word, delimiter))
            prev = latin
        return ctc_graph(blank, arcs)

    def _scores(self, logp, graphs):
        width = max(len(g.labels) for g in graphs)
        rows = np.zeros((len(graphs), width), dtype=np.int64)
        for i, g in enumerate(graphs):
            rows[i, :len(g.labels)] = g.labels
        index = torch.as_tensor(rows, device=logp.device)
        # Only word boundaries permit optional marks. A required delimiter excludes blank.
        marks = logp.index_select(-1, torch.as_tensor(self.space_ids, device=logp.device, dtype=torch.long))
        delim = marks.logsumexp(-1)
        neutral = torch.logaddexp(logp[..., 0], delim)
        picked = logp.gather(2, index.clamp_max(self.boundary-1)[:, None].expand(-1, logp.size(1), -1))
        picked = torch.where(index[:, None] == self.boundary, neutral[..., None], picked)
        picked = torch.where(index[:, None] == self.separator, delim[..., None], picked)
        if self.partial_han:
            # Collapse unused Han rows into a single CTC class for this transcript.
            # Excluding every compatible known label keeps these events disjoint,
            # including when identical labels touch without an intervening blank.
            unknown = {}
            for i, g in enumerate(graphs):
                if self.unknown_han not in g.labels:
                    continue
                allowed = sorted(self.han_rows.difference(g.labels))
                labels = torch.as_tensor(allowed, device=logp.device, dtype=torch.long)
                unknown[i] = logp[i].index_select(-1, labels).logsumexp(-1)
            if unknown:
                absent = logp.new_full((logp.size(1),), -1.e30)
                mass = torch.stack([unknown.get(i, absent) for i in range(len(graphs))])
                picked = torch.where(index[:, None] == self.unknown_han, mass[..., None], picked)
        return picked

    def switch_loss(self, logits, positions):
        """Give each script half the conditional token loss in a mixed recording."""
        graphs, posterior = positions
        # Condition on an emission, leaving the CTC blank rate to the ordinary
        # sequence loss. The reference graph can have several spellings of a word.
        rows = np.zeros((len(graphs), posterior.shape[-1]), dtype=np.int64)
        for i, graph in enumerate(graphs):
            rows[i, :len(graph.labels)] = graph.labels
        script = torch.as_tensor(self.script[rows], device=logits.device)
        rows[rows >= self.boundary] = 0
        labels = torch.as_tensor(rows, device=logits.device)
        scores = logits.gather(2, labels[:, None].expand_as(posterior)).float()
        normalizer = logits[..., 1:].float().logsumexp(-1, keepdim=True)
        cost = (posterior * (normalizer - scores)).sum(1)
        mass = posterior.sum(1)
        active = []
        terms = []
        for language in (1, 2):
            select = script == language
            count = (mass * select).sum(1)
            active.append(count > 0)
            terms.append((cost * select).sum(1) / count.clamp_min(1.e-6))
        mixed = active[0] & active[1]
        loss = .5 * (terms[0].log1p() + terms[1].log1p())
        return (loss * mixed).sum() / mixed.sum().clamp_min(1)

    def losses(self, logits, sizes, texts):
        return self.from_log_probs(logits.log_softmax(-1, dtype=torch.float32), sizes, texts)

    def from_log_probs(self, logp, sizes, texts, *, align=False):
        # Different transcripts of the same utterance share the full readout distribution.
        graphs = [self.graph(t) for t in texts]
        scores = self._scores(logp, graphs)
        if scores.is_cuda:
            from .surface_cuda import marginal
            nll = marginal(scores, sizes, graphs)
        else:
            nll = torch.stack([sum_paths(s[:n], graph) for s, n, graph in zip(scores, sizes, graphs, strict=True)])
        if not align:
            return nll
        # The derivative of -log P(reference) w.r.t. a state log score is
        # minus its posterior occupancy. Distinct occurrences of a repeated
        # character retain distinct states, even when the CTC rows coincide.
        valid = torch.isfinite(nll)
        grad, = torch.autograd.grad(nll, scores, grad_outputs=valid.to(nll.dtype), retain_graph=True)
        posterior = (-grad).masked_fill(~valid[:, None, None], 0.)
        return nll, (graphs, posterior)


def sum_paths(scores, graph):
    """Reference recursion. Unreachable prefixes use a finite sentinel for autograd."""
    alpha = scores.new_full((len(graph.labels),), -1.e30)
    alpha[0] = 0.
    for row in scores:
        alpha = torch.stack([alpha[p].logsumexp(0) for p in graph.predecessors])+row[:len(graph.labels)]
    total = alpha[graph.predecessors[graph.end]].logsumexp(0)
    return torch.where(total < -1.e25, total.new_tensor(float("inf")), -total)

