"""Supervise uncertain CTC frame choices by their effect on the transcript's edit distance."""

from itertools import groupby

import torch

from .data_utils import tokenize_for_mer

try:
    from editdistance import eval as distance
except ImportError:
    from .data_utils import _levenshtein as distance


MARGIN = 4.


def options(raw):
    top = raw[..., 1:].topk(4).indices + 1
    ids = torch.cat([torch.zeros_like(top[..., :1]), top], -1)
    return ids, raw.gather(-1, ids)


def bounded_scores(raw, adjusted, scale=MARGIN):
    # The acoustic winner keeps its score. A large gap remains decisive regardless of the correction.
    delta = adjusted-raw
    delta = delta-delta.gather(-1, raw.argmax(-1, keepdim=True))
    return raw + scale * torch.tanh(delta / scale)


def constrain(raw, adjusted):
    ids, before = options(raw)
    scores = bounded_scores(before, adjusted.gather(-1, ids))
    return torch.full_like(raw, -torch.inf).scatter_(-1, ids, scores)


def edit_choices(text, pieces, candidates, scores):
    truth = tokenize_for_mer(text)
    best = [max(range(len(row)), key=row.__getitem__) for row in scores]
    path = [options[i] for options, i in zip(candidates, best, strict=True)]
    cache = {}

    def edits():
        sequence = tuple(k for k, _ in groupby(path) if k)
        if sequence not in cache:
            hyp = "".join(pieces[k] for k in sequence)
            cache[sequence] = distance(truth, tokenize_for_mer(hyp))
        return cache[sequence]

    for frame, (row, ids) in enumerate(zip(scores, candidates, strict=True)):
        cutoff = max(row) - MARGIN
        if sum(x > cutoff for x in row) < 2:
            continue
        original = path[frame]
        costs = []
        for x, token in zip(row, ids, strict=True):
            path[frame] = token
            costs.append(edits() if x > cutoff else None)
        path[frame] = original
        valid = [c for c in costs if c is not None]
        if min(valid) < max(valid):
            yield frame, [c is not None for c in costs], [c == min(valid) for c in costs]


def minimum_edit_loss(raw, adjusted, pieces, texts, lengths):
    ids, before = options(raw)
    rows, valid, positive = [], [], []
    for i, (text, n, paths, scores) in enumerate(zip(texts, lengths, ids.tolist(), before.tolist(), strict=True)):
        for frame, mask, accepted in edit_choices(text, pieces, paths[:n], scores[:n]):
            rows.append((i, frame))
            valid.append(mask)
            positive.append(accepted)
    if not rows:
        return adjusted.sum() * 0.
    ix = torch.tensor(rows, device=raw.device).T
    scores = bounded_scores(before[ix[0], ix[1]], adjusted[ix[0], ix[1]].gather(1, ids[ix[0], ix[1]]))
    all_mass = scores.masked_fill(~torch.tensor(valid, device=raw.device), -torch.inf).logsumexp(-1)
    good_mass = scores.masked_fill(~torch.tensor(positive, device=raw.device), -torch.inf).logsumexp(-1)
    return (all_mass-good_mass).mean()
