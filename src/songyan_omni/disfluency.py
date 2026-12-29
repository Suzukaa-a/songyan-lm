"""Redistribute CTC blank probability where discourse markers are audible."""

import torch
from torch import nn
from torch.nn import functional as F

from .frame_route import FrameRoute


class MarkerHead(FrameRoute):
    def __init__(self, depths=(16, 32, 50), width=128, markers="啊嗯呃哦噢欸诶"):
        super().__init__(depths, width)
        self.spec["markers"] = markers
        self.output[-1] = nn.Linear(width, len(markers)+1)
        with torch.no_grad():
            self.output[-1].bias.zero_()
            self.output[-1].bias[0] = 6.

    def indices(self, pieces):
        ids = [0] + [pieces.index(c) for c in self.spec["markers"]]
        return torch.tensor(ids, device=self.output[-1].weight.device)


def redistribute(scores, categories, enabled, blank_bias=0.):
    """Preserve every recognized non-blank peak, including repeated words."""
    odds = torch.cat([categories[..., :1]+blank_bias, categories[..., 1:]], -1)
    shares = scores[..., :1] + F.log_softmax(odds, dim=-1)
    spoken = torch.logaddexp(scores[..., 1:], shares[..., 1:])
    return torch.where(enabled[..., None], torch.cat([shares[..., :1], spoken], -1), scores)


def restore_markers(logits, categories, ids, blank_bias=0.):
    subset = logits.index_select(-1, ids)
    replace = redistribute(subset, categories, logits.argmax(-1) == 0, blank_bias)
    return logits.index_copy(-1, ids, replace)


def candidates(logits, ids):
    # Keep one rival outside the altered columns for exact, small validation caches.
    selected = logits.index_select(-1, ids)
    blank = logits.argmax(-1) == 0
    other, token = logits.index_fill(-1, ids, -torch.inf).max(-1)
    return selected, blank, other, token


def choose(cache, categories, ids, blank_bias=0.):
    selected, blank, other, token = cache
    value, local = redistribute(selected, categories, blank, blank_bias).max(-1)
    index = ids[local]
    keep = (other > value) | ((other == value) & (token < index))
    return torch.where(keep, token, index)



def aligned_targets(graph, logits, sizes, texts, ids):
    """Place one supervised peak for each transcript marker using CTC state occupancy."""
    from .surface_ctc import sum_paths

    # The same character at two distinct positions must retain its two separate peaks.
    graphs = [graph.graph(t) for t in texts]
    frames = graph._scores(logits.detach().float().log_softmax(-1), graphs).requires_grad_()
    if frames.is_cuda:
        from .surface_cuda import marginal
        cost = marginal(frames, sizes, graphs)
    else:
        cost = torch.stack([sum_paths(z[:n], g) for z, n, g in zip(frames, sizes, graphs, strict=True)])
    valid = torch.isfinite(cost)
    gradient, = torch.autograd.grad(torch.where(valid, cost, 0.).sum(), frames)
    peak, time = (-gradient).max(1)
    labels = torch.zeros_like(time)
    slots = torch.tensor([g.labels + [0]*(time.size(1)-len(g.labels)) for g in graphs], device=time.device)
    for i, source_id in enumerate(ids[1:], 1):
        labels = torch.where(slots == source_id, i, labels)
    labels = torch.where(peak >= .08, labels, 0)
    target = torch.zeros(logits.shape[:2], device=logits.device, dtype=torch.long)
    target.scatter_reduce_(1, time, labels, "amax")
    active = torch.arange(logits.size(1), device=time.device)[None] < torch.as_tensor(sizes, device=time.device)[:, None]
    return target.masked_fill(~active | ~valid[:, None], -100), valid.float().mean()


def marker_loss(raw, labels, blank, weight):
    # Retain examples of already recognized markers to teach the pronunciation,
    # with separate emphasis on those the draft CTC omitted.
    token_loss = F.cross_entropy(raw.transpose(1, 2), labels, reduction="none")
    factor = torch.where(labels > 0, torch.where(blank, weight, .2*weight), 1.)
    factor = factor * (labels >= 0)
    return (token_loss*factor).sum()/factor.sum().clamp_min(1.)



def separated(cache, raw, ids, sizes, radius=4):
    """Do not count adjacent CTC spikes as several syllables."""
    scores, blank, other, tokens = cache
    value, slot = scores.max(-1)
    known = (slot != 0) & ((value > other) | ((value == other) & (ids[slot] < tokens)))
    valid = torch.arange(blank.size(1), device=blank.device)[None] < torch.as_tensor(sizes, device=blank.device)[:, None]
    occupied = F.max_pool1d((known & valid).float(), 2*radius+1, stride=1, padding=radius) > 0
    margin = raw[..., 1:].amax(-1)-raw[..., 0]
    live = blank & valid & ~occupied
    margin = margin.masked_fill(~live, -torch.inf)
    _, at = F.max_pool1d(margin, 5, stride=1, padding=2, return_indices=True)
    live = live & (at == torch.arange(blank.size(1), device=blank.device))
    return scores, live, other, tokens

