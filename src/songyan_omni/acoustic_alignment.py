"""Training-only alignment of output tokens to reference-constrained pronunciation frames."""

from __future__ import annotations

import codecs
import math
import re
import unicodedata

import torch
from torch.nn import functional as F

from .mobile import speech_prompt

SYMBOL = re.compile(r"[\u3400-\u9fffa-z0-9]")


def position_targets(labels):
    """Only adjacent equal symbols must share an ID to preserve the CTC blank rule."""
    result = []
    for i, label in enumerate(labels):
        result.append(result[-1] if i and label == labels[i-1] else i+1)
    return result


def pronunciation_posterior(logits, frames, labels):
    """CTC occupancy of each transcript position, including a separate blank column.

    Each run has its own class with the original symbol's emission score. Frame-wise
    normalization then changes all valid paths by the same factor. Subtracting the
    CTC log-probability gradient from p recovers the posterior over occupied states.
    Adjacent repeats share a midpoint, separate occurrences elsewhere do not.
    """
    device = logits.device
    width = max(map(len, labels))
    gather = torch.tensor([[0, *seq, *([0]*(width-len(seq)))] for seq in labels], device=device)
    indices = [position_targets(seq) for seq in labels]
    y = torch.tensor([i for seq in indices for i in seq], device=device, dtype=torch.long)
    with torch.enable_grad():
        selected = logits.detach().gather(2, gather[:, None].expand(-1, logits.size(1), -1))
        lp = selected.float().log_softmax(-1).transpose(0, 1).contiguous().requires_grad_()
        loss = F.ctc_loss(lp, y, frames, list(map(len, labels)), blank=0, reduction="sum")
        gradient, = torch.autograd.grad(loss, lp)
    post = (lp.detach().exp() - gradient).transpose(0, 1).clamp_min_(0.)
    t = torch.arange(logits.size(1), device=device)
    keep = t[None] < torch.tensor(frames, device=device)[:, None]
    post.mul_(keep[:, :, None])
    return post, gather, indices


def align_frames(logits, frames, labels):
    post, _, indices = pronunciation_posterior(logits, frames, labels)
    device = logits.device
    width = post.size(-1) - 1
    t = torch.arange(logits.size(1), device=device)
    centers = (post*t[None, :, None]).sum(1) / post.sum(1).clamp_min(1.e-6)
    slots = torch.tensor([seq + [0]*(width-len(seq)) for seq in indices], device=device)
    return centers.gather(1, slots)


def frame_languages(logits, lengths, labels, lookup):
    """Pool the nonblank CTC mass of two phone frames per 80 ms acoustic state.

    The reference determines only the training targets. The router itself never
    sees a transcript or the phone scores. Digits and undecodable phones carry no vote.
    """
    keep = [i for i, seq in enumerate(labels) if seq and
            len(seq) + sum(a == b for a, b in zip(seq, seq[1:])) <= 2*lengths[i]]
    weights = logits.new_zeros((len(labels), logits.size(1)//2, 3), dtype=torch.float32)
    if not keep:
        return weights
    post, gather, _ = pronunciation_posterior(logits[keep], [2*lengths[i] for i in keep], [labels[i] for i in keep])
    groups = torch.as_tensor(lookup, device=logits.device)[gather]
    votes = F.one_hot(groups.clamp_min(0), 3).float() * (groups >= 0).unsqueeze(-1)
    weights[keep] = post.unflatten(1, (-1, 2)).sum(2) @ votes
    return weights


def frame_language_loss(logits, weights):
    # Normalize only by frames with evidence. Silence carries no language preference.
    return -(logits.float().log_softmax(-1)*weights).sum() / weights.sum().clamp_min(1.)


def symbol_ranges(tok, text):
    """Locate the pronunciation span of an ASCII piece or a complete Unicode character."""
    decode = codecs.getincrementaldecoder("utf8")()
    at = 0
    for j, token in enumerate(tok.encode(text)):
        chunk = decode.decode(tok.id_to_bytes[token])
        symbols = SYMBOL.findall(unicodedata.normalize("NFKC", chunk).lower())
        if symbols:
            yield j, at, at+len(symbols)-1
            at += len(symbols)


class AlignmentGuide:
    def __init__(self, radius=4):
        self.radius = radius
        self.losses = []

    @classmethod
    def prepare(cls, phones, logits, lengths, texts, languages, contexts, radius=4):
        labels, positions, eligible = [], [], []
        for i, (text, lang, size, context) in enumerate(zip(texts, languages, lengths, contexts, strict=True)):
            if not text:
                continue
            target = phones.encode(text, lang)
            if not target or len(target) + sum(a == b for a, b in zip(target, target[1:])) > 2*size:
                continue
            spans = list(symbol_ranges(phones.tok, text))
            if not spans or spans[-1][2]+1 != len(target):
                continue
            first = len(speech_prompt(phones.tok, context))-1
            positions.extend((len(labels), i, first+j, start, end) for j, start, end in spans)
            labels.append(target)
            eligible.append(i)
        if not labels:
            return None
        guide = cls(radius)
        centers = align_frames(logits[eligible], [2*lengths[i] for i in eligible], labels)
        b, row, col, start, end = torch.tensor(positions, device=logits.device).T
        # Two phone frames are emitted by each acoustic state.
        guide.left = centers[b, start] * .5
        guide.right = centers[b, end] * .5
        guide.row, guide.col = row, col
        return guide

    def attach(self, memory):
        return {layer: (*state, self) for layer, state in memory.items()}

    def observe(self, query, key, mask):
        # Leave the other heads free to attend to distant context or language cues.
        scores = (query @ key.transpose(-1, -2)).float() / math.sqrt(query.size(-1))
        weights = scores.masked_fill_(~mask, -torch.inf).softmax(-1)
        selected = weights.transpose(1, 2)[self.row, self.col]
        t = torch.arange(key.size(2), device=key.device)
        band = (t >= self.left[:, None]-self.radius) & (t <= self.right[:, None]+self.radius)
        mass = (selected * band[:, None]).sum(-1)
        best = mass.topk(min(2, query.size(1)), dim=-1).values
        self.losses.append(-best.clamp_min(1.e-6).log().mean())

    def loss(self):
        return torch.stack(self.losses).mean()
