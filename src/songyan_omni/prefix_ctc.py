"""Time-synchronous speech recognition conditioned on the emitted keyboard prefix.

Only blank, extension and repetition can lead to the target. Their normalized
probabilities depend on the entire vocabulary and on the *collapsed* prefix.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def edge_scores(audio, history, labels):
    """Compute all normalizers with a batched matrix product, without a B x T x U x V tensor.

    Index zero is blank. History has one extra position for the empty prefix.
    Each prefix supplies log-biases to the acoustic vocabulary. Centering each
    set independently lets the product stay in FP32 even in a mixed-precision model.
    """
    with torch.autocast(device_type=audio.device.type, enabled=False):
        a = audio.float() if audio.dtype != torch.double else audio
        h = history.to(a.dtype)
        a = a - a.amax(-1, keepdim=True).detach()
        h = h - h.amax(-1, keepdim=True).detach()
        norm = torch.bmm(a.exp(), h.exp().transpose(1, 2)).log()
        blank = a[:, :, :1] + h[:, None, :, 0] - norm

        def lexical(ids):
            return a.gather(-1, ids[:, None].expand(-1, a.size(1), -1)) + (
                h.gather(-1, ids[:, :, None]).transpose(1, 2) - norm)

        return torch.stack((blank, lexical(F.pad(labels, (0, 1))), lexical(F.pad(labels, (1, 0)))), -1)


def can_extend(labels):
    """Only a blank separates adjacent occurrences of the same token."""
    return F.pad(labels[:, 1:] != labels[:, :-1], (1, 1), value=True)[:, :labels.size(1) + 1]


def prefix_loss(edges, labels, frames, lengths, *, accelerated=True):
    """Negative log marginal over every alignment, including silent utterances.

    At position u, a repeat scores the previous token with prefix length u.
    A new occurrence uses the history *before* appending the token.
    """
    allow = can_extend(labels)
    device = edges.device
    tmax = torch.as_tensor(frames, device=device)
    umax = torch.as_tensor(lengths, device=device)
    if accelerated and edges.is_cuda:
        from .prefix_ctc_cuda import marginal
        return marginal(edges, allow, tmax, umax)
    sentinel = -1.e30
    b, _, u, _ = edges.shape
    blank = edges.new_full((b, u), sentinel)
    blank[:, 0] = 0
    token = edges.new_full((b, u), sentinel)
    for i, frame in enumerate(edges.unbind(1)):
        skip, extend, repeat = frame.unbind(-1)
        emit = torch.logaddexp(blank, token.masked_fill(~allow, sentinel)) + extend
        advance = F.pad(emit[:, :-1], (1, 0), value=sentinel)
        live = (i < tmax)[:, None]
        new_b = torch.logaddexp(blank, token) + skip
        new_t = torch.logaddexp(token + repeat, advance)
        blank = torch.where(live, new_b, blank)
        token = torch.where(live, new_t, token)
    return -torch.logaddexp(blank, token).gather(1, umax[:, None]).squeeze(1)


def collapse_conditioned(audio, prefix):
    """Greedy reference decoder. Prefix returns a bias vector for the emitted tokens."""
    ids = []
    previous = 0
    state = prefix(ids)
    for frame in audio:
        current = int((frame + state).argmax())
        if current and current != previous:
            ids.append(current)
            state = prefix(ids)
        previous = current
    return ids
