"""Whole-candidate scoring for independent keyboard inference."""
from math import log

import torch
from torch import nn
from torch.nn import functional as F


def reverse_prefix(ids, lengths):
    """Reverse real tokens only so padding never becomes left context."""
    t = lengths[:, None] - 1 - torch.arange(ids.size(1), device=ids.device)
    index = t.clamp_min(0)
    if ids.ndim == 3:
        index = index.unsqueeze(-1).expand_as(ids)
    return ids.gather(1, index)


class CharacterContext(nn.Module):
    """Predict each missing character from its two neighbors and their context.

    Forward and backward stacks meet only after the shift. A stacked bidirectional
    RNN would expose the missing character through its second recurrent layer.
    """
    def __init__(self, classes, width=256, depth=2):
        super().__init__()
        self.boundary = classes + 1
        self.embed = nn.Embedding(classes + 2, width, padding_idx=0)
        self.left = nn.LSTM(width, width, depth, batch_first=True)
        self.right = nn.LSTM(width, width, depth, batch_first=True)
        self.merge = nn.Sequential(nn.Linear(2*width, 2*width), nn.SiLU(),
                                   nn.Linear(2*width, width), nn.LayerNorm(width))
        self.readout = nn.Linear(width, classes + 1)
        self.center = log(classes + 1)

    def context(self, words):
        lengths = words.ne(0).sum(1)
        def previous(net, ids):
            shifted = F.pad(ids[:, :-1], (1, 0), value=self.boundary)
            return net(self.embed(shifted))[0]
        left = previous(self.left, words)
        right = previous(self.right, reverse_prefix(words, lengths))
        return self.merge(torch.cat((left, reverse_prefix(right, lengths)), -1))

    def forward(self, words):
        return self.readout(self.context(words))

    def score(self, words, *, normalize=True):
        if normalize:
            logits = self(words)
            value = -F.cross_entropy(logits.flatten(0, 1).float(), words.flatten(),
                                     reduction="none").view_as(words)
        else:
            # Only gather rows for the characters in this candidate.
            hidden = self.context(words)
            weight = F.embedding(words, self.readout.weight)
            value = (hidden * weight).sum(-1) + self.readout.bias[words] - self.center
        return (value * words.ne(0)).sum(-1)


def context_loss(model, words, penalty):
    logits = model(words)
    nll = F.cross_entropy(logits.flatten(0, 1), words.flatten(), ignore_index=0,
                          reduction="none").view_as(words)
    chosen = logits.gather(2, words.unsqueeze(-1)).squeeze(-1)
    # log Z = -log p(target) + logit(target). Encourage a stable normalizer
    # so a keyboard can skip the full vocabulary multiplication during ranking.
    valid = words.ne(0)
    count = valid.sum().clamp_min(1)
    error = (nll + chosen - model.center).square()
    ce = nll.sum() / count
    calibration = (error * valid).sum() / count
    return ce + penalty*calibration, torch.stack([ce.detach(), calibration.detach()])
