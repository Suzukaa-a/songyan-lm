"""Predict changes to the local bilingual posterior and the duration expert from speech."""

import torch
from torch import nn


def speech_summary(gate, states, mask, mixed, duration):
    # The existing language router computes these features before smoothing.
    query, x, valid = gate.contextual_features(states, mask)
    count = valid.sum(1).clamp_min(1)
    mean = x.sum(1)/count
    std = ((x.square().sum(1)/count - mean.square()).clamp_min(0.) + 1.e-5).sqrt()
    p = mixed[:, 4:]
    time = count.float()*.003
    return torch.cat((query, mean, std, time, mixed[:, :1], p.square().sum(1, keepdim=True)/count,
                      duration[:, None]), dim=1)


def change_weights(mixed, duration, delta):
    # A positive preference can raise a low local gate. A negative one can
    # suppress a high gate. The duration expert stays off for short speech.
    shift = delta[:, :1].clamp(-1, 1)
    result = mixed*(1.-shift.abs()) + shift.clamp_min(0.)
    return result, duration*(1.-delta[:, 1].clamp(0., 1.))


class ExpertUtility(nn.Module):
    def __init__(self, width=128, hidden=32):
        super().__init__()
        self.spec = dict(width=width, hidden=hidden)
        dim = 3*width+4
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.scorer = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, 3))

    def forward(self, x):
        return self.scorer(((x-self.center)*self.scale).clamp(-5, 5))

    def gains(self, x, margin=.1):
        # Each score compares one changed path with the original local gate.
        disable, enable, no_long = self(x).tanh().unbind(1)
        a = (enable-margin).relu()
        b = (disable-margin).relu()
        return torch.stack((a-b, (no_long-margin).relu()), dim=1)/(1.-margin)


def paired_objective(scores, errors, units):
    # Give a preference only to paths that actually change the edit count.
    improved = (errors[:, :1]-errors[:, 1:]).float()
    strength = improved.abs().clamp(max=4.) * (16./units.float().clamp_min(6.)).sqrt()[:, None]
    loss = torch.nn.functional.softplus(-improved.sign()*scores)
    means = (strength*loss).sum(0)/strength.sum(0).clamp_min(1.)
    # Equal hypotheses provide no evidence for abandoning a trusted path.
    return means.mean() + .012*scores.square().mean()


def learned_policy(net, gate, margin):
    def predict(x, mask, mixed, duration):
        summary = speech_summary(gate, x, mask, mixed, duration)
        gain, adjusted = change_weights(mixed, duration, net.gains(summary, margin))
        return gain*mask[:, 0], adjusted
    return predict
