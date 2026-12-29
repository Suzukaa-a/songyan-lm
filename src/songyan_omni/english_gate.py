"""A low-tail acoustic gate for English. A short language switch must survive pooling."""

import torch
from torch import nn
from torch.nn import functional as F

from .acoustic_prompt import block


class EnglishGate(nn.Module):
    def __init__(self, depth=10, hidden=128, dim=512):
        super().__init__()
        self.spec = dict(depth=depth, hidden=hidden, dim=dim)
        self.norm = nn.LayerNorm(dim)
        self.frame = nn.Linear(dim, hidden)
        self.context = nn.Conv1d(hidden, hidden, 5, padding=2, groups=hidden)
        self.local = nn.Linear(hidden, 1)
        self.global_score = nn.Sequential(nn.Linear(2*hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, states, mask):
        valid = mask[:, 0, 4:].bool()
        features = F.silu(self.frame(self.norm(states.float())))
        x = features[:, 4:].masked_fill(~valid[..., None], 0.)
        summary = x.sum(1)/valid.sum(1, keepdim=True)
        full = self.global_score(torch.cat((features[:, 0], summary), dim=-1)).squeeze(-1)
        y = x + self.context(x.transpose(1, 2)).transpose(1, 2)
        logits = self.local(y).squeeze(-1)
        # Use a normalized smooth minimum. Averages erase a few foreign
        # syllables in a long English sentence. Padding is never a veto.
        tail = valid.sum(1).float().log() - torch.logsumexp((-logits).masked_fill(~valid, -torch.inf), dim=1)
        return full + tail, logits, valid


class EndOfPrefix(Exception):
    """Avoid running the unused suffix after the shared acoustic layers."""


@torch.no_grad()
def prefix_features(speech, waves, depth):
    def stop(_module, _input, output):
        result.append(output[:2])
        raise EndOfPrefix

    result = []
    h = block(speech.encoder, depth).register_forward_hook(stop)
    try:
        speech.encode(waves)
    except EndOfPrefix:
        pass
    finally:
        h.remove()
    return result[0]


def language_loss(outputs, labels, local):
    scores, frames, valid = outputs
    y = torch.as_tensor(labels, device=scores.device, dtype=torch.float32)
    z = torch.as_tensor(local, device=scores.device, dtype=torch.float32)
    # Mixed speech has an utterance label only. Do not treat every English
    # syllable inside a bilingual sentence as a negative acoustic example.
    active = valid & (z >= 0).unsqueeze(1)
    each = F.binary_cross_entropy_with_logits(frames, z[:, None].clamp_min(0).expand_as(frames), reduction="none")
    dense = (each*active).sum(1)/active.sum(1).clamp_min(1)
    return F.binary_cross_entropy_with_logits(scores, y) + .3*dense.mean()

