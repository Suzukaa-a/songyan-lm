"""Frame language estimates from intermediate layers of the fixed speech encoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .acoustic_alignment import pronunciation_posterior

from .acoustic_prompt import block
from .ctc_refinement import frame_targets


class AcousticTaps:
    def __init__(self, encoder, depths):
        self.states = {}
        self.hooks = []
        for depth in depths:
            def capture(_, inputs, output, key=depth):
                self.states[key] = output[0][:, 4:].detach()
            self.hooks.append(block(encoder, depth).register_forward_hook(capture))

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.states.clear()


class FrameRoute(nn.Module):
    """Keep timing and spellings separate from script choice."""

    def __init__(self, depths=(16, 32, 50), width=128):
        super().__init__()
        self.spec = dict(depths=depths, width=width)
        self.inputs = nn.ModuleList([nn.Sequential(nn.LayerNorm(512), nn.Linear(512, width))
                                     for _ in depths])
        self.mix = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.SiLU(),
                                 nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.SiLU())
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, taps, sizes):
        x = sum(f(taps[d]) for d, f in zip(self.spec["depths"], self.inputs, strict=True))
        positions = torch.arange(x.size(1), device=x.device)[None]
        valid = positions < torch.as_tensor(sizes, device=x.device)[:, None]
        x = x * valid[:, :, None]
        h = x.transpose(1, 2)
        for op in self.mix:
            h = op(h) * valid[:, None, :]
        return self.output(x+h.transpose(1, 2))


def target_frames(speech, hidden, sizes, texts, languages, *, contrast=False):
    seq, keep = speech.targets(texts, sizes)
    truth = hidden.new_zeros((*hidden.shape[:2], 3))
    if not keep or not any(seq):
        return truth, None
    raw = speech.logits(hidden[keep])
    lengths = [sizes[i] for i in keep]
    occupancy = pronunciation_posterior(raw, lengths, seq)
    truth[keep] = frame_targets(raw, lengths, seq, speech.languages, [languages[i] for i in keep],
                                occupancy=occupancy)
    if not contrast:
        return truth, None
    post, ids, _ = occupancy
    _, (row, t), margin, pair = alternatives(raw, speech.languages)
    # Only count true reference mass on the two words this gate could actually emit.
    matched = (ids[row, None, :] == pair[:, :, None])
    weights = (matched * post[row, t, None, :]).sum(-1)
    return truth, (torch.as_tensor(keep, device=row.device)[row], t, margin, weights)


def pair_loss(logits, pairs):
    if pairs is None:
        return logits.sum()*0.
    row, t, margin, weights = pairs
    # The deployed correction cannot reverse a margin greater than six.
    weight = weights*(margin.abs() <= 6.)[:, None]
    delta = preferred_script(logits[row, t])
    odds = margin + .5*delta
    errors = torch.stack([F.softplus(odds), F.softplus(-odds)], -1)
    return (weight*errors).sum()/weight.sum().clamp_min(1.)


def preferred_script(logits):
    # Written Mandarin and Cantonese share the Han rows.
    mandarin, english, yue = logits.unbind(-1)
    return english - torch.logaddexp(mandarin, yue)


def alternatives(values, languages):
    top = values.argmax(-1)
    # Only select rows where an alternative can be heard. Punctuation and timing stay fixed.
    selected = languages[top] >= 0
    indices = selected.nonzero(as_tuple=True)
    speech = values[indices]
    ids, scores = [], []
    for k in (0, 1):
        rows = (languages == k).nonzero().flatten()
        score, i = speech.index_select(1, rows).max(-1)
        scores.append(score)
        ids.append(rows[i])
    return top, indices, scores[1]-scores[0], torch.stack(ids, -1)


def choose(options, route, *, scale, threshold=0.):
    top, indices, margin, ids = options
    lang = preferred_script(route)[indices]
    correction = (lang.abs()-threshold).clamp(0., 6.) * lang.sign()
    adjusted = margin+scale*correction
    path = top.clone()
    chosen = ids.gather(1, (adjusted > 0).long().unsqueeze(-1)).squeeze(-1)
    path[indices] = torch.where(adjusted != margin, chosen, top[indices])
    return path

def reweight(values, languages, route, *, scale=.5, threshold=1.):
    # Keep the strongest spoken logit fixed so a script preference can neither
    # create a new speech spike nor suppress one in favour of a blank.
    top, indices, margin, _ = alternatives(values, languages)
    lang = preferred_script(route)[indices]
    delta = (lang.abs()-threshold).clamp(0., 6.)*lang.sign()*scale
    shift = margin.relu()-(margin+delta).relu()
    selected = values[indices]
    selected += shift[:, None] * (languages >= 0)[None, :]
    selected += delta[:, None] * (languages == 1)[None, :]
    result = values.clone()
    result[indices] = selected
    return result


def focus_passages(target, spans, sizes, samples):
    """Keep the full context and the same loss mass per clip. Only redistribute supervision in time."""
    device = target.device
    frame = torch.arange(target.size(1), device=device)[None, :] + .5
    length = torch.as_tensor(samples, device=device)
    position = frame * (length / torch.as_tensor(sizes, device=device))[:, None]
    bounds = torch.tensor([s or (0,n) for s,n in zip(spans,samples,strict=True)], device=device)
    inside = (position >= bounds[:, :1]) & (position < bounds[:, 1:])
    local = target * inside.unsqueeze(-1)
    total = target.sum((1,2), keepdim=True)
    mass = local.sum((1,2), keepdim=True)
    # Ignore an empty or extremely weak alignment in the marked region.
    enhanced = .2*target + .8*local*(total/mass.clamp_min(1.))
    return torch.where(mass >= 1., enhanced, target)
