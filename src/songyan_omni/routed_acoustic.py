"""Language-conditioned residuals on a shared encoder and sampled mixed word error training."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from itertools import groupby

import torch
from torch import nn
from torch.nn import functional as F

from .acoustic_prompt import block
from .ctc_choices import distance
from .ctc_equivalence import spoken_word_starts, transcript
from .ctc_refinement import frame_targets
from .data_utils import tokenize_for_mer
from .frame_route import reweight


class BilingualResidual(nn.Module):
    """A shared trunk, plus two equal-width FFNs routed at acoustic frame resolution."""

    def __init__(self, dim, width, routed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(dim, 2) if routed else None
        self.up = nn.Linear(dim, 2*width, bias=False)
        self.down = nn.Linear(2*width, dim, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x):
        # Scale the update in the coordinates of this layer. Preserve the four query vectors.
        h = F.layer_norm(x, (x.shape[-1],))
        features = F.silu(self.up(h))
        if self.gate is None:
            scores = None
        else:
            scores = self.gate(h)
            weights = 2*scores.float().softmax(-1).to(features.dtype)
            features = (features.unflatten(-1, (2, -1))*weights.unsqueeze(-1)).flatten(-2)
        change = self.down(features)
        scale = x.detach().float().square().mean(-1, keepdim=True).sqrt()
        return x + (.25*scale*change.float()).to(x.dtype), scores


class SpeechExperts(nn.Module):
    def __init__(self, *, layers=(36, 46, 55, 63, 68), dim=512, width=160, routed=True):
        super().__init__()
        self.spec = dict(layers=tuple(layers), dim=dim, width=width, routed=routed)
        # Gate initialization uses a forked RNG so both arms have identical FFN weights.
        self.blocks = nn.ModuleList(BilingualResidual(dim, width, routed) for _ in layers)

    @contextmanager
    def attach(self, network):
        predictions = []
        handles = []
        for i, residual in zip(self.spec["layers"], self.blocks, strict=True):
            def augment(_layer, _inputs, result, branch=residual):
                h, route = branch(result[0][:, 4:])
                if route is not None:
                    predictions.append(route)
                return (torch.cat((result[0][:, :4], h), dim=1), *result[1:])
            handles.append(block(network, i).register_forward_hook(augment))
        try:
            yield predictions
        finally:
            for handle in handles:
                handle.remove()


def acoustic_forward(draft, waves):
    s = draft.speech
    hidden, queries, sizes, _ = s.encode(waves)
    score = s.logits(hidden)
    with torch.no_grad():
        route = draft.route(draft.taps.states, sizes)
        adjusted = reweight(score.detach(), s.languages, route)
    # The pre-existing readout has hard decisions. The acoustic score itself has unit derivative.
    if score.requires_grad:
        adjusted = adjusted + (score - score.detach())
    return adjusted, sizes, hidden, queries


@torch.no_grad()
def language_targets(speech, raw, sizes, texts, languages):
    labels, keep = speech.targets([spoken_word_starts(transcript(t)) for t in texts], sizes)
    target = raw.new_zeros((*raw.shape[:2], 2))
    if keep:
        truth = frame_targets(raw[keep], [sizes[i] for i in keep], labels, speech.languages,
                              [languages[i] for i in keep])
        target[keep] = torch.stack((truth[..., 0]+truth[..., 2], truth[..., 1]), -1)
    return target


def route_loss(predictions, target):
    # Normalize the two scripts separately. A mostly Chinese batch still teaches English.
    counts = target.sum((0, 1))
    active = (counts > 0).sum().clamp_min(1)
    normalized = target/counts.clamp_min(1.)
    cost = sum(-(s.log_softmax(-1)*normalized).sum() for s in predictions)
    return cost/(active*len(predictions))


def read_path(path, pieces):
    return "".join(pieces[i] for i, _ in groupby(path) if i)


def path_costs(paths, lengths, texts, pieces):
    # Cache only within one batch. Several alignments collapse to the same words.
    @lru_cache(maxsize=2048)
    def tokens(text):
        return tokenize_for_mer(text)

    output = []
    for length, text, rows in zip(lengths, texts, paths, strict=True):
        ref = tokens(text)
        costs = [distance(ref, tokens(read_path(row[:length], pieces))) for row in rows]
        output.append([c/max(3, len(ref)) for c in costs])
    return output


def paired_risk(log_probs, costs):
    # Using the mean of the other independent paths as a baseline is unbiased.
    # When all draws have the same error, no timing or spelling preference is learned.
    advantage = (costs - costs.mean(1, keepdim=True))/(costs.size(1)-1)
    return (advantage.detach()*log_probs).sum(1).mean()


def replacement_costs(paths, lengths, texts, pieces, window, padded):
    """Score whole transcripts while exchanging one frame interval per pair at a time."""
    blocks = (padded + window - 1)//window
    costs, changes = [], []
    for length, text, samples in zip(lengths, texts, paths, strict=True):
        truth = tokenize_for_mer(text)
        size = len(samples)//2
        deltas = [[0.]*size for _ in range(blocks)]
        errors, cache = [], {}

        def cost(ids):
            compressed = tuple(k for k, _ in groupby(ids) if k)
            value = cache.get(compressed)
            if value is None:
                hyp = "".join(pieces[k] for k in compressed)
                value = distance(truth, tokenize_for_mer(hyp))/max(3, len(truth))
                cache[compressed] = value
            return value

        for j in range(size):
            left, right = samples[2*j][:length], samples[2*j+1][:length]
            before = cost(left)
            errors.append(before)
            for t in range(0, length, window):
                # The path uses right's prefix and left's suffix. Both are independent
                # of the two alternatives inside this block. Collapse only after the swap.
                end = min(length, t + window)
                if left[t:end] == right[t:end]:
                    continue
                left[t:end] = right[t:end]
                after = cost(left)
                deltas[t//window][j] = before - after
                before = after
            errors.append(before)
        costs.append(errors)
        changes.append(deltas)
    return costs, changes


def local_risk(selected, valid, costs, changes, window):
    """Unbiased score-function estimate for independent CTC emissions, not prefix models."""
    steps = torch.arange(selected.size(1), device=selected.device)//window
    paired = selected[..., ::2] - selected[..., 1::2]
    # With the other frames fixed, E[(R(a)-R(b))*(g(a)-g(b))] is twice E[R*g].
    block = .5*(paired*changes.detach()[:, steps]*valid[..., None]).sum(1).mean(1)
    # When the entire utterance is one block, all draws can share one baseline.
    score = (selected*valid[..., None]).sum(1)
    advantage = (costs - costs.mean(1, keepdim=True))/(costs.size(1)-1)
    ordinary = (advantage.detach()*score).sum(1)
    return torch.where(valid.sum(1) <= window, ordinary, block).mean()


def sampled_mer(adjusted, lengths, texts, pieces, draws, temperature, *, window=0):
    if window and (window < 0 or draws < 2 or draws % 2):
        raise ValueError("Frame replacement requires a positive window and paired CTC samples")
    scores, ids = adjusted.topk(12, dim=-1)
    log_probs = (scores.float()/temperature).log_softmax(-1)
    with torch.no_grad():
        choice = torch.multinomial(log_probs.exp().flatten(0, 1), draws, replacement=True)
        choice = choice.view(*log_probs.shape[:2], draws)
        paths = ids.gather(-1, choice).transpose(1, 2).tolist()
        if window:
            values, deltas = replacement_costs(paths, lengths, texts, pieces, window, adjusted.size(1))
            changes = log_probs.new_tensor(deltas)
            costs = log_probs.new_tensor(values)
        else:
            costs = adjusted.new_tensor(path_costs(paths, lengths, texts, pieces))
    frame = torch.arange(adjusted.shape[1], device=adjusted.device)
    valid = frame[None, :] < torch.as_tensor(lengths, device=frame.device)[:, None]
    selected = log_probs.gather(-1, choice)
    if window:
        risk = local_risk(selected, valid, costs, changes, window)
    else:
        risk = paired_risk((selected*valid.unsqueeze(-1)).sum(1), costs)
    return risk, costs.mean(), costs.std(dim=1).mean()


def posterior_distance(reference, adjusted, lengths):
    # Keep a trust region per emitted symbol, including the model's silence decisions.
    log_p = reference.float().log_softmax(-1)
    log_q = adjusted.float().log_softmax(-1)
    dist = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
    frames = torch.arange(adjusted.shape[1], device=adjusted.device)
    valid = frames[None, :] < torch.as_tensor(lengths, device=frames.device)[:, None]
    units = ((1-log_p[..., 0].exp())*valid).sum(-1).clamp_min(3.)
    return ((dist*valid).sum(-1)/units).mean()
