"""Calibrate language preferences of the mobile experts on labelled training examples."""

from dataclasses import dataclass
from itertools import combinations
import re

import torch
from torch.nn import functional as F

from .tokenizer import BYTE_OFFSET, PHONETIC_START


def token_languages(tok, device):
    """Only pronounceable targets get a preference. Raw keystrokes and padding do not."""
    labels = []
    for i, raw in enumerate(tok.id_to_bytes):
        text = raw.decode("utf-8", errors="ignore") if BYTE_OFFSET <= i < PHONETIC_START else ""
        han = bool(re.search(r"[\u3400-\u9fff]", text))
        latin = bool(re.search("[a-zA-Z]", text))
        labels.append(0 if han and not latin else 1 if latin and not han else -1)
    return torch.tensor(labels, device=device)


def language_targets(lookup, languages, width, ix, target):
    """Predict the next symbol from the causal state. Skip across punctuation but never across examples."""
    yue = torch.tensor([lang in ("jp", "yue") for lang in languages], device=target.device)
    groups = lookup[target]
    row = ix // width
    groups = torch.where((groups == 0) & yue[row], 2, groups)
    position = torch.arange(len(groups), device=target.device)
    last = (position.masked_fill(groups < 0, -1).cummax(0).values + 1)
    previous = F.pad(last[:-1], (1, 0)) - 1
    switched = ((previous >= 0) & (row[previous] == row) & (groups >= 0) &
                (groups[previous] != groups))
    hot = F.one_hot(groups.clamp_min(0), 3).float() * (groups >= 0)[:, None]
    # Do not force a cutover on the first token of a language switch.
    soft = torch.where(switched[:, None], (hot + hot[previous]) * .5, hot)
    return groups, switched, soft


@dataclass
class RoutingLabels:
    positions: torch.Tensor
    weights: torch.Tensor
    pairs: torch.Tensor

    def loss(self, probabilities):
        live = probabilities.flatten(0, 1).index_select(0, self.positions)
        with torch.autocast(device_type=live.device.type, enabled=False):
            group_prob = live.float() @ self.pairs
            return -(group_prob.clamp_min(1.e-7).log() * self.weights).sum()


class LanguageRouting:
    """Training-only guidance. The deployed sparse forward pass needs no language ID."""

    def __init__(self, tok, assignments, device):
        self.lookup = token_languages(tok, device)
        # Keep the fourth pair unconstrained and available to all languages.
        self.pairs = F.one_hot(torch.tensor(assignments, device=device), 4).float()[:, :, :3]

    def targets(self, languages, width, ix, labels):
        _, _, weights = language_targets(self.lookup, languages, width, ix, labels)
        # Scale sublinearly with language frequency to avoid dominating rare batches.
        weights = weights * weights.sum(0).clamp_min(1.).rsqrt()
        weights = weights / weights.sum().clamp_min(1.)
        return [RoutingLabels(ix, weights, layer) for layer in self.pairs]


def assign_pairs(load):
    """Assign two distinct experts per language by lift relative to their mean usage.

    load is [language, expert]. Exhaustive assignment is inexpensive for 8 experts,
    including two spare experts, and avoids choosing the same expert twice.
    """
    scores = (load - load.mean(0)).tolist()
    experts = set(range(8))
    best_score = -float("inf")
    for a in combinations(range(8), 2):
        other = sorted(experts.difference(a))
        for b in combinations(other, 2):
            for c in combinations(sorted(experts.difference(a, b)), 2):
                value = sum(scores[k][i] for k, pair in enumerate((a, b, c)) for i in pair)
                if value > best_score:
                    best_score = value
                    best = (a, b, c)
    result = [3]*8
    for k, group in enumerate(best):
        for i in group:
            result[i] = k
    return result


@dataclass
class NextLanguage:
    """Supervise the classifier only. Its predictions, never these labels, drive the experts."""

    positions: torch.Tensor
    groups: torch.Tensor
    weights: torch.Tensor

    def loss(self, logits):
        selected = logits.flatten(0, 1).index_select(0, self.positions)
        scores = F.cross_entropy(selected.float(), self.groups, reduction="none", ignore_index=-1)
        return (scores * self.weights).sum()


class LanguageSupervision:
    def __init__(self, tok, device):
        self.lookup = token_languages(tok, device)

    def targets(self, languages, width, ix, labels):
        groups, switches, _ = language_targets(self.lookup, languages, width, ix, labels)
        # Keep the new language as the target on the first piece of a switch.
        weight = (groups >= 0).float() + 3. * switches.float()
        return NextLanguage(ix, groups, weight / weight.sum().clamp_min(1.))


class LanguageGate(torch.nn.Module):
    """A mixture of three router adjustments, with a common base for uncertain positions."""

    def __init__(self, width, experts):
        super().__init__()
        # Use a single small projection for all three languages and all experts.
        self.weight = torch.nn.Parameter(torch.zeros(3 + 3 * experts, width))
        torch.nn.init.normal_(self.weight[:3], std=.01)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = F.linear(x.float(), self.weight.float())
            logits = y[..., :3]
            # Centering cancels the adjustment when the model has no language preference.
            mass = logits.softmax(-1) - 1./3
            adjustment = (mass.unsqueeze(-1) * y[..., 3:].unflatten(-1, (3, -1))).sum(-2)
            return adjustment, logits

