"""Upcycle disjoint groups of a pretrained gated FFN into a shared and routed MLP."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .unified_moe import FineGrainedMoE


class AlignedExperts(FineGrainedMoE):
    """Use dense residual weights only while ramping up sparse routing."""

    def __init__(self, hidden, shared, width, experts, active):
        super().__init__(hidden, shared, width, experts, active)
        self.sparsity = 1.
        self.balance = None
        self.valid = None

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            probs = F.linear(x.float(), self.router.weight.float()).softmax(-1)
            idx = (probs + self.expert_bias.float()).topk(self.top_k, sorted=False).indices
            selected = probs.gather(-1, idx)
            # These are disjoint parts of one MLP. Each contributes at unit scale
            # when routing logits agree, rather than averaging redundant copies.
            weights = self.top_k * selected / selected.sum(-1, keepdim=True).clamp_min(1.e-12)
            if self.training:
                live = self.valid.float() if self.valid is not None else torch.ones_like(probs[..., 0])
                counts = probs.new_zeros(self.n_experts)
                counts.scatter_add_(0, idx.flatten(), live.unsqueeze(-1).expand_as(idx).reshape(-1))
                total = live.sum().clamp_min(1.)
                self.last_load.copy_(counts / (total * self.top_k))
                mean = (probs * live.unsqueeze(-1)).flatten(0, -2).sum(0) / total
                self.balance = self.n_experts * (mean * self.last_load).sum()
        shared = self.shared(x)
        if self.training and self.sparsity < 1.:
            scales = torch.zeros_like(probs).scatter_(-1, idx, weights)
            scales = torch.lerp(torch.ones_like(scales), scales, self.sparsity)
            gu = F.linear(x, self.gate_up.flatten(0, 1))
            g, u = gu.unflatten(-1, (self.n_experts, 2, -1)).unbind(-2)
            h = F.silu(g)*u*scales.to(g.dtype).unsqueeze(-1)
            down = self.down.transpose(0, 1).flatten(1)
            return shared + F.linear(h.flatten(-2), down)
        y = self.route(x, idx)
        return shared + (y*weights.to(y.dtype).unsqueeze(-1)).sum(-2)

    @torch.no_grad()
    def initialize(self, dense, shared, groups, router):
        self.router.weight.copy_(router)
        self.shared.w_gate.weight.copy_(dense.gate_proj.weight[shared])
        self.shared.w_up.weight.copy_(dense.up_proj.weight[shared])
        self.shared.w_down.weight.copy_(dense.down_proj.weight[:, shared])
        self.gate_up.copy_(torch.cat([dense.gate_proj.weight[groups], dense.up_proj.weight[groups]], 1))
        self.down.copy_(dense.down_proj.weight[:, groups].transpose(0, 1))


def replace_mlps(decoder, config):
    for block in decoder.layers:
        block.mlp = AlignedExperts(decoder.config.hidden_size, **config)


def set_expert_fraction(model, fraction):
    for block in model.decoder.layers:
        block.mlp.sparsity = fraction


def routing_loss(model):
    return torch.stack([layer.mlp.balance for layer in model.decoder.layers]).mean()


def prototypes(samples, count, rounds=14):
    """Cluster normalized directions. A common offset must not determine the route."""
    x = samples.float()
    scale = x.square().mean(0).sqrt().clamp_min(1.e-4)
    x = x / scale
    common = F.normalize(x.mean(0), dim=0)
    x = F.normalize(x - (x @ common)[:, None] * common, dim=1)
    centers = x[torch.randperm(len(x), device=x.device)[:count]]
    for _ in range(rounds):
        affinity = x @ centers.T
        # Normalize both token and expert mass to keep distinct high-frequency
        # modes from monopolizing the initial centers.
        mass = (affinity * 18).softmax(dim=-1)
        for _ in range(5):
            mass /= mass.sum(0, keepdim=True).clamp_min(1.e-9)
            mass /= mass.sum(1, keepdim=True).clamp_min(1.e-9)
        centers = F.normalize(mass.T @ x, dim=1)
    centers = centers - centers.mean(0)
    router = centers / scale
    sigma = F.linear(samples.float(), router).std().clamp_min(1.e-5)
    return router * (.18 / sigma)


def partition_channels(energy, routes, shared, experts):
    """Assign every neuron once, maximizing energy kept when its expert fires."""
    size = energy.shape[1]
    if (size - shared) % experts or not 0 < shared < size:
        raise ValueError("The routed channels must divide evenly among experts")
    width = (size - shared) // experts
    active = energy.new_zeros((len(energy), experts)).scatter_(1, routes, 1.)
    kept = active.T @ energy
    total = energy.sum(0)
    # A high-energy neuron local to one expert can stay there. Shared capacity
    # goes to channels that would lose energy under every single-expert choice.
    shared_idx = (total - kept.amax(0)).topk(shared).indices
    free = torch.ones(size, device=energy.device, dtype=torch.bool)
    free[shared_idx] = False
    remaining = free.nonzero().flatten()
    scores = kept.index_select(1, remaining)
    best = scores.topk(2, dim=0).values
    priority = (best[0] - best[1]).argsort(descending=True)
    choices = scores.index_select(1, priority).argsort(0, descending=True).T.tolist()
    groups = [[] for _ in range(experts)]
    for channel, order in zip(remaining[priority].tolist(), choices, strict=True):
        for idx in order:
            if len(groups[idx]) < width:
                groups[idx].append(channel)
                break
    routed_idx = torch.tensor(groups, device=energy.device)
    captured = total[shared_idx].sum() + kept.gather(1, routed_idx).sum()
    return shared_idx, routed_idx, captured / total.sum().clamp_min(1.e-9)


@torch.no_grad()
def upcycle(dense, samples, config):
    router = prototypes(samples, config["experts"])
    scores = F.linear(samples.float(), router)
    routes = scores.topk(config["active"], dim=1).indices
    # A channel is important if both its activation and output column are large.
    hidden = F.silu(dense.gate_proj(samples)) * dense.up_proj(samples)
    energy = hidden.float().square_() * dense.down_proj.weight.float().square().sum(0)
    shared, groups, capture = partition_channels(energy, routes, config["shared"], config["experts"])
    layer = AlignedExperts(samples.size(-1), **config).to(device=samples.device, dtype=samples.dtype)
    layer.initialize(dense, shared, groups, router)
    return layer, capture

