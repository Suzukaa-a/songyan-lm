"""Structured decoder compression from labelled calibration inputs.

Surviving head groups and SwiGLU channels can use ordinary dense kernels. Only
input second moments are accumulated. No generated transcripts or reference
model log probabilities are used as targets.
"""

from __future__ import annotations

import torch


def retained_groups(gram, weight, group, count):
    """Select intact GQA groups (or individual MLP channels) by output energy."""
    if gram.size(0) != weight.size(1) or weight.size(1) % group or not 0 < count <= weight.size(1)//group:
        raise ValueError("Choose a whole number of groups for this projection")
    energy = gram.diagonal() * weight.float().square().sum(0)
    scores = energy.view(-1, group).sum(1)
    blocks = scores.topk(count).indices.sort().values
    return (blocks[:, None]*group + torch.arange(group, device=weight.device)).flatten()


def compensate(gram, weight, keep, ridge):
    """Fold predictable contributions from removed inputs into the retained columns."""
    w = weight.float()
    if not ridge > 0:
        raise ValueError("Regularization must be positive")
    unselected = torch.ones(w.shape[1], device=w.device, dtype=torch.bool)
    unselected[keep] = False
    drop = unselected.nonzero().view(-1)
    retained = w.index_select(1, keep)
    if not drop.numel():
        return retained.to(weight.dtype)
    sub = gram.index_select(0, keep)
    cross = sub.index_select(1, drop)
    auto = sub.index_select(1, keep)
    # Regularize in channel-normalized units, including nearly silent channels.
    d = auto.diagonal()
    d.add_(d.clamp_min(d.mean().clamp_min(1.e-12)*1.e-4), alpha=ridge)
    assignment = torch.linalg.solve(auto, cross)
    retained.addmm_(w.index_select(1, drop), assignment.T)
    return retained.to(weight.dtype)


def live_positions(x, index):
    """Select each input up to the last supervised position, including its context."""
    batch, time = x.shape[:2]
    end = torch.zeros(batch, device=x.device, dtype=torch.long)
    end.scatter_reduce_(0, index // time, index % time, reduce="amax")
    return torch.arange(time, device=x.device)[None, :] <= end[:, None]


class ActivationMoments:
    """Accumulate only valid prefix and target positions. Exclude right padding."""

    def __init__(self, layers):
        self.stats = {}
        self.hooks = []
        self.active = None
        for idx, layer in enumerate(layers):
            for name, projection in (("attn", layer.self_attn.o_proj), ("mlp", layer.mlp.down_proj)):
                width = projection.in_features
                gram = torch.zeros((width, width), dtype=torch.float32, device=projection.weight.device)
                self.stats[idx, name] = gram
                self.hooks.append(projection.register_forward_pre_hook(self._hook(gram)))

    def _hook(self, gram):
        def capture(module, inputs):
            flat = inputs[0].reshape(-1, gram.size(0))
            selected = flat.index_select(0, self.active).float()
            gram.addmm_(selected.T, selected)
        return capture

    def batch(self, x, index):
        self.active = live_positions(x, index).flatten().nonzero().view(-1)

    def close(self):
        for handle in self.hooks:
            handle.remove()


def compress_layer(layer, stats, index, *, kv, ratio, dim, mlp, ridge, priority=None):
    state = layer.state_dict()
    a = stats[index, "attn"]
    weight = state["self_attn.o_proj.weight"]
    qs = retained_groups(a, weight, dim*ratio, kv)
    groups = qs.view(kv, -1)[:, 0] // (dim*ratio)
    ks = (groups[:, None]*dim + torch.arange(dim, device=groups.device)).flatten()
    for proj, channels in (("q_proj", qs), ("k_proj", ks), ("v_proj", ks)):
        for suffix in ("weight", "bias"):
            key = f"self_attn.{proj}.{suffix}"
            if key in state:
                state[key] = state[key].index_select(0, channels)
    state["self_attn.o_proj.weight"] = compensate(a, weight, qs, ridge)
    g = stats[index, "mlp"]
    weight = state["mlp.down_proj.weight"]
    channels = (retained_groups(g, weight, 1, mlp) if priority is None
                else priority.topk(mlp).indices.sort().values)
    for key in ("mlp.up_proj.weight", "mlp.gate_proj.weight"):
        state[key] = state[key].index_select(0, channels)
    state["mlp.down_proj.weight"] = compensate(g, weight, channels, ridge)
    return state


def protected_channels(importance):
    """Rank by the largest relative contribution to any one task in a layer.

    Rows correspond to tasks, columns to channels. Different task sample counts
    and loss magnitudes must not determine which channels survive.
    """
    mass = importance.sum(dim=-1, keepdim=True).clamp_min(1.e-20)
    return (importance / mass).amax(0)


class TaskSensitivity:
    """Measure output energy and first-order loss sensitivity for dense SwiGLU channels."""

    def __init__(self, layers):
        weights = [layer.mlp.down_proj.weight for layer in layers]
        self.norm = torch.stack([w.float().square().sum(0) for w in weights])
        self.energy = torch.zeros_like(self.norm)
        self.sensitivity = torch.zeros_like(self.norm)
        self.handles = [layer.mlp.down_proj.register_forward_pre_hook(self._hook(i))
                        for i, layer in enumerate(layers)]

    def _hook(self, i):
        def forward(module, inputs):
            values = inputs[0]
            live = self.live
            flat = values.flatten(0, 1).index_select(0, live).detach()
            self.energy[i].add_(flat.float().square().sum(0))

            def backward(grad):
                g = grad.flatten(0, 1).index_select(0, live).float()
                self.sensitivity[i].add_((flat * g).square().sum(0))

            values.register_hook(backward)
        return forward

    def batch(self, x, index):
        self.live = live_positions(x, index).flatten().nonzero().flatten()

    def finish_task(self):
        result = self.energy * self.norm, self.sensitivity.clone()
        self.energy.zero_()
        self.sensitivity.zero_()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()

