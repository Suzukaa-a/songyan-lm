"""Compress the acoustic blocks of a pretrained Conformer without changing its token interface."""

from contextlib import contextmanager

import torch
from torch import nn

from .structured import compensate, retained_groups


@contextmanager
def selected_layers(encoder, keep):
    """Evaluate a depth change without disturbing the pretrained layer numbers."""
    original = encoder.layers
    encoder.layers = nn.ModuleList(original[i] for i in keep)
    try:
        yield
    finally:
        encoder.layers = original


def branches(layers):
    for i, layer in enumerate(layers):
        for name in ("feed_forward1", "feed_forward2"):
            yield (i, name), getattr(layer, name)


class SpeechMoments:
    """Collect activations of the two gated FFNs on nonpadding acoustic frames."""

    def __init__(self, layers):
        self.frames = 0
        self.moments = {}
        self.handles = []
        for key, branch in branches(layers):
            projection = branch.down_proj
            d = projection.in_features
            gram = torch.zeros((d, d), device=projection.weight.device, dtype=torch.float32)
            self.moments[key] = gram
            self.handles.append(projection.register_forward_pre_hook(self.capture(gram)))

    def capture(self, gram):
        def add(module, inputs):
            x = inputs[0].reshape(-1, gram.size(0)).index_select(0, self.active).float()
            gram.addmm_(x.T, x)
        return add

    def select(self, mask):
        self.active = mask.flatten().nonzero().flatten()
        self.frames += self.active.numel()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def fixed_linear(w, bias):
    with torch.device("meta"):
        layer = nn.Linear(w.size(1), w.size(0), bias=bias is not None)
    layer.weight = nn.Parameter(w, requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(bias, requires_grad=False)
    return layer


@torch.no_grad()
def narrow_branch(branch, gram, keep, ridge):
    """Preserve SwiGLU pairs and regress the missing contributions on retained outputs."""
    if keep.numel() == gram.size(0):
        return
    down = branch.down_proj
    weight = compensate(gram, down.weight, keep, ridge)
    branch.down_proj = fixed_linear(weight, down.bias)
    for key in ("gate_proj", "up_proj"):
        layer = getattr(branch, key)
        bias = layer.bias.index_select(0, keep) if layer.bias is not None else None
        setattr(branch, key, fixed_linear(layer.weight.index_select(0, keep), bias))
    branch.intermediate_size = keep.numel()


def narrow_layers(encoder, moments, width, ridge):
    for key, branch in branches(encoder.layers):
        gram = moments[key]
        keep = retained_groups(gram, branch.down_proj.weight, 1, width)
        narrow_branch(branch, gram, keep, ridge)


@torch.no_grad()
def fold_updates(encoder, state):
    """Merge FP32 low-rank updates into the reduced BF16 matrices once, before rounding."""
    tensors = encoder.state_dict()
    spec, factors = state["spec"], state["model"]
    for index, path in enumerate(spec["paths"]):
        w = tensors[path]
        a = factors[f"updates.{index}.a"].to(device=w.device, dtype=torch.float32)
        b = factors[f"updates.{index}.b"].to(device=w.device, dtype=torch.float32)
        w.copy_(torch.addmm(w.float(), b, a))

