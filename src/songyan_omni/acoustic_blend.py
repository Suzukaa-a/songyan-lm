"""Learn the amount of parameter transfer between aligned speech encoders without a runtime branch."""

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize


def layer_index(key):
    group, index, *_ = key.split(".")
    if group == "encoders0":
        return 0
    if group == "encoders":
        return int(index)+1
    if group == "tp_encoders":
        return int(index)+50
    if group in ("after_norm","tp_norm"):
        return 49 if group == "after_norm" else 69
    raise ValueError(f"Unknown acoustic layer {key}")


def source_weights(source):
    weights = torch.load(Path(source)/"model.pt", map_location="cpu", weights_only=True, mmap=True)
    return {k.removeprefix("audio_encoder."):v for k,v in weights.items() if k.startswith("audio_encoder.")}


def rate(factors):
    # Preserve the original CTC alignment at the top. The two networks diverge in their text stacks.
    return .25 + .25*torch.tanh(factors)


def blend(weight, target, factors):
    grouped = weight.view(factors.numel(),-1)
    return torch.lerp(grouped, target.view_as(grouped), rate(factors)[:,None]).view_as(weight)


class TransferWeight(nn.Module):
    def __init__(self, source, factors):
        super().__init__()
        self.register_buffer("target", source, persistent=False)
        self.factors = factors

    def forward(self, original):
        return blend(original, self.target, self.factors)


class TransferRates(nn.Module):
    """Share a transfer coefficient between a group of output channels and corresponding biases."""

    def __init__(self, encoder, source, *, start=1, stop=50, channels=32):
        super().__init__()
        if not 0 <= start < stop <= 50 or channels <= 0:
            raise ValueError("Choose a range in the first 50 acoustic layers and a positive group size")
        encoder.requires_grad_(False)
        self.factors = nn.ParameterList()
        self.index = {}
        self.dim = 0
        for key, weight in list(encoder.named_parameters()):
            if not start <= layer_index(key) < stop:
                continue
            name, field = key.rsplit(".",1)
            layer = encoder.get_submodule(name)
            target = source[key]
            if weight.shape != target.shape or weight.size(0)%channels:
                raise ValueError(f"Cannot group the two acoustic projections at {name}")
            if name not in self.index:
                self.index[name] = len(self.factors)
                alpha = nn.Parameter(weight.new_zeros(weight.size(0)//channels))
                self.factors.append(alpha)
                self.dim += alpha.numel()
            change = TransferWeight(target.to(weight),self.factors[self.index[name]])
            parametrize.register_parametrization(layer,field,change)
        self.spec = dict(start=start, stop=stop, channels=channels, index=self.index)

    def values(self):
        return rate(torch.cat(list(self.factors)))


def from_factors(key, original, target, saved):
    name = key.rsplit(".",1)[0]
    index = saved["spec"]["index"].get(name)
    if index is None:
        return original
    factors = saved["model"][f"factors.{index}"].to(original)
    return blend(original,target.to(original),factors)

