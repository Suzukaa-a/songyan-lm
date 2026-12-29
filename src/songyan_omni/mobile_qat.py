"""Training arithmetic for the W4G32, row-wise A8 and Q8G32 speech reader."""

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F


class _Round8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, packed):
        rows = x.reshape(-1, group).float()
        peak = rows.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(peak > 1.e-8, peak / 127., 1.)
        code = (rows * scale.reciprocal()).round_().clamp_(-127, 127)
        if packed:
            scale = scale.half().float()
        return code.mul_(scale).view_as(x).to(x.dtype)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None, None


def row8(x):
    return _Round8.apply(x, x.shape[-1], False)


def cache8(x):
    return _Round8.apply(x, 32, True)


def packed_heads(query, key, value):
    # Rotary embeddings come before packing. Only stored K and V use FP16 scales.
    return _Round8.apply(query, 32, False), cache8(key), cache8(value)


def mobile_attention(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    return sdpa_attention_forward(module, *packed_heads(query, key, value), attention_mask, **kwargs)


class MobileLinear(nn.Linear):
    def __init__(self, layer):
        super().__init__(layer.in_features, layer.out_features, layer.bias is not None, device="meta")
        self.weight = layer.weight
        self.bias = layer.bias

    def forward(self, x):
        # Keep the unquantized input for the separately exported low-rank path.
        return F.linear(row8(x), self.weight, self.bias)


class MergedLinear(MobileLinear):
    def __init__(self, layer, update):
        super().__init__(layer)
        self.update = update

    def forward(self, x):
        # Export folds the low-rank update before selecting the row scale.
        with torch.autocast(x.device.type, enabled=False):
            weight = torch.addmm(self.weight, self.update.b, self.update.a)
        return F.linear(row8(x), row8(weight), self.bias)


class _TrainableRow8(nn.Module):
    def forward(self, weight):
        return row8(weight)


@torch.no_grad()
def prepare_keyboard(model, updates=None, *, trainable_layers=0):
    """Run the same W8A8 projections and Q8G32 attention cache in both input modes."""
    folds = {}
    if updates is not None:
        folds = {model.get_submodule(key.removesuffix(".weight")): change
                 for key, change in zip(updates.paths, updates.updates, strict=True)}

    def quantize(weight):
        rows = weight.float()
        peak = rows.abs().amax(-1, keepdim=True)
        scale = torch.where(peak > 1.e-8, peak/127., 1.)
        weight.copy_((rows/scale).round().clamp_(-127,127)*scale)

    if not 0 <= trainable_layers <= len(model.net.layers) or trainable_layers and updates is not None:
        raise ValueError("Choose dense keyboard layers or a low-rank update")

    def projection(layer, name, trainable):
        if trainable:
            from torch.nn.utils.parametrize import register_parametrization
            getattr(layer, name).requires_grad_(True)
            register_parametrization(layer, name, _TrainableRow8(), unsafe=True)
        else:
            quantize(getattr(layer, name))

    if trainable_layers:
        model.requires_grad_(False)
    quantize(model.embed.weight)
    for i, block in enumerate(model.net.layers):
        trainable = i >= len(model.net.layers) - trainable_layers
        block.attn.pack_heads = packed_heads
        block.moe.expert_activation = row8
        projection(block.moe, "gate_up", trainable)
        projection(block.moe, "down", trainable)
        # The native router and language gate use float weights and inputs.
        for group in (block.attn, block.moe.shared):
            for name, layer in list(group.named_children()):
                if layer in folds:
                    group.set_submodule(name, MergedLinear(layer, folds[layer]))
                elif isinstance(layer, nn.Linear):
                    mobile = MobileLinear(layer)
                    projection(mobile, "weight", trainable)
                    group.set_submodule(name, mobile)
    model.logit_activation = row8


def prepare_activations(net):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    for name, layer in list(net.named_modules()):
        if isinstance(layer, nn.Linear) and name.startswith(("encoder.layers.", "decoder.layers.",
                                                            "encoder.proj", "encoder.subsampler.out_proj")):
            net.set_submodule(name, MobileLinear(layer))
    net.logit_activation = row8
    ALL_ATTENTION_FUNCTIONS.register("songyan_mobile", mobile_attention)
    # Keep the backbone's SDPA mask builder, including the causal training mask.
    config = copy(net.decoder.config)
    config._attn_implementation = "songyan_mobile"
    for layer in net.decoder.layers:
        layer.self_attn.config = config


def scale_key(name):
    return name.replace(".", "_")


def learned_scales(scales, adjustment):
    # The reader stores one binary16 scale per 32 signed nibbles.
    return (scales.float() * (1. + adjustment.clamp(-.25, .25))).half()


def group_codes(packed):
    halves = packed.unflatten(1, (-1, 16))
    return torch.cat((halves & 15, halves >> 4), dim=-1).to(torch.int8) - 8


class TrainableGroups(MobileLinear):
    def __init__(self, layer, packed, scales):
        super().__init__(layer)
        self.register_buffer("codes", group_codes(packed), persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.adjustment = nn.Parameter(torch.zeros_like(scales, dtype=torch.float32))

    def forward(self, x):
        scale = learned_scales(self.scales, self.adjustment)
        weight = (self.codes * scale.float().unsqueeze(-1)).flatten(1).to(self.weight.dtype)
        return F.linear(row8(x), weight, self.bias)


def train_group_scales(net, reader, *, decoder=False):
    targets = ("encoder.layers.", "decoder.layers.") if decoder else ("encoder.layers.",)
    adjustments = nn.ParameterDict()
    for name, layer in list(net.named_modules()):
        if isinstance(layer, MobileLinear) and name.startswith(targets):
            path = reader/"matrices"/(name+".pt")
            packed, scales = torch.load(path, map_location=layer.weight.device, weights_only=True)
            op = TrainableGroups(layer, packed, scales)
            net.set_submodule(name, op)
            adjustments[scale_key(name)] = op.adjustment
    return adjustments


@torch.no_grad()
def restore_scales(net, reader, state, *, decoder=False):
    targets = ("encoder.layers.", "decoder.layers.") if decoder else ("encoder.layers.",)
    for name, layer in net.named_modules():
        if isinstance(layer, nn.Linear) and name.startswith(targets):
            path = reader/"matrices"/(name+".pt")
            packed, scales = torch.load(path, map_location="cpu", weights_only=True)
            scale = learned_scales(scales, state["scales."+scale_key(name)])
            weight = group_codes(packed) * scale.float().unsqueeze(-1)
            layer.weight.copy_(weight.flatten(1))

