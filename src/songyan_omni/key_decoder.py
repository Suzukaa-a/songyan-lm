"""Independent keyboard decoder over raw taps and the written Han prefix."""
from math import log, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from songyan_omni.keystrokes import DILATIONS, KeyEncoder


class TapDecoderLayer(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.self_norm = nn.RMSNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.self_out = nn.Linear(width, width, bias=False)
        self.cross_norm = nn.RMSNorm(width, eps=1e-5)
        self.query = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2*width, bias=False)
        self.cross_out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.RMSNorm(width, eps=1e-5)
        self.expand = nn.Linear(width, 2*hidden, bias=False)
        self.reduce = nn.Linear(hidden, width, bias=False)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def memory(self, keys):
        return tuple(self.split(t) for t in self.kv(keys).chunk(2, -1))

    def forward(self, x, pair, mask, *, align=False):
        q, k, v = (self.split(t) for t in self.qkv(self.self_norm(x)).chunk(3, -1))
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.self_out(h.transpose(1, 2).flatten(2))
        query = self.split(self.query(self.cross_norm(x)))
        k, v = pair
        a = F.scaled_dot_product_attention(query, k, v, attn_mask=mask)
        cursor = None
        if align:
            # Only one head learns the end of each syllable. Other heads may
            # use the whole key sequence, including characters to the right.
            cursor = (query[:, 0] @ k[:, 0].transpose(1, 2))/sqrt(query.size(-1))
            cursor = cursor.masked_fill(~mask[:, 0], -torch.inf)
        x = x + self.cross_out(a.transpose(1, 2).flatten(2))
        gate, value = self.expand(self.ff_norm(x)).chunk(2, -1)
        return x + self.reduce(F.silu(gate)*value), cursor


class KeystrokeDecoder(nn.Module):
    """Generate Chinese text with a separate end symbol and no audio input."""

    def __init__(self, classes, width=192, depth=4, heads=3, hidden=512, distances=DILATIONS):
        super().__init__()
        self.encoder = KeyEncoder(classes, width, distances)
        self.encoder.classifier = nn.Identity()
        self.glyph = nn.Embedding(classes+1, width)
        self.layers = nn.ModuleList(TapDecoderLayer(width, heads, hidden) for _ in range(depth))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.input_scale = sqrt(width)
        freq = torch.exp(-log(10000)*torch.arange(0, width, 2)/width)
        phase = torch.arange(256)[:, None]*freq
        self.register_buffer("positions", torch.stack((phase.sin(), phase.cos()), -1).flatten(1),
                             persistent=False)
        nn.init.normal_(self.glyph.weight, std=1/self.input_scale)
        with torch.no_grad():
            for layer in self.layers:
                for w in (layer.reduce, layer.cross_out, layer.self_out):
                    w.weight.div_(sqrt(depth))

    def encode(self, keys):
        raw = self.encoder(keys)
        encoded = raw + self.positions[:keys.size(1)].to(raw.dtype)
        return [layer.memory(encoded) for layer in self.layers], keys[:, None, None, :].ne(0)

    def decode(self, memory, previous, *, align=False, last=False):
        pairs, mask = memory
        x = self.glyph(previous)*self.input_scale + self.positions[:previous.size(1)]
        x = x.to(pairs[0][0].dtype)
        cursor = None
        for i, (layer, pair) in enumerate(zip(self.layers, pairs, strict=True)):
            x, alignment = layer(x, pair, mask, align=align and i == 0)
            if i == 0:
                cursor = alignment
        if last:
            x = x[:, -1]
        return F.linear(self.norm(x), self.glyph.weight), cursor

    def forward(self, keys, previous, *, align=False):
        return self.decode(self.encode(keys), previous, align=align)

    @torch.no_grad()
    def greedy(self, keys, limit):
        state = self.encode(keys)
        previous = keys.new_zeros(len(keys), limit+1)
        ended = torch.zeros(len(keys), device=keys.device, dtype=torch.bool)
        for j in range(limit):
            logits, _ = self.decode(state, previous[:, :j+1], last=True)
            token = logits.argmax(-1).masked_fill(ended, 0)
            previous[:, j+1] = token
            ended |= token == 0
        return previous[:, 1:]


def tap_loss(model, keys, aligned, text, alignment_weight):
    # Row 0 marks the beginning and end. Ignore all positions after the first
    # end symbol but keep the end itself in the likelihood.
    previous = F.pad(text, (1, 0))
    expected = F.pad(text, (0, 1))
    valid = F.pad(text.ne(0), (1, 0), value=True)
    logits, cursor = model(keys, previous, align=True)
    labels = expected.masked_fill(~valid, -100)
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    marked = aligned.ne(0)
    positions = torch.arange(aligned.size(1), device=keys.device)
    ends = torch.zeros_like(previous)
    ends.scatter_add_(1, marked.cumsum(1), positions*marked)
    targets = ends[:, 1:].masked_fill(text.eq(0), -100)
    location = F.cross_entropy(cursor[:, :-1].flatten(0, 1), targets.flatten())
    return ce + alignment_weight*location, ce.detach(), location.detach()

