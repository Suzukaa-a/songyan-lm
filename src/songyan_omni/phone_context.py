"""Conditional spelling scores from both sides of a pronunciation.

For a candidate at i, neither context stream can observe the character at i.
They share weights and run once per sequence, including when many characters
compete. The alphabet and word embedding are the regular keyboard's.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def previous(x, distance=1):
    return F.pad(x, (0, 0, distance, 0))[:, :x.shape[1]]


class DirectionalBlock(nn.Module):
    def __init__(self, width, distance):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Linear(2*width, 2*width)
        self.out = nn.Linear(width, width)
        self.distance = distance

    def forward(self, x):
        z = self.norm(x)
        content, gate = self.mix(torch.cat([z, previous(z,self.distance)],-1)).chunk(2, -1)
        return x + self.out(content * gate.sigmoid())


class PhoneContext(nn.Module):
    def __init__(self, embedding, width=128, depth=4):
        super().__init__()
        self.spec = dict(width=width, depth=depth)
        # Retain a single copy in the keyboard bundle. The same projection
        # identifies the center syllable, neighbouring words and spelling options.
        self.register_buffer("word", F.layer_norm(embedding.detach().float(), (embedding.size(1),)),
                             persistent=False)
        self.project = nn.Linear(embedding.size(1), width, bias=False)
        self.layers = nn.ModuleList(DirectionalBlock(width, 1<<k) for k in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(width*3), nn.Linear(width*3, width*2),
                                  nn.SiLU(), nn.Linear(width*2, width), nn.LayerNorm(width))
        self.key = nn.Linear(width, width, bias=False)

    def encode(self, tokens, phones):
        table = self.project(self.word)
        seq = F.embedding(tokens, table)
        valid = tokens.ne(0)[..., None]
        x = torch.cat([seq, seq.flip(1)])
        mask = torch.cat([valid, valid.flip(1)]).to(x.dtype)
        for layer in self.layers:
            x = layer(x*mask)
        left, right = previous(x*mask).chunk(2)
        query = self.head(torch.cat([left, right.flip(1), F.embedding(phones, table)], -1))
        return query / math.sqrt(query.size(-1)), self.key(table)

    def forward(self, tokens, phones, candidates):
        query, keys = self.encode(tokens, phones)
        options = F.embedding(candidates, keys)
        return (query.unsqueeze(-2)*options).sum(-1)


def read_keyboard(path):
    value = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return value["model"]["net.embed_tokens.weight"], value["spec"]["decoder"], value["step"]

