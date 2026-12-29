"""Rank same-pronunciation characters using the keyboard's own character and pinyin embeddings."""

from collections import defaultdict
import math

import torch
from torch import nn
import torch.nn.functional as F


class Alphabet:
    def __init__(self, token_ids, phone_ids, symbols):
        self.token_ids = torch.tensor([0, *token_ids], dtype=torch.long)
        self.phone_ids = torch.tensor([0, *phone_ids], dtype=torch.long)
        self.symbols = ["", *symbols]
        self.codes = {c: i for i, c in enumerate(symbols, 1)}
        by_phone = defaultdict(list)
        for i, p in enumerate(phone_ids, 1):
            by_phone[p].append(i)
        n = max(map(len, by_phone.values()))
        self.options = torch.zeros(len(symbols)+1, n, dtype=torch.long)
        self.index = torch.zeros(len(symbols)+1, dtype=torch.long)
        for group in by_phone.values():
            self.options[group, :len(group)] = torch.tensor(group)
            self.index[group] = torch.arange(len(group))

    @classmethod
    def load(cls, tokenizer, lexicon):
        from .context_words import lexicon as readings
        from .tokenizer import SongyanUnifiedTokenizer
        t = SongyanUnifiedTokenizer.load(tokenizer)
        names = readings(lexicon)
        items = {}
        for i, word in enumerate(t.id_to_bytes):
            if len(word) != 3:
                continue
            c = word.decode(errors="ignore")
            if len(c) == 1 and "\u4e00" <= c <= "\u9fff":
                syllable = t.pinyin_to_id.get(names.get(c))
                if syllable:
                    items.setdefault(c, (i, syllable))
        return cls([v[0] for v in items.values()], [v[1] for v in items.values()], list(items))

    def runs(self, text):
        """Do not join context across a word that the shared alphabet cannot spell."""
        part = []
        for i, c in enumerate(text):
            code = self.codes.get(c)
            if code:
                part.append(code)
            elif part:
                yield i-len(part), part
                part = []
        if part:
            yield len(text)-len(part), part


def reverse_valid(x, lengths):
    pos = torch.arange(x.size(1), device=x.device)
    ids = (lengths[:, None] - 1 - pos).clamp_min(0)
    return x[torch.arange(len(x), device=x.device)[:, None], ids]


class ReadingBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = width//64
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width*3, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*3), nn.GELU(),
                                  nn.Linear(width*3, width))

    def forward(self, x, sin, cos):
        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            return torch.cat((a*cos-b*sin, a*sin+b*cos), -1)

        q, k, v = self.qkv(self.attn_norm(x)).view(len(x), x.size(1), 3, self.heads, 64).unbind(2)
        attention = F.scaled_dot_product_attention(rotate(q).transpose(1, 2), rotate(k).transpose(1, 2),
                                                  v.transpose(1, 2), is_causal=True)
        x = x+self.o(attention.transpose(1, 2).reshape(x.shape))
        return x+self.ffn(x)


class ReadingChoice(nn.Module):
    def __init__(self, embedding, alphabet, width=256, depth=4):
        super().__init__()
        self.spec = {"width": width, "depth": depth}
        # Reuse the keyboard table, but keep it frozen across both tasks.
        for name, idx in (("glyphs", alphabet.token_ids), ("phones", alphabet.phone_ids)):
            table = F.layer_norm(embedding.detach()[idx].float(), (embedding.size(1),))
            table[0].zero_()
            self.register_buffer(name, table, persistent=False)
        self.register_buffer("options", alphabet.options, persistent=False)
        self.register_buffer("index", alphabet.index, persistent=False)
        self.word = nn.Linear(embedding.size(1), width, bias=False)
        self.phone = nn.Linear(embedding.size(1), width, bias=False)
        self.extra = nn.Parameter(torch.zeros(len(alphabet.symbols), width//2))
        self.layers = nn.ModuleList(ReadingBlock(width) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width*2), nn.Linear(width*2, width*2), nn.GELU(),
                                    nn.Linear(width*2, width//2), nn.LayerNorm(width//2))
        self.keys = nn.Linear(embedding.size(1), width//2, bias=False)
        self.bias = nn.Parameter(torch.zeros(len(alphabet.symbols)))

    def forward(self, readings, visible):
        """Never expose the target character to either direction at its own position."""
        lengths = readings.ne(0).sum(1)
        sound = torch.cat((readings, reverse_valid(readings, lengths)))
        context = torch.cat((visible, reverse_valid(visible, lengths)))
        before = F.pad(context[:, :-1], (1, 0))
        table = self.word(self.glyphs)
        x = F.embedding(before, table)+F.embedding(sound, self.phone(self.phones))
        freq = torch.arange(x.size(1), dtype=torch.float, device=x.device)[:, None, None]*(
            10000.**(-torch.arange(32, device=x.device)/32.))
        sin, cos = freq.sin().to(x.dtype), freq.cos().to(x.dtype)
        for layer in self.layers:
            x = layer(x, sin, cos)
        left, right = x.chunk(2)
        query = self.output(torch.cat((left, reverse_valid(right, lengths)), -1))
        keys = self.keys(self.glyphs)+self.extra
        scores = F.linear(query/math.sqrt(query.size(-1)), keys, self.bias)
        candidates = self.options[readings]
        scores = scores.gather(-1, candidates).float()
        return scores.masked_fill(candidates.eq(0), -1.e4)



class SpellingContext(nn.Module):
    """Predict every character from its neighbours without using its own sound or spelling."""

    def __init__(self, embedding, glyph_ids, width=256, depth=5):
        super().__init__()
        from .mobile_qat import row8

        self.spec = dict(width=width, depth=depth, embedding=embedding.size(1), glyphs=len(glyph_ids))
        # A zero row represents a masked or unknown neighbour. Sequence lengths
        # come from the uncorrupted input, so it never truncates a sentence.
        glyphs = row8(embedding.detach()[glyph_ids].float())
        normalized = F.layer_norm(glyphs, (glyphs.size(-1),))
        self.register_buffer("glyphs", F.pad(normalized, (0, 0, 1, 0)), persistent=False)
        self.word = nn.Linear(embedding.size(1), width, bias=False)
        self.direction = nn.Parameter(torch.randn(2, 1, 1, width)*.05)
        self.blocks = nn.ModuleList(ReadingBlock(width) for _ in range(depth))
        hidden = width//2
        self.project = nn.Sequential(nn.LayerNorm(width*2), nn.Linear(width*2, width*2), nn.GELU(),
                                     nn.Linear(width*2, hidden), nn.LayerNorm(hidden))
        self.out = nn.Linear(embedding.size(1), hidden, bias=False)
        self.adjust = nn.Parameter(torch.zeros(len(glyph_ids)+1, hidden))
        self.bias = nn.Parameter(torch.zeros(len(glyph_ids)+1))

    def encode(self, words, lengths):
        backward = reverse_valid(words, lengths)
        previous = F.pad(torch.stack([words, backward])[:, :, :-1], (1, 0))
        # These directions share parameters, never hidden states. Concatenating
        # before the final layer would expose each label through its neighbours.
        x = F.embedding(previous, self.word(self.glyphs))
        x = (x+self.direction.to(x.dtype)).flatten(0, 1)
        freq = torch.arange(x.size(1), dtype=torch.float, device=x.device)[:, None, None]*(
            10000.**(-torch.arange(32, device=x.device)/32.))
        sin, cos = freq.sin().to(x.dtype), freq.cos().to(x.dtype)
        for block in self.blocks:
            x = block(x, sin, cos)
        left, right = x.chunk(2)
        q = self.project(torch.cat([left, reverse_valid(right, lengths)], -1))
        return q/math.sqrt(q.size(-1))

    def forward(self, words, lengths, *, choices=None):
        q = self.encode(words, lengths)
        keys = self.out(self.glyphs)+self.adjust
        if choices is None:
            return F.linear(q, keys, self.bias)
        # The device only needs to materialize logits for the acoustic list.
        return (q.unsqueeze(-2)*keys[choices]).sum(-1)+self.bias[choices]
