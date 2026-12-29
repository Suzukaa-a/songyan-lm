"""Retain pretrained boundaries when supervising a smaller speech vocabulary."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from .unified_moe import SwiGLUExpert

from .aligned import LANGUAGES, TRANSCRIPT
from .tokenizer import BYTE_OFFSET, PHONETIC_START, EOS_ID, _gpt2_unicode_to_bytes


class PieceRecovery:
    """Split missing pieces in human or independently supplied transcripts.

    Only the earlier tokenizer is needed. No ASR inference or predictions enter
    this conversion. The deployed vocabulary and search are unchanged.
    """

    def __init__(self, source, target, unaffected_weight):
        self.source = source
        self.target = target
        self.unaffected = unaffected_weight
        self.rows = {target.id_to_bytes[i]: i for i in range(BYTE_OFFSET, PHONETIC_START)}
        self.byte_map = _gpt2_unicode_to_bytes()

    @lru_cache(maxsize=160000)
    def split(self, piece):
        raw = bytes(self.byte_map[c] for c in piece)
        if raw in self.rows:
            return [self.rows[raw]], False
        return self.target.encode_bytes(raw), True

    def answer(self, language, text, *, corruption=None):
        answer = LANGUAGES[language] + [TRANSCRIPT]
        body_start = len(answer)
        weights = [self.unaffected] * len(answer)
        previous = False
        for piece in self.source.tokenize(text):
            ids, missing = self.split(piece)
            # The first prediction after a replacement also has an unfamiliar prefix.
            weight = 1. if missing or previous else self.unaffected
            weights.extend([weight] * len(ids))
            answer.extend(ids)
            previous = missing
        answer.append(EOS_ID)
        weights.append(1. if previous else self.unaffected)
        if corruption is not None and len(answer) > body_start + 1:
            self.corrupt_prefix(answer, weights, body_start, corruption)
        return answer, weights

    def corrupt_prefix(self, answer, weights, start, rng):
        # An inserted span is context only. The first real token after it is the
        # target, including EOS when an utterance has already finished.
        cuts = [start]
        for i in range(start, len(answer)-1):
            if i+1 == len(answer)-1 or self.target.id_to_bytes[answer[i+1]][0] & 0xc0 != 0x80:
                cuts.append(i+1)
        end = len(cuts)-1 if rng.random() < .35 else rng.randrange(1, len(cuts))
        begin = rng.randrange(max(0, end-3), end)
        pos = cuts[end]
        span = answer[cuts[begin]:pos]
        # A real repetition belongs to the speaker. Leave it intact.
        if answer[pos:pos+len(span)] == span:
            return
        extra = span * rng.randint(2, 5)
        answer[pos:pos] = extra
        weights[pos:pos] = [0.] * len(extra)
        weights[pos+len(extra)] = 1.


class SpellingAdapter(nn.Module):
    """Repair missing wordpieces at the readout, leaving the attention cache intact."""

    def __init__(self, hidden, width):
        super().__init__()
        self.delta = SwiGLUExpert(hidden, width)
        self.gate = nn.Linear(hidden, 1)
        nn.init.zeros_(self.delta.w_down.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.5)

    def forward(self, h):
        # The final norm has learned gains. Keep the residual on the same scale.
        rms = h.float().square().mean(-1, keepdim=True).clamp_min(1.e-8).sqrt()
        x = (h.float() / rms).to(h.dtype)
        gate = self.gate(x).float()
        residual = self.delta(x).float() * (rms * gate.sigmoid())
        return (h.float() + residual).to(h.dtype), gate.squeeze(-1)


def spelling_loss(logits, labels, weights, gate, valid_rows):
    """Train switch decisions from changes in the independently labelled transcript."""
    body = ((labels >= BYTE_OFFSET) | (labels == EOS_ID)) & (weights > 0)
    scores = logits[body].masked_fill(~valid_rows, -torch.inf)
    cost = F.cross_entropy(scores, labels[body], reduction="none")
    w = weights[body]
    repair = w.eq(1.).float()
    classifier = F.binary_cross_entropy_with_logits(gate[body], repair)
    return (cost*w).sum() / w.sum() + .5 * classifier
