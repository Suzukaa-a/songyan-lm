"""Condition a shared adaptation on the start of text, preserving speech prefill."""

from __future__ import annotations

from functools import partial
import torch
from torch import nn

from .tokenizer import BYTE_OFFSET, EOS_ID, IME_CTX_ID, IME_HZ_ID, PHONETIC_START, RESERVED_START
from .unified_moe import SwiGLUExpert


class ResponseBranch(nn.Module):
    """Add SwiGLU channels in parallel to the frozen MLP for text positions only."""

    def __init__(self, decoder, width):
        super().__init__()
        self.layers = nn.ModuleList()
        self.positions = True
        for i, layer in enumerate(decoder.layers):
            branch = SwiGLUExpert(decoder.config.hidden_size, width)
            nn.init.zeros_(branch.w_down.weight)
            self.layers.append(branch)
            layer.mlp.register_forward_hook(partial(self._combine, i))

    def _combine(self, index, module, inputs, output):
        positions = self.positions
        if positions is False:
            return output
        branch = self.layers[index]
        x = inputs[0]
        if positions is True:
            return output + branch(x)
        h = x.flatten(0, 1).index_select(0, positions)
        delta = branch(h)
        return output.flatten(0, 1).index_add(0, positions, delta.to(output.dtype)).view_as(output)

    def supervise(self, positions, speech_labels):
        if speech_labels is None:
            self.positions = True
        else:
            # The input that predicts the first text piece is the transcript marker.
            self.positions = positions[(speech_labels >= BYTE_OFFSET) | (speech_labels == EOS_ID)]

    def decode(self, speech, step, cantonese):
        if not speech or step >= 3:
            self.positions = True
        elif step < 2:
            self.positions = False
        else:
            # " Cantonese" takes one more token than " Chinese" and " English".
            self.positions = (~cantonese).nonzero().flatten()


def freeze_speech_rows(grad):
    """Only IME-specific inputs may change in the tied table."""
    grad[0].zero_()
    grad[EOS_ID:IME_CTX_ID].zero_()
    grad[IME_HZ_ID+1:30].zero_()
    grad[BYTE_OFFSET:PHONETIC_START].zero_()
    grad[RESERVED_START:].zero_()

