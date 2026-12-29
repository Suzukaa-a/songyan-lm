"""Gradually remove selected residual layers from the student's acoustic encoder."""

from __future__ import annotations

from dataclasses import asdict, replace
import math

import torch
from torch import nn


class EncoderDepth:
    def __init__(self, model, remove):
        self.model = model
        original = model.spec["indices"]
        self.keep = [i for i, index in enumerate(original) if index not in remove]
        taps = model.net.cfg.audio_fusion_layers
        if len(self.keep) + len(remove) != len(original) or not set(taps).issubset(self.keep):
            raise ValueError("Choose distinct, existing encoder layers outside the acoustic taps")
        self.amount = 1.
        self.handles = [layer.register_forward_hook(self._adjust)
                        for i, layer in enumerate(model.encoder.layers) if i not in self.keep]

    def _adjust(self, layer, args, output):
        if self.amount == 0:
            return args[0]
        if self.amount == 1:
            return output
        return torch.lerp(args[0], output, self.amount)

    def set_progress(self, at, duration):
        self.amount = .5 * (1 + math.cos(math.pi * min(1., at / duration)))

    def close(self):
        for hook in self.handles:
            hook.remove()
        self.handles.clear()

    def finish(self):
        """Store exactly the shortened forward pass, including its renumbered fusion taps."""
        if self.amount != 0:
            raise ValueError("Finish removing residuals before producing a compact model")
        self.close()
        model = self.model
        model.encoder.layers = nn.ModuleList([model.encoder.layers[i] for i in self.keep])
        model.spec["indices"] = [model.spec["indices"][i] for i in self.keep]
        taps = tuple(self.keep.index(i) for i in model.net.cfg.audio_fusion_layers)
        model.net.cfg = replace(model.net.cfg, audio_fusion_layers=taps)
        model.spec["decoder"] = asdict(model.net.cfg)

