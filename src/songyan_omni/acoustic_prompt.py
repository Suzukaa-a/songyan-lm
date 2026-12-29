"""Apply a language cue after the acoustic trunk has evidence for the spoken language."""

import torch
from torch import nn


def block(encoder, depth):
    return [*encoder.encoders0, *encoder.encoders, *encoder.tp_encoders][depth-1]


def statistics(states, mask):
    live = mask[:, :, 4:].float()
    mean = (live @ states[:, 4:].float()) / live.sum(2, keepdim=True)
    return torch.cat((states[:, :4].float(), mean), 1)


class DelayedPrompt(nn.Module):
    def __init__(self, depth, probe, shifts):
        super().__init__()
        self.depth = depth
        self.register_buffer("probe", probe)
        self.shifts = nn.Parameter(shifts)

    def predict(self, observed):
        pair = observed[:, (0, 4)].flatten(1)
        return (pair @ self.probe[:-1] + self.probe[-1]).argmax(-1)

    def transform(self, states, mask, force=None):
        observed = statistics(states, mask)
        choices = self.predict(observed)
        offset = self.shifts[choices if force is None else torch.full_like(choices, force)].to(states)
        shifted = torch.cat((states[:, :4]+offset[:, :4], states[:, 4:]+offset[:, 4:]), 1)
        return shifted, choices

    def attach(self, encoder):
        def apply(module, inputs, outputs):
            adjusted, _ = self.transform(*outputs[:2])
            return (adjusted, *outputs[1:])

        return block(encoder, self.depth).register_forward_hook(apply)

    @classmethod
    def load(cls, path, device):
        return cls(**torch.load(path, map_location=device, weights_only=True))



def dominant_language(observed, probe, margin=.2):
    """The ridge readout is trained on mixed, Mandarin, English and Cantonese clips.

    The automatic prompt already handles English. Revisit only unambiguous
    Mandarin and Cantonese, leaving both alphabets available in every pass.
    """
    pair = observed[:, (0, 4)].flatten(1)
    values, labels = (pair @ probe[:-1] + probe[-1]).topk(2)
    best = labels[:, 0]
    use = ((best == 1) | (best == 3)) & (values[:, 0] - values[:, 1] >= margin)
    return torch.where(use, best, 0)
