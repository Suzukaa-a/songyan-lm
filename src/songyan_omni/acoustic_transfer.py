"""Transfer independent ASR features on a physical time grid, with no shared output vocabulary."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .cross_tokenizer import fit_conversion


def frame_pairs(student_lengths, teacher_lengths, offset):
    """Return row, encoder step, subframe and teacher step for each usable 40 ms interval.

    The student subsamples each second separately. Only the first half of its
    thirteenth step has a new teacher frame. Omitting the other half avoids drift.
    """
    device = teacher_lengths.device
    limit = max(student_lengths) * 2
    slots = torch.arange(limit, device=device)
    use = slots % 26 != 25
    slots = slots[use]
    teacher = slots - slots // 26 + offset
    valid = (slots[None] < 2 * torch.as_tensor(student_lengths, device=device)[:, None])
    valid &= (teacher >= 0) & (teacher < teacher_lengths[:, None])
    row, pos = valid.nonzero(as_tuple=True)
    return row, slots[pos] // 2, slots[pos] % 2, teacher[pos]


@torch.no_grad()
def speech_mass(head, features):
    # Blank dominates the native CTC predictions. Retain some silence for endpoint accuracy.
    return torch.cat([1. - head(chunk.to(head.weight.dtype)).float().softmax(-1)[:, 0]
                      for chunk in features.split(512)])


class AcousticTransfer(nn.Module):
    """Training-only student readout into the frozen teacher's native hidden space."""

    def __init__(self, dim, target_dim, offset):
        super().__init__()
        self.maps = nn.ModuleList(nn.Linear(dim, target_dim) for _ in range(2))
        self.offset = offset
        self.register_buffer("center", torch.zeros(target_dim))
        self.register_buffer("scale", torch.ones(()))

    @torch.no_grad()
    def fit(self, students, phases, teachers, penalty):
        self.center.copy_(teachers.float().mean(0))
        self.scale.copy_((teachers.float() - self.center).square().mean().sqrt().clamp_min(1.e-6))
        targets = (teachers.float() - self.center) / self.scale
        for i, layer in enumerate(self.maps):
            keep = phases == i
            weight, bias = fit_conversion(students[keep], targets[keep], penalty)
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)

    def predict(self, students, phases):
        # All acoustic features have the same width. Compute two dense projections
        # and select one so the readout also works on very short recordings.
        return torch.where(phases[:, None] == 0, self.maps[0](students), self.maps[1](students)).float()

    def costs(self, students, phases, teachers):
        pred = self.predict(students, phases)
        target = (teachers.float() - self.center) / self.scale
        return (pred - target).square().mean(-1), F.cosine_similarity(pred, target, dim=-1)

    def forward(self, students, lengths, encoded, head, budget=4096):
        teacher, sizes = encoded
        row, step, phase, native = frame_pairs(lengths, sizes, self.offset)
        # Uniform subsampling bounds the auxiliary memory even for long utterances.
        if len(row) > budget:
            ix = torch.randperm(len(row), device=row.device)[:budget]
            row, step, phase, native = (x[ix] for x in (row, step, phase, native))
        features = teacher[row, native].detach()
        weight = .15 + .85 * speech_mass(head, features)
        weight = weight / weight.sum().clamp_min(1.)
        error, cosine = self.costs(students[row, step], phase, features)
        return (error * weight).sum(), (cosine.detach() * weight).sum()

