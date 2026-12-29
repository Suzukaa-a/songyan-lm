"""Use the transcript to align full and local acoustic contexts at training time."""
import random

import torch
from torch.nn import functional as F

from .acoustic_prompt import block
from .data_utils import tokenize_for_mer


def view_mask(count, frames, splits, radius, device):
    """Only the appended views have restricted attention. Keep the four prompts."""
    pos = torch.arange(frames, device=device)
    points = torch.tensor(splits, device=device)[:, None]
    before = pos[None] < points + 4
    same = before[:, :, None] == before[:, None, :]
    near = (pos[:, None] - pos[None]).abs() <= radius
    prompt = pos < 4
    limited = torch.where((points >= 0)[:, :, None], same, near[None])
    limited |= prompt[None, :, None] | prompt[None, None, :]
    return F.pad(limited, (0, 0, 0, 0, count-len(splits), 0), value=True)


def agreement(graph, original, local, sizes, labels):
    """Score the same legal transcript paths in both views, without pseudo-labels."""
    # Summing geometric means rewards the reference probability in each view
    # and the overlap of their conditional alignment distributions. Do not
    # reapply log_softmax to the mean, as that would undo the agreement term.
    joint = .5*(original.log_softmax(-1, dtype=torch.float32)
                + local.log_softmax(-1, dtype=torch.float32))
    cost = graph.from_log_probs(joint, sizes, labels)
    units = cost.new_tensor([max(3, len(tokenize_for_mer(text))) for text in labels])
    valid = torch.isfinite(cost)
    scaled = torch.where(valid, cost, 0.) / units
    return scaled.log1p().sum()/valid.sum().clamp_min(1), valid.sum()


class ContextViews:
    def __init__(self, encoder, radius=24):
        self.originals = []
        self.splits = []
        self.mask = None
        self.radius = radius
        self.hooks = [block(encoder, i).self_attn.register_forward_pre_hook(
            self.restrict, with_kwargs=True) for i in range(1, 71)]

    def close(self):
        for hook in self.hooks:
            hook.remove()

    def restrict(self, module, inputs, kwargs):
        if not self.originals:
            return
        if self.mask is None:
            x = inputs[0]
            self.mask = view_mask(x.shape[0], x.shape[1], self.splits, self.radius, x.device)
        kwargs["mask_att_chunk_encoder"] = self.mask
        return inputs, kwargs

    def append(self, waves, groups, seed):
        # The extra recordings are duplicates from this very batch. No extra
        # source draws or replay state are needed to resume deterministically.
        rng = random.Random(seed)
        eligible = [i for i, g in enumerate(groups) if g]
        rng.shuffle(eligible)
        eligible.sort(key=lambda i: 0 if len(groups[i]) == 2 else 1 if groups[i][0]["is_csw"] else 2)
        self.originals = eligible[:max(1, len(groups)//5)]
        self.mask = None
        self.splits = []
        for i in self.originals:
            group = groups[i]
            if len(group) == 2:
                # Estimate the center of the generated pause from the uncut source
                # durations and the actual total length. LFR uses 960 samples per step.
                delta = 16000*(group[0]["duration"]-group[1]["duration"])
                self.splits.append(round((len(waves[i])+delta)/1920))
            else:
                # There is no known switch time in a real utterance. Use a moving
                # window without cutting the waveform or its transcription.
                self.splits.append(-1)
        return waves + [waves[i] for i in self.originals]

    def loss(self, graph, z, sizes, texts):
        idx = self.originals
        if not idx:
            return z.new_zeros(()), z.new_zeros(())
        return agreement(graph, z[idx], z[-len(idx):], [sizes[i] for i in idx], [texts[i] for i in idx])
