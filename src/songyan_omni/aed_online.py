"""Use the current W4 attention decoder to find competitors for supervised paired speech."""

import re
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.utils import parametrize

from .aed_transfer import END, PAD, START, reuse_audio
from .ctc_choices import distance
from .data_utils import tokenize_for_mer


def phone_risk(logits, targets, owners, ranks, errors, size, width, contrast):
    """Return one cost per recording with the same EOS and length convention as the phone."""
    cost = F.cross_entropy((logits.float()*.8).flatten(0, 1), targets.flatten(),
                           reduction="none").view_as(targets)
    # There is one EOS target for each start token in the decoder input.
    lengths = (targets != -100).sum(1)
    scores = -cost.sum(1) / ((5 + lengths.float()) / 6).pow(.6)
    slots = owners*width + ranks
    table = scores.new_full((size*width,), -torch.inf).scatter(0, slots, scores).view(size, width)
    edits = scores.new_zeros(size*width).scatter(0, slots, errors).view(size, width)
    posterior = table.softmax(1)
    risk = (posterior * edits).sum(1)
    if not contrast:
        return risk

    # A confident deletion can give the reference almost no posterior mass.
    # Retain a gradient against the worse spellings, even in that case.
    valid = table.isfinite()
    good = valid & edits.eq(0)
    worse = valid & edits.gt(0)
    logits = table.masked_fill(~valid, 0.)
    margin = (2 * edits).clamp_max(.8)
    gaps = logits[:, None, :] - logits[:, :, None] + margin[:, None, :]
    weight = good[:, :, None] * worse[:, None, :] * (posterior.detach()[:, None, :] + .075)
    pairwise = (F.softplus(gaps) * weight * edits[:, None, :]).sum((1, 2))
    return risk + pairwise / weight.sum((1, 2)).clamp_min(.45)


@dataclass(frozen=True)
class OnlineRisk:
    beam: int
    weight: float
    contrast: bool

    @torch.no_grad()
    def search(self, decoder, memory, mask):
        with parametrize.cached(), reuse_audio(decoder):
            return decoder.batch_beam_search(memory.detach(), mask, beam_size=self.beam,
                                             nbest=self.beam, softmax_smoothing=1.25,
                                             length_penalty=.6)

    def score(self, guide, memory, mask, labels):
        """Keep the supplied transcript first, including when it fell outside the beam."""
        def units(ids):
            text = re.sub("<blank>|<sil>", "", guide.tokenizer.detokenize(list(ids)))
            return tokenize_for_mer(text, lang="cmn", yue_semantic_parity=False)

        paths = self.search(guide.decoder, memory, mask)
        targets, owners, ranks, errors = [], [], [], []
        for i, (row, beam) in enumerate(zip(labels.tolist(), paths, strict=True)):
            reference = tuple(t for t in row if t != -100 and t != END)
            gold = units(reference)
            # Multiple segmentations can spell the same word. They remain
            # distinct paths with zero error. An identical path counts once.
            candidates = dict.fromkeys([reference, *(tuple(h["yseq"].tolist()) for h in beam)])
            for rank, ids in enumerate(candidates):
                targets.append(torch.tensor([*ids, END]))
                owners.append(i)
                ranks.append(rank)
                errors.append(min(1.5, distance(gold, units(ids)) / max(3, len(gold))))
        target = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True,
                                                 padding_value=-100).to(labels.device)
        prefix = F.pad(target[:, :-1], (1, 0), value=START).masked_fill(target == -100, PAD)
        owners = labels.new_tensor(owners)
        ranks = labels.new_tensor(ranks)
        logits = guide.predict_paths(memory, mask, prefix, owners)
        risk = phone_risk(logits, target, owners, ranks, logits.new_tensor(errors, dtype=torch.float32),
                          len(labels), self.beam + 1, self.contrast)
        # A microbatch can contain only short utterances while the whole
        # update uses a wider transcript tensor. Its extra targets are ignored.
        reference = logits[ranks == 0, :labels.size(1)].float()
        if reference.size(1) < labels.size(1):
            reference = F.pad(reference, (0, 0, 0, labels.size(1) - reference.size(1)))
        return reference, risk

    def paired_loss(self, risk, costs, labels):
        # A distant microphone may miss a word. Reduce the pressure from a
        # transcript only when neither recording supports it.
        nll = costs.detach().sum(1) / (labels != -100).sum(1)
        support = nll.reshape(-1, 2).amin(1).repeat_interleave(2)
        return self.weight * (risk * (-.4*support).exp()).sum()
