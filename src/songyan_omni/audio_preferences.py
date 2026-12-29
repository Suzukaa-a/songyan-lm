"""Teach the keyboard MoE to compare pronunciations using acoustic peak features."""

from contextlib import ExitStack

import torch
from torch import nn
from torch.nn import functional as F

from .attention_adaptation import LowRank
from .tokenizer import BOS_ID
from .unified_moe import compute_ratio_gated_distill_loss


class AudioPreference(nn.Module):
    """A parallel, causal second pass over a first-pass speech transcript."""

    def __init__(self, net, rank=16, bottleneck=256):
        super().__init__()
        dim = net.cfg.d_model
        self.spec = dict(dim=dim, layers=len(net.layers), vocab=net.cfg.vocab_size,
                         rank=rank, bottleneck=bottleneck, taps=[50,70], mode="speech_prefix")
        self.sound = nn.Sequential(nn.Linear(1024,bottleneck), nn.SiLU(), nn.Linear(bottleneck,dim))
        self.register_buffer("rms", net.embed_tokens.weight.detach().float().square().mean().sqrt())
        self.paths = [f"layers.{i}.attn.{part}_proj" for i in range(len(net.layers))
                      for part in ("q","k","v","o")]
        self.updates = nn.ModuleList(LowRank(net.get_submodule(k),rank,False) for k in self.paths)
        self.lexical = nn.Linear(dim,dim,bias=False)
        nn.init.zeros_(self.lexical.weight)
        self.strength = nn.Parameter(torch.ones(()))

    def forward(self, net, words, slots, features, choices, gaps):
        # The input word at position i is the preceding CTC spelling. A shift
        # prevents the student from learning to copy the symbol under review.
        context = F.pad(words[:, :-1], (1,0), value=BOS_ID)
        h = net.embed_tokens(context)
        audio = self.sound(features.float()/16.)
        audio = F.layer_norm(audio.float(), (h.shape[-1],))*self.rms
        flat = h.flatten(0,1).index_add(0, slots, audio.to(h.dtype))
        with ExitStack() as stack:
            for path, update in zip(self.paths, self.updates, strict=True):
                stack.enter_context(net.get_submodule(path).register_forward_hook(update.add))
            # Right padding cannot change earlier states in a causal decoder.
            hidden = net(inputs_embeds=flat.view_as(h), return_logits=False)["hidden"]
        lexical = self.lexical(hidden.flatten(0,1)[slots]).float()
        scores = (lexical[:,None]*net.embed_tokens(choices).float()).sum(-1)
        # Start from the original acoustic margins. Even on an unfamiliar word
        # the student cannot invent a spelling absent from the acoustic list.
        combined = scores - scores[:, :1] - self.strength.clamp(.25, 2.)*gaps.float()
        return combined.masked_fill(choices.eq(0), -1.e4)


def loss_and_counts(scores, teacher, labels, temperature, soft):
    # Missing teacher scores can arise from gaps in the teacher's alphabet.
    # Preserve human supervision on those slots without fitting a flat posterior.
    present = teacher.amax(1) > -64
    known = labels != -100
    guided = present & known
    targets = torch.where(present, labels, -100)
    loss, ce, kl, trust = compute_ratio_gated_distill_loss(
        scores, teacher, targets, temperature=temperature, kl_max_weight=soft, kl_min_ratio=0.)
    hard = F.cross_entropy(scores, labels.masked_fill(present, -100), reduction="sum")
    total = (loss*guided.sum() + hard)/known.sum().clamp_min(1)
    with torch.no_grad():
        guess = scores.argmax(1)
        wrong = labels > 0
        fixed = (wrong & guess.eq(labels)).sum()
        broken = (labels.eq(0) & guess.ne(0)).sum()
        stats = torch.stack((total.detach(), ce, kl, trust, wrong.sum(), fixed, broken, known.sum()))
    return total, stats
