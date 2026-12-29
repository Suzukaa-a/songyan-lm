"""Train with a second English CTC alphabet without adding an inference head."""

import re

import torch
from torch import nn
from torch.nn import functional as F

from .data_utils import compute_normalized_mer


def aligned_states(hidden, lengths, teacher_lengths):
    """Interpolate on real time only, excluding the padding of both encoders."""
    # SenseVoice stacks every sixth 10 ms frame. The teacher subsamples by eight.
    # Match the physical clocks rather than stretching short items to the batch length.
    steps = torch.arange(max(teacher_lengths), device=hidden.device)
    at = steps.float() * (8/6)
    last = torch.as_tensor(lengths, device=hidden.device).unsqueeze(1)-1
    left = torch.minimum(at.long(), last)
    right = torch.minimum(left+1, last)
    batch = torch.arange(len(lengths), device=hidden.device).unsqueeze(1)
    states = torch.lerp(hidden[batch, left], hidden[batch, right], at.frac()[None, :, None])
    valid = steps < torch.as_tensor(teacher_lengths, device=hidden.device).unsqueeze(1)
    return states.masked_fill(~valid[..., None], 0.), valid


def pooled_posteriors(probs, valid):
    """A pair of 80 ms frames may contain a spike at either position."""
    mask = valid.unsqueeze(-1)
    if probs.size(1) % 2:
        probs = F.pad(probs, (0, 0, 0, 1))
        mask = F.pad(mask, (0, 0, 0, 1))
    counts = mask.unflatten(1, (-1, 2)).sum(2)
    total = (probs*mask).unflatten(1, (-1, 2)).sum(2)
    return total / counts.clamp_min(1), counts.squeeze(-1) > 0


def posterior_loss(student, teacher, valid, reliability):
    """Keep a little silence supervision without allowing blanks to dominate."""
    target, keep = pooled_posteriors(teacher.detach().float().softmax(-1), valid)
    output, _ = pooled_posteriors(student.float().softmax(-1), valid)
    kl = F.kl_div(output.clamp_min(1.e-20).log(), target, reduction="none").sum(-1)
    weights = keep*(1. - .92*target[..., -1])
    per_recording = (kl*weights).sum(-1)/weights.sum(-1).clamp_min(1.e-8)
    return (per_recording*reliability).mean()


def english_only(records, text, language):
    return bool(records and language == "en" and re.search("[a-zA-Z]", text)
                and not re.search("[\u3400-\u9fff]", text)
                and all(not r.get("is_csw") and r.get("lang") == "en" and "span" not in r for r in records))


class EnglishTransfer:
    """Only the disposable student readout and its optimizer are saved with the update."""

    def __init__(self, encoder, updates, bundle, depth=55):
        from .acoustic_prompt import block

        self.teacher, self.prep, self.pieces = bundle
        self.teacher.requires_grad_(False)
        if self.teacher.config.pad_token_id != len(self.pieces):
            raise ValueError("English reference must put its blank after the acoustic vocabulary")
        width = updates.spec["width"]
        with torch.random.fork_rng(devices=[]):
            head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(self.pieces)+1))
        self.head = updates.english = head.to(next(updates.parameters()).device)
        updates.spec["english"] = dict(depth=depth, symbols=len(self.pieces)+1)
        self.handle = block(encoder, depth).register_forward_hook(self.capture)
        self.states = None
        self.used = self.selected = self.total = 0

    def capture(self, _module, _inputs, result):
        self.states = result[0][:, 4:]

    @torch.no_grad()
    def reference(self, waves, texts):
        inputs = self.prep(waves, sampling_rate=16000, padding=True, return_attention_mask=True,
                           return_tensors="pt").to(self.teacher.device)
        output = self.teacher.encoder(**inputs, output_attention_mask=True)
        logits = self.teacher.ctc_head(output.last_hidden_state)
        sizes = output.attention_mask.sum(-1).tolist()
        tokens = logits.argmax(-1).cpu()
        trust = []
        for row, length, text in zip(tokens, sizes, texts, strict=True):
            pieces = [self.pieces[i] for i in row[:length].unique_consecutive().tolist() if i < len(self.pieces)]
            hyp = "".join(pieces).replace("▁", " ").strip()
            error = compute_normalized_mer(text, hyp, lang="en")
            # Do not reward a teacher for contradicting a published transcript.
            trust.append(max(0., 1.-error/.30))
        self.used += sum(v > 0 for v in trust)
        return logits[:, :max(sizes)], sizes, logits.new_tensor(trust)

    def loss(self, waves, sizes, texts, languages, records, strength):
        states, self.states = self.states, None
        ids = [i for i, (t, lang, group) in enumerate(zip(texts, languages, records, strict=True))
               if english_only(group, t, lang)]
        self.total += len(texts)
        self.selected += len(ids)
        if not ids:
            return states.new_zeros(())
        logits, lengths, trust = self.reference([waves[i] for i in ids], [texts[i] for i in ids])
        hidden = states[ids].float()
        hidden = hidden.detach().lerp(hidden, strength)
        hidden, valid = aligned_states(hidden, [sizes[i] for i in ids], lengths)
        return posterior_loss(self.head(hidden), logits, valid, trust)

    def close(self):
        self.handle.remove()
        self.states = None

