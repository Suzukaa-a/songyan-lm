"""Residual CTC correction with the same causal MoE used for the keyboard.

The acoustic initialization uses SenseVoiceSmall by the FunASR team at Alibaba.
See https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .acoustic_alignment import frame_language_loss, pronunciation_posterior
from .acoustic_vocabulary import collapse_path, readout_rows, source_pieces, unalignable
from .ctc_equivalence import EquivalentCTC, transcript
from .ctc_choices import minimum_edit_loss
from .language_routing import token_languages
from .prompt_router import PromptRouter, route_label
from .tokenizer import CTC_BLANK_ID


class SenseVoiceFeatures:
    """Use the released encoder with its four fixed query vectors and a shared text inventory."""

    def __init__(self, path, tok, device, *, equivalent=False, language="auto", itn=True):
        from sentencepiece import SentencePieceProcessor
        from .acoustic_ctc import AcousticCTC

        original = AcousticCTC(path, device)
        model = original.model
        self.device = device
        self.frontend = original.frontend
        self.encoder = model.encoder.eval().requires_grad_(False)
        style = "withitn" if itn else "woitn"
        self.query = model.embed(torch.tensor([model.lid_dict[language], 1, 2,
                                              model.textnorm_dict[style]], device=device)).detach()
        bank = [model.lid_dict[k] for k in ("auto", "zh", "en", "yue")]
        self.prompts = model.embed(torch.tensor(bank, device=device)).detach()
        self.sp = SentencePieceProcessor(model_file=str(Path(path) / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
        pieces = source_pieces([self.sp.id_to_piece(i) for i in range(self.sp.vocab_size())])
        pairs = readout_rows(tok, pieces)
        source, self.destination = zip(*pairs)
        self.labels = {src: i for i, src in enumerate(source) if i}
        self.pieces = [pieces[i].decode() for i in source]
        self.ids = torch.tensor([CTC_BLANK_ID, *self.destination[1:]], device=device)
        self.languages = token_languages(tok, device)[self.ids]
        self.equivalent = None
        if equivalent:
            self.equivalent = EquivalentCTC(self.pieces, device)
            self.languages = self.languages[self.equivalent.leaders]
        self.tokenizer = tok
        readout = model.ctc.ctc_lo
        ix = torch.tensor(source, device=device)
        self.weight = readout.weight.detach().index_select(0, ix)
        self.bias = readout.bias.detach().index_select(0, ix) if readout.bias is not None else None

    def encode(self, waves, router=None, *, detach_prompt=False, language_ids=None):
        from torch.nn.utils.rnn import pad_sequence

        audio = pad_sequence([torch.as_tensor(w) for w in waves], batch_first=True)
        h, lengths = self.frontend(audio, torch.tensor(list(map(len, waves))))
        query = self.query.unsqueeze(0).expand(len(waves), -1, -1)
        h, lengths = h.to(self.device), lengths.to(self.device)
        choice = None
        if language_ids is not None:
            query = torch.cat([self.prompts[language_ids, None], query[:, 1:]], dim=1)
        elif router is not None:
            choice = router(h, lengths)
            prompt = choice.softmax(-1) @ self.prompts
            if detach_prompt:
                prompt = prompt.detach()
            query = torch.cat([prompt[:, None], query[:, 1:]], dim=1)
        x = torch.cat([query, h], dim=1)
        hidden, lengths = self.encoder(x, lengths + 4)[:2]
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        return hidden[:, 4:], hidden[:, :4], (lengths-4).tolist(), choice

    def logits(self, states):
        return F.linear(states, self.weight, self.bias)

    def targets(self, texts, lengths):
        items, keep = [], []
        for i, (text, frames) in enumerate(zip(texts, lengths, strict=True)):
            ids = self.sp.encode(transcript(text) if self.equivalent else text, out_type=int)
            if self.equivalent:
                if any(t not in self.labels for t in ids):
                    continue
                seq = self.equivalent.targets(self.labels[t] for t in ids)
                if (text and not seq) or len(seq) + sum(x == y for x, y in zip(seq, seq[1:])) > frames:
                    continue
            else:
                if unalignable(ids, self.labels, frames):
                    continue
                seq = [self.labels[t] for t in ids]
            items.append(seq)
            keep.append(i)
        return items, keep

    def decode(self, logits, lengths):
        paths = logits.argmax(-1).tolist()
        return [self.tokenizer.decode(collapse_path(row[:length], self.destination)).strip()
                for row, length in zip(paths, lengths, strict=True)]


def frame_targets(logits, sizes, sequences, lookup, languages, occupancy=None):
    """Infer when to supervise each language from human transcripts, never from a greedy path."""
    if not any(sequences):
        return logits.new_zeros((*logits.shape[:2], 3))
    posterior, gather, _ = occupancy if occupancy is not None else pronunciation_posterior(logits, sizes, sequences)
    groups = lookup[gather]
    cantonese = torch.tensor([lang in ("jp", "yue") for lang in languages], device=groups.device)
    groups = torch.where((groups == 0) & cantonese[:, None], 2, groups)
    vote = F.one_hot(groups.clamp_min(0), 3).float() * (groups >= 0).unsqueeze(-1)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        return posterior @ vote


class SpeechRefiner(nn.Module):
    """A time-synchronous residual. At initialization it leaves every acoustic logit intact."""

    def __init__(self, width, acoustic=512, rank=96, experts=3, use_keyboard=True, prompt=False, shortlist=False):
        super().__init__()
        self.spec = dict(width=width, acoustic=acoustic, rank=rank, experts=experts,
                         use_keyboard=use_keyboard, prompt=prompt, shortlist=shortlist)
        self.norm = nn.LayerNorm(acoustic)
        self.project = nn.Linear(acoustic, width, bias=False)
        self.language = nn.Linear(acoustic + width, experts)
        self.up = nn.Linear(acoustic + width, experts*rank, bias=False)
        self.down = nn.Linear(experts*rank, acoustic, bias=False)
        nn.init.zeros_(self.down.weight)
        self.voice = nn.Sequential(nn.LayerNorm(3*acoustic), nn.Linear(3*acoustic, 96),
                                   nn.SiLU(), nn.Linear(96, 1))
        self.prompt = PromptRouter() if prompt else None

    def forward(self, keyboard, frames, queries, lengths, token_ids, raw, *, intervention=None):
        t = torch.arange(frames.size(1), device=frames.device)
        sizes = torch.as_tensor(lengths, device=frames.device)
        mask = t[None] < sizes[:, None]
        mean = (frames * mask.unsqueeze(-1)).sum(1) / sizes[:, None]
        voiced = self.voice(torch.cat((queries[:, 0], queries[:, 2], mean), -1)).squeeze(-1)
        acoustic = self.norm(frames)
        x = .15 * self.project(acoustic)
        if self.spec["use_keyboard"]:
            scores, ids = raw.topk(4, -1)
            mass = scores.float().softmax(-1)
            words = keyboard.embed(token_ids[ids])
            x = x + (words * mass.to(words.dtype).unsqueeze(-1)).sum(-2)
            # Padded frames are all on the right. Causal attention cannot read them from a live position.
            out = keyboard.net(inputs_embeds=x, valid=mask, return_logits=False)
            h, load = out["hidden"], out["aux_loss"]
        else:
            h, load = x, x.new_zeros(())
        z = torch.cat((acoustic, h), -1)
        lang = self.language(z)
        prob = lang.float().softmax(-1)
        if intervention == "uniform":
            prob = torch.full_like(prob, 1./prob.size(-1))
        if intervention == "swap":
            prob = prob[:, :, [1, 0, 2]]
        expert = F.silu(self.up(z)).unflatten(-1, (self.spec["experts"], -1))
        delta = self.down((expert * prob.to(expert.dtype).unsqueeze(-1)).flatten(-2))
        return frames + delta, voiced, lang, load


def correction_loss(logits, sequences, sizes, equivalent=None, *, robust=False):
    if equivalent:
        # Synthetic non-speech must emit true blank even when punctuation is optional for speech.
        silence = [i for i, s in enumerate(sequences) if not s]
        if silence:
            quiet = logits[silence].log_softmax(-1)[:, :, 0]
            mask = torch.arange(quiet.size(1), device=quiet.device)[None] < torch.tensor(
                [sizes[i] for i in silence], device=quiet.device)[:, None]
            strict = -(quiet * mask).sum(-1)
        logits = equivalent.merge(logits)
    logp = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1).contiguous()
    targets = torch.tensor([t for seq in sequences for t in seq], device=logp.device, dtype=torch.long)
    lengths = list(map(len, sequences))
    loss = F.ctc_loss(logp, targets, sizes, lengths, blank=0, reduction="none")
    if equivalent and silence:
        loss = loss.index_copy(0, torch.tensor(silence, device=loss.device), strict)
    per_label = loss / torch.tensor(lengths, device=logp.device).clamp_min(4)
    # A single spelling with no plausible acoustic alignment can dominate a short recording.
    return per_label.log1p().mean() if robust else per_label.mean()


def loss_terms(speech, refiner, keyboard, waves, texts, languages, *, detach_prompt=False, teacher=None):
    frames, queries, lengths, choice = speech.encode(waves, refiner.prompt, detach_prompt=detach_prompt)
    prompt_loss = frames.new_zeros(())
    if choice is not None:
        classes = [route_label(s, lang) for s, lang in zip(texts, languages, strict=True)]
        prompt_loss = F.cross_entropy(choice, torch.tensor(classes, device=frames.device))
    sequences, keep = speech.targets(texts, lengths)
    skipped = len(texts)-len(keep)
    if len(keep) != len(texts):
        frames, queries = frames[keep], queries[keep]
        lengths = [lengths[i] for i in keep]
        languages = [languages[i] for i in keep]
        waves = [waves[i] for i in keep]
        texts = [texts[i] for i in keep]
    raw = speech.logits(frames.detach())
    with torch.autocast(device_type=frames.device.type, dtype=torch.bfloat16):
        adjusted, voice, languages_out, balance = refiner(keyboard, frames, queries, lengths, speech.ids, raw)
    label = torch.tensor([bool(seq) for seq in sequences], device=frames.device, dtype=torch.float32)
    vad = F.binary_cross_entropy_with_logits(voice.float(), label)
    routing = kd = trust = vad.new_zeros(())
    if languages_out.size(-1) == 3 or teacher:
        aligned = speech.equivalent.merge(raw) if speech.equivalent else raw
        occupancy = pronunciation_posterior(aligned, lengths, sequences) if any(sequences) else None
        if languages_out.size(-1) == 3:
            weights = frame_targets(aligned, lengths, sequences, speech.languages, languages, occupancy)
            routing = frame_language_loss(languages_out, weights)
        if teacher and occupancy is not None:
            kd, trust = teacher.loss(speech, adjusted, occupancy, waves, texts, sequences)
        del aligned
    if refiner.spec["shortlist"]:
        ctc = minimum_edit_loss(raw, speech.logits(adjusted), speech.pieces, texts, lengths)
    else:
        del raw
        logits = speech.logits(adjusted)
        ctc = correction_loss(logits, sequences, lengths, speech.equivalent)
    return ctc, vad, routing, balance, prompt_loss, kd, trust, skipped


def vary_negative(wave, rng):
    """Mix colored, pulsed and harmonic interference into synthetic non-speech training clips."""
    n = len(wave)
    choice = rng.integers(5)
    if choice == 0:
        return wave
    t = np.arange(n, dtype=np.float32) / 16000
    if choice == 1:
        noise = np.cumsum(rng.standard_normal(n, dtype=np.float32))
        noise -= noise.mean()
    elif choice == 2:
        white = rng.standard_normal(n, dtype=np.float32)
        noise = np.convolve(white, np.hanning(int(rng.integers(4, 80))).astype(np.float32), mode="same")
    elif choice == 3:
        noise = rng.standard_normal(n, dtype=np.float32) * np.exp(-rng.uniform(25, 95)*(t % rng.uniform(.08, .7)))
    else:
        freq = rng.uniform(70., 1100.)
        noise = sum(np.sin(2*np.pi*(k+1)*freq*t + rng.random())/(k+1) for k in range(4))
        noise *= .5 + .5*np.sin(2*np.pi*rng.uniform(.1, 5.)*t)
    scale = 10.**rng.uniform(-4., -1.) / max(float(noise.std()), 1.e-6)
    return (noise * scale).astype(np.float32)
