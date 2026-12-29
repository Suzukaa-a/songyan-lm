"""Prefix-conditioned CTC using the detachable audio encoder and the production keyboard MoE."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .ctc_equivalence import EquivalentCTC, spelling, spoken_word_starts, transcript
from .frame_route import reweight
from .prefix_ctc import edge_scores, prefix_loss
from .tokenizer import BOS_ID


def emitted_prefix(path, sizes):
    """Return the collapsed history and its length *before* each frame."""
    live = torch.arange(path.shape[1], device=path.device)[None] < sizes[:, None]
    emit = live & (path != 0) & (path != F.pad(path[:, :-1], (1, 0)))
    before = emit.long().cumsum(1) - emit.long()
    row, t = emit.nonzero(as_tuple=True)
    prefix = path.new_zeros((len(path), 1 + int(emit.sum(1).max())))
    prefix[row, before[row, t] + 1] = path[row, t]
    return prefix, before


def greedy_path(frames, sizes, classes, predict):
    """Parallel evaluation of the same recurrence as one frame at a time.

    The first changed frame is final on each pass because it uses only earlier
    frames. Reevaluate just the utterances whose histories changed.
    """
    path = frames.argmax(-1)
    rows = torch.arange(len(frames), device=path.device)
    rounds = 0
    positions = torch.arange(frames.size(1), device=frames.device)[None]
    confirmed = torch.zeros_like(sizes)
    while len(rows):
        wave = frames[rows]
        current = path[rows]
        history = classes[current]
        prefix, before = emitted_prefix(history, sizes[rows])
        delta = predict(prefix).index_select(-1, classes)
        batch = torch.arange(len(rows), device=rows.device)[:, None]
        next_path = (wave + delta[batch, before]).argmax(-1)
        # GEMM tiling can change a near tie when a shorter prefix reduces the batch
        # width. A causal decoder never revises frames it has already consumed.
        pending = (positions >= confirmed[rows, None]) & (positions < sizes[rows, None])
        next_path = torch.where(pending, next_path, current)
        different = classes[next_path] != history
        first = torch.where(different, positions, sizes[rows, None]).amin(1)
        path[rows] = next_path
        confirmed[rows] = first + 1
        rows = rows[first + 1 < sizes[rows]]
        rounds += 1
    return path, rounds


class PrefixJoiner(nn.Module):
    """Compute one acoustic update per frame and one lexical update per emitted symbol."""

    def __init__(self, channels, width, rank):
        super().__init__()
        self.history_norm = nn.LayerNorm(width)
        self.previous_norm = nn.LayerNorm(width)
        self.hist = nn.Sequential(nn.Linear(2*width, rank), nn.SiLU(), nn.Linear(rank, channels, bias=False))
        self.native_gain = nn.Parameter(torch.zeros(()))
        # Mixing multiple acoustic depths permits new spellings without changing the pretrained tower.
        self.sound = nn.Sequential(nn.LayerNorm(3*512), nn.Linear(3*512, rank), nn.SiLU(),
                                   nn.Linear(rank, 512, bias=False))
        nn.init.zeros_(self.hist[-1].weight)
        nn.init.zeros_(self.sound[-1].weight)

    def lexical(self, state, previous, keys):
        x = torch.cat((self.history_norm(state), self.previous_norm(previous)), -1)
        native = F.linear(state, keys)
        y = self.hist(x).float() + self.native_gain * native.float()
        # Center against blank and bound only the change, not the acoustic margin.
        return 8. * torch.tanh((y - y[..., :1]) / 8.)

    def acoustic(self, taps, hidden, weights):
        x = torch.cat((taps[32], taps[50], hidden), -1)
        correction = F.linear(self.sound(x), weights)
        return 8. * torch.tanh(correction.float() / 8.)


class SpeechSequence:
    def __init__(self, draft, rank):
        self.draft = draft
        self.s = draft.speech
        self.keyboard = draft.keyboard
        self.device = self.s.device
        eq = self.s.equivalent = EquivalentCTC(self.s.pieces, self.device)
        self.classes = torch.tensor([eq.classes[i] for i in range(len(self.s.pieces))], device=self.device)
        # Normalize script and case for prefix feedback, keeping the original frame surface for display.
        canonical = {name: i for i, name in enumerate(self.s.pieces) if spelling(name) == name}
        source = [canonical.get(spelling(self.s.pieces[i]), i) for i in eq.leaders.tolist()]
        self.tokens = self.s.ids[source]
        self.keys = self.keyboard.embed.weight[self.tokens].detach()
        self.joiner = PrefixJoiner(len(source), self.keys.size(1), rank).to(self.device)
        self.spec = dict(encoder_window_mode="full", encoder_lora_active=False, speech_text_ffn_dim=0,
                         rank=rank, keyboard=self.keyboard.spec["decoder"], classes=len(source),
                         acoustic_rows=len(self.s.pieces), route=self.draft.route.spec,
                         trainable=sum(p.numel() for p in self.joiner.parameters()))

    def history(self, prefix):
        with torch.no_grad():
            ids = self.tokens[prefix]
            ids[:, 0] = BOS_ID
            previous = self.keyboard.embed(ids)
            mask = prefix != 0
            mask[:, 0] = True
            states = self.keyboard.net(input_ids=ids, valid=mask, return_logits=False)["hidden"]
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.joiner.lexical(states.float(), previous.float(), self.keys.float())

    def audio(self, waves, *, sound=True):
        with torch.no_grad():
            hidden, queries, sizes, _ = self.s.encode(waves)
            taps = self.draft.taps.states
            lang = self.draft.route(taps, sizes)
            raw = reweight(self.s.logits(hidden), self.s.languages, lang)
        if sound:
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                raw = raw + self.joiner.acoustic(taps, hidden, self.s.weight)
        return raw, sizes, hidden, queries

    def loss(self, waves, texts):
        frames, sizes, _, _ = self.audio(waves)
        seq, keep = self.s.targets([spoken_word_starts(transcript(t)) for t in texts], sizes)
        if not keep:
            return None
        lengths = list(map(len, seq))
        time = [sizes[i] for i in keep]
        width = max(lengths)
        labels = torch.tensor([p + [0]*(width-len(p)) for p in seq], device=frames.device, dtype=torch.long)
        hist = self.history(F.pad(labels, (1, 0)))
        acoustic = self.s.equivalent.merge(frames[keep])
        edges = edge_scores(acoustic, hist, labels)
        nll = prefix_loss(edges, labels, time, lengths)
        words = torch.as_tensor(lengths, device=nll.device).clamp_min(1)
        # Large transcript discrepancies must not dominate short and well-aligned recordings.
        weight = (2.5 * words / nll.detach().clamp_min(.01)).clamp_max(1.)
        loss = (nll * weight).sum() / (words * weight).sum()
        return loss, nll.detach().sum(), sum(lengths), len(keep)

    @torch.no_grad()
    def recognize(self, waves, *, sound=True, context=True, verify=False):
        frames, sizes, hidden, queries = self.audio(waves, sound=sound)
        if context:
            times = torch.as_tensor(sizes, device=frames.device)
            path, rounds = greedy_path(frames, times, self.classes, self.history)
        else:
            path, rounds = frames.argmax(-1), 0
        if verify:
            base = reweight(self.s.logits(hidden), self.s.languages,
                            self.draft.route(self.draft.taps.states, sizes))
            if not torch.equal(path, base.argmax(-1)):
                raise RuntimeError("Neutral joiner changed the acoustic path")
        from .acoustic_vocabulary import collapse_path
        results = [self.s.tokenizer.decode(collapse_path(p[:n], self.s.destination)).strip()
                   for p, n in zip(path.tolist(), sizes, strict=True)]
        return results, rounds, (hidden, queries, sizes)

