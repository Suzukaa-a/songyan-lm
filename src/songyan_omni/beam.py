"""Decode competing phrases from keys or speech with a shared sparse decoder."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .aligned import AlignedModel
from .greedy import CachedGreedy
from .tokenizer import EOS_ID


@torch.inference_mode()
def beam_search(model, prompts, *, memory=None, beam=4, max_new=512, length_power=.6):
    aligned = isinstance(model, AlignedModel)
    if aligned and memory is not None:
        raise ValueError("Pass raw keyboard prompts for the aligned keyboard decoder")
    if aligned and model.response is not None:
        model.response.decode(False, 0, None)
    device = model.embed.weight.device
    width = max(map(len, prompts))
    inputs = torch.tensor([[0] * (width-len(p)) + p for p in prompts], device=device)
    mask = inputs.ne(0)
    return _search(model, inputs, mask, memory, beam, max_new, length_power)


@torch.inference_mode()
def mandarin_beam(model, audio, lengths, *, beam=4, max_new=382, length_power=.6, return_units=False):
    """Generate competing transcripts after the Mandarin branch has accepted the audio."""
    from .aligned import TRANSCRIPT, LANG_CMN_ID

    x, mask = model.audio_inputs(audio, lengths, [""]*len(lengths))
    control = mask.new_tensor([[LANG_CMN_ID, TRANSCRIPT]]).expand(len(lengths), -1)
    prefix = torch.cat((x, model.embed(control)), dim=1)
    mask = F.pad(mask.bool(), (0, 2), value=True)
    return _search(model, prefix, mask, None, beam, max_new, length_power, speech=True, return_units=return_units)


def _search(model, inputs, mask, memory, beam, max_new, length_power, *, speech=False, return_units=False):
    aligned = speech or isinstance(model, AlignedModel)
    n = mask.shape[0]
    device = mask.device
    cache = None
    history = torch.empty((n, 0), dtype=torch.long, device=device)
    scores = torch.zeros(n, device=device)
    lengths = torch.zeros(n, device=device, dtype=torch.long)
    done = torch.zeros(n, device=device, dtype=torch.bool)
    for step in range(max_new):
        if aligned:
            positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -inputs.shape[1]:]
            feed = {"inputs_embeds": inputs} if speech and step == 0 else {"input_ids": inputs}
            state = model.decoder(**feed, attention_mask=mask, position_ids=positions,
                                  past_key_values=cache, use_cache=True)
            last = state.last_hidden_state[:, -1]
            logits = (model.logits(last) if speech else F.linear(last, model.embed.weight)).float()
        else:
            state = model.net(inputs, key_mask=mask, kv_caches=cache, audio_memory=memory, return_logits=False)
            logits = model.logits(state["hidden"][:, -1])
        logits.masked_fill_(~model.text_rows, -torch.inf)
        values, ids = logits.log_softmax(-1).topk(beam, dim=-1)
        values.masked_fill_(done[:, None], -torch.inf)
        values[:, 0].masked_fill_(done, 0.)
        ids.masked_fill_(done[:, None], EOS_ID)
        # A finished path can survive successive steps without accumulating extra length or probability.
        next_lengths = lengths + (~done).long()
        sums = values + scores[:, None]
        ranks = sums / ((5.+next_lengths.float()[:, None])/6.).pow(length_power)
        local = ranks.reshape(n, -1).topk(beam, dim=-1).indices
        chosen = (local + torch.arange(n, device=device)[:, None] * (ranks.numel()//n)).flatten()
        parent = chosen // beam
        token = ids.flatten().index_select(0, chosen)
        lengths = next_lengths.index_select(0, parent)
        scores = sums.flatten().index_select(0, chosen)
        history = torch.cat([history.index_select(0, parent), token[:, None]], dim=1)
        done = token.eq(EOS_ID)
        if step+1 == max_new or ((step == 0 or step % 4 == 3) and done.all()):
            break
        if aligned:
            cache = state.past_key_values
            cache.reorder_cache(parent)
        else:
            cache = [(k.index_select(0, parent), v.index_select(0, parent)) for k, v in state["kv_caches"]]
        # Beam order can change inside an utterance. Its mask and audio memory are identical for all paths.
        if step == 0:
            mask = mask.repeat_interleave(beam, dim=0)
            if memory is not None:
                memory = {i: tuple(x.repeat_interleave(beam, dim=0) for x in layer) for i, layer in memory.items()}
        inputs = token[:, None]
        mask = F.pad(mask, (0, 1), value=True)
    result = []
    for group, vals in zip(history.view(n, beam, -1).tolist(), scores.view(n, beam).tolist(), strict=True):
        texts = {}
        for sequence, value in zip(group, vals, strict=True):
            if speech and EOS_ID not in sequence:
                continue
            seq = sequence[:sequence.index(EOS_ID)] if EOS_ID in sequence else sequence
            key = tuple(seq) if return_units else model.tok.decode(seq)
            texts.setdefault(key, value)
        result.append(list(texts.items()))
    return result



class CachedBeam(CachedGreedy):
    """Keep beam state on device. Audio and padding stay fixed within each group."""

    def __init__(self, model, batch, beam=4, max_new=512, *, guard=True, max_prompt=8, max_audio=512):
        super().__init__(model, batch*beam, max_new, max_prompt=max_prompt, max_audio=max_audio, guard=guard)
        self.width = beam
        self.group_start = torch.arange(batch, device=self.position.device)[:, None] * (beam*beam)
        self.scores = torch.zeros(self.batch, device=self.position.device)
        self.lengths = torch.ones_like(self.scores)

    def token(self, output):
        logits = self.model.logits(output["hidden"][::self.width, -1])
        logits.masked_fill_(~self.model.text_rows, -torch.inf)
        values, ids = logits.log_softmax(-1).topk(self.width, -1)
        self.scores.fill_(0.)
        self.scores[:values.numel()].copy_(values.flatten())
        self.lengths.fill_(1.)
        return ids.reshape(-1, 1)

    def step(self):
        self.valid.index_fill_(1, self.position, True)
        out = self.model.net(self.current, key_mask=self.valid, kv_caches=self.cache,
                             audio_memory=self.memory, return_logits=False)
        logits = self.model.logits(out["hidden"][:, -1])
        logits.masked_fill_(~self.model.text_rows, -torch.inf)
        if self.guard:
            count = self.position + 1 - self.start
            self.guard.apply(logits, self.history, self.position, count, self.limits)
        values, ids = logits.log_softmax(-1).topk(self.width, -1)
        values.masked_fill_(self.done, -torch.inf)
        values[:, :1].masked_fill_(self.done, 0.)
        ids.masked_fill_(self.done, EOS_ID)
        length = self.lengths + (~self.done[:, 0]).float()
        sums = values + self.scores[:, None]
        rank = sums / ((5. + length[:, None])/6.).pow(.6)
        chosen = rank.view(-1, self.width*self.width).topk(self.width, -1).indices
        flat = (chosen + self.group_start).flatten()
        parent = flat // self.width
        self.current.copy_(ids.flatten().index_select(0, flat)[:, None])
        self.done.copy_(self.current.eq(EOS_ID))
        self.scores.copy_(sums.flatten().index_select(0, flat))
        self.lengths.copy_(length.index_select(0, parent))
        self.history.copy_(self.history.index_select(0, parent))
        for cache in self.cache:
            cache.key.copy_(cache.key.index_select(0, parent))
            cache.value.copy_(cache.value.index_select(0, parent))
        self.position.add_(1)
        self.history.index_copy_(1, self.position, self.current)

    @torch.inference_mode()
    def search(self, prompts, memory, *, limits=None):
        expanded = [p for p in prompts for _ in range(self.width)]
        copies = {k: tuple(x.repeat_interleave(self.width, dim=0) for x in group)
                  for k, group in memory.items()}
        if limits is not None:
            limits = [n for n in limits for _ in range(self.width)]
        rows = self._decode(expanded, copies, limits=limits)
        scores = self.scores[:len(rows)].tolist()
        lengths = self.lengths[:len(rows)].tolist()
        return [[(self.model.tok.decode(rows[i]), scores[i], int(lengths[i]))
                 for i in range(j, j+self.width)] for j in range(0, len(rows), self.width)]
