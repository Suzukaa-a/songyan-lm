"""Batched inference with a fixed cache for repeated ASR evaluation."""

import torch

from .speech_decode import SpeechGuard
from .tokenizer import EOS_ID
from .unified_moe import StaticKV


class CachedGreedy:
    """Run a dynamic prefill followed by one reusable graph for the decoder."""

    def __init__(self, model, batch, max_new=512, *, max_prompt=256, max_audio=512, guard=False):
        self.model = model
        cfg = model.net.cfg
        capacity = max_prompt+max_new
        device = model.embed.weight.device
        weight = model.embed.weight
        self.max_new = max_new
        self.batch = batch
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.valid = torch.zeros(batch, capacity, dtype=torch.bool, device=device)
        self.current = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.done = self.valid.new_zeros(batch, 1)
        self.history = self.current.new_zeros(batch, capacity)
        dims = (batch, cfg.n_kv_heads, capacity, cfg.d_model//cfg.n_heads)
        self.cache = [StaticKV(weight.new_zeros(dims), weight.new_zeros(dims), self.position)
                      for _ in model.net.layers]
        shape = (batch, cfg.n_heads, max_audio, cfg.d_model//cfg.n_heads)
        self.memory = {int(i): (weight.new_zeros(shape), weight.new_zeros(shape),
                                self.valid.new_zeros(batch, 1, 1, max_audio))
                       for i in model.net.audio_frontend.readers}
        model.net._get_rope(0, capacity, device)
        self.graph = None
        self.guard = SpeechGuard(device) if guard else None
        self.start = torch.zeros_like(self.position)
        self.limits = self.current.new_full((batch,), max_new)

    def token(self, output, *, constrain=False):
        logits = self.model.logits(output["hidden"][:, -1])
        logits.masked_fill_(~self.model.text_rows, -torch.inf)
        if self.guard and constrain:
            count = self.position + 1 - self.start
            self.guard.apply(logits, self.history, self.position, count, self.limits)
        return logits.argmax(-1, keepdim=True)

    def step(self):
        self.valid.index_fill_(1, self.position, True)
        out = self.model.net(self.current, key_mask=self.valid, kv_caches=self.cache,
                             audio_memory=self.memory, return_logits=False)
        token = self.token(out, constrain=True).masked_fill_(self.done, EOS_ID)
        self.done.logical_or_(token == EOS_ID)
        self.current.copy_(token)
        self.position.add_(1)
        self.history.index_copy_(1, self.position, token)

    @torch.inference_mode()
    def capture(self):
        stream = torch.cuda.Stream(device=self.current.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.step()

    @torch.inference_mode()
    def _decode(self, prompts, memory, *, limits=None):
        n, width = len(prompts), max(map(len, prompts))
        if n > self.batch or width+self.max_new > self.history.size(1):
            raise ValueError("Increase the static cache for this batch or prompt")
        if self.graph is None and self.current.is_cuda:
            self.capture()
        inputs = self.current.new_tensor([[0]*(width-len(p))+p for p in prompts])
        valid = inputs.ne(0)
        out = self.model.net(inputs, key_mask=valid, audio_memory=memory, return_logits=False)
        # Only the prefix and live audio positions are visible to this batch.
        for cache, (k, v) in zip(self.cache, out["kv_caches"], strict=True):
            cache.key[:n, :, :width].copy_(k)
            cache.value[:n, :, :width].copy_(v)
        for reader, (k, v, mask) in memory.items():
            key, value, live = self.memory[reader]
            length = k.size(2)
            if length > key.size(2):
                raise ValueError("Increase the static audio cache for this recording")
            key[:n, :, :length].copy_(k)
            value[:n, :, :length].copy_(v)
            live.zero_()
            live[:n, :, :, :length].copy_(mask)
        self.valid.zero_()
        self.valid[:n, :width].copy_(valid)
        self.current.fill_(EOS_ID)
        self.current[:n].copy_(self.token(out))
        self.history[:, width:width+1].copy_(self.current)
        self.position.fill_(width)
        if self.guard:
            self.start.fill_(width)
            self.limits[:n].copy_(self.current.new_tensor(limits))
        self.done.copy_(self.current.eq(EOS_ID))
        count = 1
        for index in range(1, self.max_new):
            if (index == 1 or index % 8 == 0) and self.done.all():
                break
            if self.graph is not None:
                self.graph.replay()
            else:
                self.step()
            count += 1
        rows = self.history[:n, width:width+count].tolist()
        return [r[:r.index(EOS_ID)] if EOS_ID in r else r for r in rows]

    def generate(self, prompts, memory, *, limits=None):
        return [self.model.tok.decode(row) for row in self._decode(prompts, memory, limits=limits)]
