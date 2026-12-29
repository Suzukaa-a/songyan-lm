"""Match an attention decoder's text alphabet and frame attention to the detached keyboard."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cross_tokenizer import FireRedAcoustics
from .data_utils import to_simplified
from .tokenizer import (AUDIO_START_ID, EOS_ID, UNK_ID, BYTE_OFFSET, PHONETIC_START,
                        SongyanUnifiedTokenizer)
from .unified_moe import RMSNorm

# Native FireRed uses these symbols before the first printable piece.
PAD, START, END = 2, 3, 4


def aed_labels(tokenizer, texts, device):
    """Keep the same time index even for an unsupported native token."""
    sequences = []
    for text in texts:
        text = to_simplified(text)
        text = re.sub(r"[^A-Za-z0-9'\u3400-\u9fff]+", " ", text)
        sequences.append(tokenizer.tokenize(text)[1])
    width = max(map(len, sequences))+1
    x = np.full((len(texts), width), PAD, dtype=np.int64)
    y = np.full_like(x, -100)
    for i, ids in enumerate(sequences):
        x[i, :len(ids)+1] = [START, *ids]
        y[i, :len(ids)+1] = [*ids, END]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


class _AudioProjection(torch.nn.Module):
    """Share a static encoder projection across steps of a single beam search."""

    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        self.source = None

    def forward(self, x):
        if x is not self.source:
            self.value = self.projection(x)
            self.source = x
        return self.value


@contextmanager
def reuse_audio(decoder):
    # FireRed repeats a single encoder tensor across decoding steps. Cache the
    # projection after all quantization and adaptation hooks have run.
    with ExitStack() as stack:
        for layer in decoder.layer_stack:
            attention = layer.cross_attn
            for key in ("w_ks", "w_vs"):
                linear = getattr(attention, key)
                stack.callback(setattr, attention, key, linear)
                setattr(attention, key, _AudioProjection(linear))
        yield


class AedGuide(FireRedAcoustics):
    """Keep the unmodified speech model outside the student state dict."""
    def __init__(self, directory, device):
        super().__init__(directory, device)
        self.decoder = self.model.decoder
        self.tokenizer = self.engine.tokenizer

    def predict(self, memory, mask, tokens, capture=None, layers=None):
        """All targets use the supplied prefix. The causal mask excludes future words."""
        dec = self.decoder
        allowed = dec.ignored_target_position_is_0(tokens, dec.pad_id)
        h = dec.tgt_word_emb(tokens)*dec.scale + dec.positional_encoding(tokens)
        for i, block in enumerate(dec.layer_stack):
            hook = None
            if capture is not None and (layers is None or i in layers):
                def record(_, inputs):
                    capture(i, inputs[0], inputs[1])
                hook = block.cross_attn.attention.register_forward_pre_hook(record)
            try:
                h = block(h, memory, allowed, mask)
            finally:
                if hook is not None:
                    hook.remove()
        return dec.tgt_word_prj(dec.layer_norm_out(h))

    def predict_paths(self, memory, mask, tokens, owners):
        """Each candidate keeps its own text while sharing the audio projections."""
        def gather(_, inputs, result):
            # Select after activation rounding and the learned residual.
            # Backward accumulates the gradients from all paths of a clip.
            return result.index_select(0, owners)

        with ExitStack() as stack:
            for block in self.decoder.layer_stack:
                attention = block.cross_attn
                for layer in (attention.w_ks, attention.w_vs):
                    stack.callback(layer.register_forward_hook(gather).remove)
            return self.predict(memory, mask.index_select(0, owners), tokens)


def printable_symbols(path: Path):
    """A SentencePiece word boundary must survive as a space in the shared vocabulary."""
    rows = {}
    with path.open() as f:
        for line in f:
            word, idx = line.rstrip().rsplit(maxsplit=1)
            if not word.startswith("<"):
                rows[int(idx)] = word.replace("▁", " ").lower().encode()
    if len(set(rows.values())) != len(rows):
        raise ValueError("Two ASR outputs share a spelling after case normalization")
    return rows


def union_table(original, symbols, counts):
    """Replace only low frequency text pieces that the keyboard never uses as keystrokes."""
    lookup = {raw: i for i, raw in enumerate(original.id_to_bytes) if BYTE_OFFSET <= i < PHONETIC_START}
    required = set(symbols.values())
    missing = required - lookup.keys()
    choices = sorted((i for i in original.text_only_ascii if original.id_to_bytes[i] not in required),
                     key=lambda i: (counts[i], -len(original.id_to_bytes[i]), i))
    if len(choices) < len(missing):
        raise ValueError("Insufficient text-only slots for the speech alphabet")
    pieces = original.id_to_bytes.copy()
    text_only = set(original.text_only_ascii)
    changed = choices[:len(missing)]
    for i, piece in zip(changed, sorted(missing), strict=True):
        pieces[i] = piece
        if not piece.isascii():
            text_only.remove(i)
        lookup[piece] = i
    tok = SongyanUnifiedTokenizer(pieces, mixed_text=True, text_only_ascii=sorted(text_only))
    # The first two rows serve as unscored input symbols. All remaining rows are emitted.
    teacher_ids = [START, 1, END, *symbols]
    student_ids = [AUDIO_START_ID, UNK_ID, EOS_ID, *(lookup[s] for s in symbols.values())]
    return tok, teacher_ids, student_ids, changed


def time_distribution(q, k, mask):
    weights = q @ k.transpose(-1, -2) * (q.size(-1)**-.5)
    return weights.float().masked_fill(~mask[:, None].bool(), -1.e6).log_softmax(-1)


class SpeechReader(nn.Module):
    """A speech-only attention sublayer. Selected keys and values come from the intact ASR decoder."""

    def __init__(self, width, memory_width, heads, dim=64, bottleneck=128):
        super().__init__()
        self.heads, self.dim = heads, dim
        inner = heads*dim
        self.norm = RMSNorm(width)
        self.query = nn.Linear(width, inner)
        self.kv = nn.Linear(memory_width, inner*2).requires_grad_(False)
        self.out = nn.Linear(inner, width)
        self.adapter = nn.Sequential(RMSNorm(width), nn.Linear(width, bottleneck), nn.SiLU(),
                                     nn.Linear(bottleneck, width))
        # A frozen keyboard initially knows nothing about the frame scale.
        nn.init.normal_(self.out.weight, std=.004)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    @torch.no_grad()
    def inherit(self, source, indices):
        rows = torch.cat([torch.arange(i*self.dim,(i+1)*self.dim) for i in indices]).to(self.kv.weight.device)
        self.kv.weight.copy_(torch.cat([l.weight[rows] for l in (source.w_ks, source.w_vs)]))
        self.kv.bias.zero_()
        self.kv.bias[rows.numel():].copy_(source.w_vs.bias[rows])

    def project(self, features, mask, targets=None):
        k, v = self.kv(features).unflatten(-1, (2,self.heads,self.dim)).unbind(-3)
        return k.transpose(1,2), v.transpose(1,2), mask, targets

    def forward(self, x, memory):
        k, v, mask, guidance = memory
        q = self.query(self.norm(x)).unflatten(-1, (self.heads,self.dim)).transpose(1,2)
        if guidance is None:
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:,None].bool())
        else:
            logp = time_distribution(q,k,mask)
            # The target changes the loss only. It is never mixed into the forward weights.
            guidance.observe(logp)
            z = logp.exp().to(v.dtype) @ v
        x = x + self.out(z.transpose(1,2).flatten(-2))
        return x + self.adapter(x)


@dataclass
class Timing:
    reference: torch.Tensor
    live: torch.Tensor
    loss: torch.Tensor | None = None

    def observe(self, logp):
        d = (self.reference.exp() * (self.reference-logp)).sum(-1).mean(1)
        self.loss = (d * self.live).sum() / self.live.sum().clamp_min(1)


class SpeechInterface(nn.Module):
    """Use one shared decoder and a word-level map between its rows and native ASR indices."""

    def __init__(self, width, memory_width, layers, heads, teacher_ids, student_ids, code_rank):
        super().__init__()
        self.readers = nn.ModuleDict({str(i): SpeechReader(width, memory_width, heads) for i in layers})
        self.register_buffer("teacher_ids",torch.tensor(teacher_ids,dtype=torch.long))
        self.register_buffer("student_ids",torch.tensor(student_ids,dtype=torch.long))
        index = torch.full((max(teacher_ids)+1,),1,dtype=torch.long)
        index[self.teacher_ids] = torch.arange(len(teacher_ids))
        self.register_buffer("index",index)
        # The same low-rank offset applies to acoustic prefixes and outputs. The keyboard
        # uses its original tied weights without even mapping this part of the audio file.
        self.code = nn.Parameter(torch.empty(len(teacher_ids), code_rank))
        self.projection = nn.Linear(code_rank, width, bias=False)
        self.input = nn.Linear(width,width,bias=False)
        self.output = nn.Linear(width,width,bias=False)
        self.norm = RMSNorm(width)
        nn.init.normal_(self.code, std=.04)
        nn.init.eye_(self.input.weight)
        nn.init.normal_(self.output.weight, std=.018)

    @torch.no_grad()
    def initialize(self, guide, pairs, chosen):
        for (dst,src),heads in zip(pairs,chosen,strict=True):
            self.readers[str(dst)].inherit(guide.decoder.layer_stack[src].cross_attn, heads)
        e = guide.decoder.tgt_word_emb.weight[self.teacher_ids].float()
        e = e-e.mean(0)
        _, basis = torch.linalg.eigh(e.T@e)
        factor = e @ basis[:, -self.code.size(1):]
        self.code.copy_(factor / factor.std() * .04)

    def table(self, shared):
        rows = shared.index_select(0,self.student_ids)
        return rows + self.projection(self.code).to(rows.dtype)

    def memory(self, frames, mask, timing=None):
        return {int(key): reader.project(frames,mask,timing[int(key)] if timing else None)
                for key,reader in self.readers.items()}

    def logits(self, h, table):
        return F.linear(self.norm(self.output(h)),table[2:])


@torch.no_grad()
def transfer_targets(guide, features, mask, x, y, heads):
    """Pair corresponding acoustic heads on the same labelled prefix at every output step."""
    timing = {}
    live = ((y >= END) & (y[:,0:1] != END))
    def record(layer, q, k):
        dst, idx = heads[layer]
        p = time_distribution(q.index_select(1,idx), k.index_select(1,idx), mask)
        timing[dst] = Timing(p,live)
    z = guide.predict(features,mask,x,record,heads)
    return z, timing


class AedStudent(nn.Module):
    """Speech is optional. Removing the interface leaves the production keyboard decoder."""

    def __init__(self, keyboard, teacher_ids, student_ids, pairs, choices, memory_width=1280, rank=128):
        super().__init__()
        self.keyboard = keyboard
        self.pairs = pairs
        self.choices = choices
        width = keyboard.net.cfg.d_model
        keyboard.net.audio_frontend = SpeechInterface(
            width,memory_width,[p[0] for p in pairs],len(choices[0]),teacher_ids,student_ids,rank)
        self.choice_ids = {}

    @property
    def speech(self):
        return self.keyboard.net.audio_frontend

    def prepare_heads(self, device):
        self.choice_ids = {src: (dst, torch.tensor(sel,device=device)) for (dst,src),sel in
                           zip(self.pairs,self.choices,strict=True)}

    def step(self, x, table, memory, *, valid=None, route=None, cache=None, positions=None, key_mask=None):
        embedded = self.speech.input(F.embedding(x,table))
        out = self.keyboard.net(inputs_embeds=embedded, audio_memory=memory, return_logits=False,
                                valid=valid, router_group_targets=route, kv_caches=cache, key_mask=key_mask)
        h = out["hidden"]
        if positions is not None:
            h = h.flatten(0,1).index_select(0,positions)
        return self.speech.logits(h,table), out

    @torch.no_grad()
    def recognize(self, features, mask, *, cap=320):
        table = self.speech.table(self.keyboard.embed.weight)
        memory = self.speech.memory(features,mask)
        x = torch.zeros((len(features),1),device=features.device,dtype=torch.long)
        finished = torch.zeros(len(x),dtype=torch.bool,device=x.device)
        generated = []
        cache = None
        for i in range(cap):
            z, out = self.step(x,table,memory,cache=cache)
            cache = out["kv_caches"]
            ids = z[:,0].argmax(-1)
            finished |= ids == 0
            x = ids.masked_fill(finished,0)[:,None]+2
            generated.append(self.speech.student_ids[x[:,0]])
            if i%4 == 3 and bool(finished.all()):
                break
        rows = torch.stack(generated,dim=1).tolist()
        return [self.keyboard.tok.decode(r).strip() for r in rows], [EOS_ID not in r for r in rows]

