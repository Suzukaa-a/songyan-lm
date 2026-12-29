"""Songyan's tied 24,576-token typed and spoken language model with sparse feed-forward layers."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from songyan_omni.language_routing import LanguageGate, NextLanguage, RoutingLabels
from songyan_omni.tokenizer import VOCAB_SIZE


@dataclass
class UnifiedMoEConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    shared_ffn_dim: int = 1024
    expert_ffn_dim: int = 768
    n_routed_experts: int = 8
    top_k: int = 2
    audio_in_dim: int = 1024
    audio_fusion_layers: tuple[int, ...] = (5, 11, 17, 23)
    cross_stride: int = 3
    max_seq_len: int = 2048
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-6
    router_bias_update_rate: float = 1e-3
    language_layers: int = 0

    def __post_init__(self) -> None:
        assert self.vocab_size == VOCAB_SIZE, f"Locked vocab_size={VOCAB_SIZE}, got {self.vocab_size}"
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        assert 1 <= self.top_k <= self.n_routed_experts


UNIFIED_MOE_PRESETS: dict[str, UnifiedMoEConfig] = {
    # Large decoder for offline experiments.
    "L": UnifiedMoEConfig(
        d_model=1024,
        n_layers=24,
        n_heads=16,
        n_kv_heads=4,
        shared_ffn_dim=1024,
        expert_ffn_dim=768,
        n_routed_experts=8,
        top_k=2,
        audio_in_dim=1024,
        audio_fusion_layers=(5, 11, 17, 23),
    ),
    # Android.
    "M": UnifiedMoEConfig(
        d_model=512,
        n_layers=14,
        n_heads=8,
        n_kv_heads=2,
        shared_ffn_dim=512,
        expert_ffn_dim=384,
        n_routed_experts=8,
        top_k=2,
        audio_in_dim=896,
        audio_fusion_layers=(3, 8, 13, 17),
    ),
    # iOS keyboard extension.
    "S": UnifiedMoEConfig(
        d_model=384,
        n_layers=12,
        n_heads=6,
        n_kv_heads=2,
        shared_ffn_dim=384,
        expert_ffn_dim=256,
        n_routed_experts=8,
        top_k=2,
        audio_in_dim=896,
        audio_fusion_layers=(2, 5, 8, 11),
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight.type_as(x)


def _build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Shared positions broadcast from [T, D]. A padded batch uses [B, 1, T, D].
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    c = cos.type_as(x)
    s = sin.type_as(x)
    return x * c + rot * s


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class FineGrainedMoE(nn.Module):
    """Keep dispatch on the GPU. The same packed matrices serve scalar CPU inference."""

    def __init__(self, d_model: int, shared_dim: int, expert_dim: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.shared = SwiGLUExpert(d_model, shared_dim)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.language_gate = None
        self.expert_activation = None
        self.register_buffer("dispatch_counts", torch.zeros(n_experts), persistent=False)
        self.register_buffer("expert_bias", torch.zeros(n_experts))
        self.register_buffer("last_load", torch.full((n_experts,), 1.0 / n_experts), persistent=False)
        self.gate_up = nn.Parameter(torch.empty(n_experts, 2 * expert_dim, d_model))
        self.down = nn.Parameter(torch.empty(n_experts, d_model, expert_dim))
        nn.init.normal_(self.gate_up, std=.02)
        nn.init.normal_(self.down, std=.02)

    def expert_input(self, x):
        return x if self.expert_activation is None else self.expert_activation(x)

    def route(self, x, ids):
        x = self.expert_input(x)
        flat = ids.reshape(-1)
        order = torch.argsort(flat)
        dispatched = x.reshape(-1, x.size(-1)).index_select(0, order // self.top_k)
        counts = flat.new_zeros(self.n_experts, dtype=torch.int32)
        counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        if x.is_cuda and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda")):
            ends = counts.cumsum(0, dtype=torch.int32)
            a = dispatched.bfloat16()
            gu = F.grouped_mm(a, self.gate_up.bfloat16().transpose(1, 2), offs=ends)
            g, u = gu.chunk(2, -1)
            y = F.grouped_mm(self.expert_input(F.silu(g) * u), self.down.bfloat16().transpose(1, 2), offs=ends)
        else:
            pieces = []
            for i, a in enumerate(dispatched.split(counts.tolist())):
                g, u = F.linear(a, self.gate_up[i]).chunk(2, -1)
                pieces.append(F.linear(self.expert_input(F.silu(g) * u), self.down[i]))
            y = torch.cat(pieces)
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        return y.index_select(0, inverse).view(*ids.shape, x.size(-1))

    def route_fixed(self, x, ids):
        # grouped_mm synchronizes its offsets on some GPUs. For graph replay,
        # use a fixed batch per expert and gather exactly the selected outputs.
        tokens = self.expert_input(x).reshape(-1, x.size(-1))
        gu = torch.bmm(tokens.expand(self.n_experts, -1, -1), self.gate_up.transpose(1, 2))
        g, u = gu.chunk(2, -1)
        y = torch.bmm(self.expert_input(F.silu(g) * u), self.down.transpose(1, 2))
        positions = torch.arange(len(tokens), device=x.device).view(*ids.shape[:-1], 1)
        return y[ids, positions]

    def route_scores(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = F.linear(x.float(), self.router.weight.float())
            language = None
            if self.language_gate is not None:
                delta, language = self.language_gate(x)
                scores = scores + delta
            return scores, language

    def forward(self, x, *, router_group_targets=None, valid=None, fixed=False):
        # An additive balancing bias chooses experts but never rescales their outputs.
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores, language = self.route_scores(x)
            probs = scores.softmax(-1)
            ids = (probs + self.expert_bias.float()).topk(self.top_k, dim=-1, sorted=False).indices
            weights = probs.gather(-1, ids)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.e-12)
        y = self.route_fixed(x, ids) if fixed else self.route(x, ids)
        result = self.shared(x) + (y * weights.to(y.dtype).unsqueeze(-1)).sum(-2)
        zero = probs.new_zeros(())
        aux, prior = zero, zero
        if self.training:
            active = valid.to(probs.dtype) if valid is not None else torch.ones_like(probs[..., 0])
            n = active.sum().clamp_min(1)
            load = probs.new_zeros(self.n_experts)
            load.scatter_add_(0, ids.reshape(-1), active.unsqueeze(-1).expand_as(ids).reshape(-1))
            self.dispatch_counts.add_(load.detach())
            load /= n * self.top_k
            self.last_load.copy_(load.detach())
            mean_prob = (probs * active.unsqueeze(-1)).sum((0, 1)) / n
            aux = self.n_experts * (load * mean_prob).sum()
        if isinstance(router_group_targets, NextLanguage):
            if language is not None:
                prior = router_group_targets.loss(language)
        elif isinstance(router_group_targets, RoutingLabels):
            prior = router_group_targets.loss(probs)
        elif router_group_targets is not None and self.n_experts >= 8:
            selected = (router_group_targets >= 0) & (router_group_targets < 4)
            if valid is not None:
                selected = selected & valid
            pair = probs[..., :8].reshape(*probs.shape[:-1], 4, 2).sum(-1)
            choice = pair.gather(-1, router_group_targets.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
            prior = -(choice.clamp_min(1.e-7).log() * selected).sum() / selected.sum().clamp_min(1)
        return result, aux, prior

    @torch.no_grad()
    def update_balance_bias(self, rate: float = 1e-3) -> None:
        step = (1. / self.n_experts - self.last_load).sign()
        self.expert_bias.add_((step - step.mean()) * rate).clamp_(-.15, .15)


@dataclass
class StaticKV:
    # CUDA graphs reuse the same buffers and advance the position on device.
    key: torch.Tensor
    value: torch.Tensor
    position: torch.Tensor


class GQAAttention(nn.Module):
    def __init__(self, cfg: UnifiedMoEConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.pack_heads = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor] | StaticKV] = None,
        key_mask: Optional[torch.Tensor] = None,
        *,
        bidirectional: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if bidirectional and kv_cache is not None:
            raise ValueError("Review the whole sequence without a causal KV cache")
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.pack_heads is not None:
            q, k, v = self.pack_heads(q, k, v)

        if isinstance(kv_cache, StaticKV):
            k = kv_cache.key.index_copy_(2, kv_cache.position, k)
            v = kv_cache.value.index_copy_(2, kv_cache.position, v)
        elif kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)

        rep = self.n_heads // self.n_kv_heads
        k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v

        is_causal = not bidirectional and kv_cache is None and T > 1
        attn_mask = None
        if kv_cache is not None and T > 1:
            total_k = k_exp.size(2)
            past_len = total_k - T
            attn_mask = torch.ones((T, total_k), device=x.device, dtype=torch.bool).tril(diagonal=past_len)

        if key_mask is not None:
            attn_mask = key_mask[:, None, None, :].bool()
            if T > 1 and not bidirectional:
                causal = torch.ones((T, k_exp.size(2)), device=x.device, dtype=torch.bool)
                attn_mask = attn_mask & causal.tril(diagonal=k_exp.size(2) - T)
            is_causal = False
        y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(y), new_kv


class UnifiedMoEBlock(nn.Module):
    def __init__(self, cfg: UnifiedMoEConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.moe = FineGrainedMoE(
            cfg.d_model,
            cfg.shared_ffn_dim,
            cfg.expert_ffn_dim,
            cfg.n_routed_experts,
            cfg.top_k,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor] | StaticKV] = None,
        router_group_targets: torch.Tensor | RoutingLabels | NextLanguage | None = None,
        key_mask=None, valid=None, cross=None, memory=None, bidirectional=False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        a_out, new_kv = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache, key_mask=key_mask,
                                 bidirectional=bidirectional)
        x = x + a_out
        if memory is not None:
            x = cross(x, memory)
        m_out, aux_loss, prior_loss = self.moe(self.ffn_norm(x), router_group_targets=router_group_targets,
                                              valid=valid, fixed=isinstance(kv_cache, StaticKV))
        x = x + m_out
        return x, new_kv, aux_loss, prior_loss


class AcousticAttention(nn.Module):
    """Cache the audio keys and values once per utterance, outside the keyboard state."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.dim = d // cfg.n_heads
        self.norm = RMSNorm(d, cfg.rms_norm_eps)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.dim, cfg.rms_norm_eps)
        self.gate = nn.Parameter(torch.full((d,), .5))

    def project(self, frames, mask):
        k, v = self.kv(frames).unflatten(-1, (2, self.heads, self.dim)).unbind(-3)
        return self.k_norm(k).transpose(1, 2), v.transpose(1, 2), mask[:, None, None, :]

    def forward(self, x, state):
        k, v, mask = state[:3]
        q = self.q(self.norm(x)).unflatten(-1, (self.heads, self.dim))
        q = self.q_norm(q).transpose(1, 2)
        if len(state) == 4:
            state[3].observe(q, k, mask)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.out(y.transpose(1, 2).flatten(-2)) * self.gate.tanh().to(x.dtype)


class AcousticExperts(nn.Module):
    """Mix language-specific acoustic projections before the shared output normalization."""

    def __init__(self, source, width, target):
        super().__init__()
        self.language = nn.Linear(source, 3, bias=False)
        self.gate_up = nn.Linear(source, 6*width, bias=False)
        # A concatenated projection sums the three weighted outputs in a single GEMM.
        self.down = nn.Linear(3*width, target, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, fused):
        logits = self.language(fused)
        prob = F.softmax(logits.float(), -1).to(fused.dtype)
        gate, up = self.gate_up(fused).chunk(2, -1)
        h = (F.silu(gate) * up).unflatten(-1, (3, -1))
        return self.down((h * prob.unsqueeze(-1)).flatten(-2)), logits


class UnifiedAudioFrontEnd(nn.Module):
    """Multi-layer tap fusion, SwiGLU projection and two CTC slots per encoder step."""

    def __init__(self, cfg: UnifiedMoEConfig) -> None:
        super().__init__()
        self.readers = nn.ModuleDict({str(i): AcousticAttention(cfg)
                                     for i in range(0, cfg.n_layers, cfg.cross_stride)})
        n_taps = len(cfg.audio_fusion_layers)
        self.tap_norms = nn.ModuleList([RMSNorm(cfg.audio_in_dim, cfg.rms_norm_eps) for _ in range(n_taps)])
        init_w = torch.zeros(n_taps, dtype=torch.float32)
        init_w[-1] = 2.0  # Anchor strongly on top semantic tap at step 0
        self.tap_logits = nn.Parameter(init_w)
        self.proj_in = nn.Linear(cfg.audio_in_dim, cfg.d_model * 2, bias=False)
        self.proj_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        # Each one-second chunk has 13 encoder steps, including a short final step.
        self.ctc_up = nn.Linear(cfg.d_model, cfg.d_model * 2, bias=False)
        self.ctc_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.phone_head = None
        self.experts = None

    def memory(self, emb, lengths):
        # Absolute frame position disambiguates the eight-second windows of the acoustic encoder.
        t = torch.arange(emb.size(1), device=emb.device)
        freq = torch.arange(0, emb.size(-1), 2, device=emb.device) / emb.size(-1)
        angle = torch.outer(t.float(), 10000. ** -freq)
        position = torch.cat([angle.cos(), angle.sin()], dim=1)
        frames = emb + position.to(emb.dtype)
        mask = t[None] < torch.as_tensor(lengths, device=emb.device)[:, None]
        return {int(i): reader.project(frames, mask) for i, reader in self.readers.items()}

    def forward(
        self,
        taps: list[torch.Tensor],
        embed_weight: torch.Tensor,
        *,
        compute_aux_ctc: bool = False,
        return_language: bool = False,
    ):
        w = F.softmax(self.tap_logits.float(), dim=0)
        fused = sum(w[i].type_as(taps[i]) * self.tap_norms[i](taps[i]) for i in range(len(taps)))
        g, u = self.proj_in(fused).chunk(2, dim=-1)
        common = self.proj_out(F.silu(g) * u)
        language_logits = None
        if self.experts is not None:
            residual, language_logits = self.experts(fused)
            common = common + residual
        emb = self.out_norm(common)
        ctc_logits = None
        if compute_aux_ctc:
            B, T, D = emb.shape
            up = self.ctc_up(emb).view(B, T * 2, D)
            states = self.ctc_norm(up)
            if self.phone_head is None:
                ctc_logits = F.linear(states.type_as(embed_weight), embed_weight)
            else:
                ctc_logits = self.phone_head(states)
        if return_language:
            return emb, ctc_logits, language_logits
        return emb, ctc_logits


class SongyanUnifiedMoE(nn.Module):
    """Native end-to-end Unified Typing + ASR MoE (zero frozen-.sybase coupling)."""

    def __init__(self, cfg: UnifiedMoEConfig, *, with_audio=True) -> None:
        super().__init__()
        self.cfg = cfg
        self.grad_checkpointing = False
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.audio_frontend = UnifiedAudioFrontEnd(cfg) if with_audio else None
        self.layers = nn.ModuleList([UnifiedMoEBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        # The scalar shifts all scores equally while the z loss calibrates per-prefix variation.
        self.lm_head_bias = nn.Parameter(torch.tensor(-math.log(float(cfg.vocab_size)), dtype=torch.float32))
        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)
        self._init_weights()
        if cfg.language_layers:
            self.add_language_gates(cfg.language_layers)

    def add_language_gates(self, count):
        if not 0 < count <= len(self.layers) or self.layers[-1].moe.language_gate is not None:
            raise ValueError("Choose unused decoder layers for language routing")
        self.cfg = replace(self.cfg, language_layers=count)
        for blk in self.layers[-count:]:
            blk.moe.language_gate = LanguageGate(self.cfg.d_model, self.cfg.n_routed_experts).to(self.embed_tokens.weight.device)

    def _init_weights(self) -> None:
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        # Scale residual output projections by 1/sqrt(2*L) for clean deep initialization
        res_scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        for blk in self.layers:
            blk.attn.o_proj.weight.data.mul_(res_scale)
            blk.moe.shared.w_down.weight.data.mul_(res_scale)
            blk.moe.down.data.mul_(res_scale)

    def _get_rope(self, start_pos: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = start_pos + seq_len
        if self._rope_cos.numel() == 0 or self._rope_cos.size(0) < need or self._rope_cos.device != device:
            cap = max(self.cfg.max_seq_len, need)
            cos, sin = _build_rope_cache(cap, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_theta, device)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos[start_pos:need], self._rope_sin[start_pos:need]

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        kv_caches: Optional[list[tuple[torch.Tensor, torch.Tensor] | StaticKV]] = None,
        return_logits: bool = True,
        router_group_targets: torch.Tensor | list[RoutingLabels] | NextLanguage | None = None,
        key_mask=None, valid=None, audio_memory=None, forecast_layer: int | None = None,
    ) -> dict[str, object]:
        if inputs_embeds is None:
            assert input_ids is not None
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        static_cache = kv_caches and isinstance(kv_caches[0], StaticKV)
        if static_cache:
            pos = kv_caches[0].position
            cos, sin = self._rope_cos.index_select(0, pos), self._rope_sin.index_select(0, pos)
        else:
            past_len = kv_caches[0][0].size(2) if kv_caches else 0
            cos, sin = self._get_rope(past_len, x.size(1), x.device)
        if key_mask is not None and self.layers[0].attn.pack_heads is not None:
            # Rounding rotated heads breaks invariance to a common RoPE shift.
            # Padding occupies physical KV slots but no logical token positions.
            live = key_mask.long().cumsum(1)
            live = live.index_select(1, pos) if static_cache else live[:, -x.size(1):]
            positions = (live-1).clamp_min_(0)
            cos = self._rope_cos[positions].unsqueeze(1)
            sin = self._rope_sin[positions].unsqueeze(1)

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        aux_total = torch.zeros((), device=x.device, dtype=torch.float32)
        prior_total = torch.zeros((), device=x.device, dtype=torch.float32)

        forecast = None
        for i, blk in enumerate(self.layers):
            kv_i = kv_caches[i] if kv_caches is not None else None
            targets = router_group_targets[i] if isinstance(router_group_targets, list) else router_group_targets
            memory = audio_memory.get(i) if audio_memory else None
            cross = self.audio_frontend.readers[str(i)] if memory is not None else None
            if self.grad_checkpointing and self.training and kv_i is None:
                def _fn(h_in, _blk=blk, _cross=cross, _memory=memory, _targets=targets) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    h_out, _, a_loss, p_loss = _blk(
                        h_in, cos, sin, router_group_targets=_targets, key_mask=key_mask,
                        valid=valid, cross=_cross, memory=_memory)
                    return h_out, a_loss, p_loss
                x, aux_i, prior_i = _grad_ckpt(_fn, x, use_reentrant=False)
                new_kvs.append((torch.empty(0, device=x.device), torch.empty(0, device=x.device)))
            else:
                x, nkv, aux_i, prior_i = blk(
                    x, cos, sin, kv_cache=kv_i, router_group_targets=targets,
                    key_mask=key_mask, valid=valid, cross=cross, memory=memory)
                new_kvs.append(nkv)
            if i == forecast_layer:
                forecast = x
            aux_total = aux_total + aux_i.float()
            prior_total = prior_total + prior_i.float()

        h = self.final_norm(x)
        aux_loss = aux_total / float(len(self.layers))
        supervised = self.cfg.language_layers if isinstance(router_group_targets, NextLanguage) else len(self.layers)
        prior_loss = prior_total / max(1, supervised)
        logits = None
        if return_logits:
            logits = F.linear(h.type_as(self.embed_tokens.weight), self.embed_tokens.weight) + self.lm_head_bias.type_as(h)
        return {
            "hidden": h,
            "forecast": forecast,
            "logits": logits,
            "kv_caches": new_kvs,
            "aux_loss": aux_loss,
            "router_prior_loss": prior_loss,
        }

    def fused_chunked_ce_and_z_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        chunk_size: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory-efficient chunked CE + log(Z)^2 self-normalization loss over [B, T, D]."""
        h_flat = hidden.reshape(-1, hidden.size(-1))
        t_flat = targets.reshape(-1)
        valid = t_flat != ignore_index
        if not valid.any():
            z0 = torch.zeros((), device=hidden.device, dtype=torch.float32)
            return z0, z0
        h_v = h_flat[valid]
        t_v = t_flat[valid]
        n_tot = h_v.size(0)
        w_emb = self.embed_tokens.weight
        bias = self.lm_head_bias.float()

        ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        z_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for s in range(0, n_tot, chunk_size):
            hc = h_v[s : s + chunk_size]
            tc = t_v[s : s + chunk_size]
            lc = F.linear(hc.type_as(w_emb), w_emb).float() + bias
            ce_sum = ce_sum + F.cross_entropy(lc, tc, reduction="sum")
            lse = torch.logsumexp(lc, dim=-1)
            z_sum = z_sum + lse.pow(2).sum()
        denom = float(max(1, n_tot))
        return ce_sum / denom, z_sum / denom

    @torch.no_grad()
    def update_moe_balance_biases(self, *, update=True) -> None:
        # A joint step runs speech and keyboard forwards before a single update.
        for blk in self.layers:
            moe = blk.moe
            moe.last_load.copy_(moe.dispatch_counts / moe.dispatch_counts.sum().clamp_min(1.))
            moe.dispatch_counts.zero_()
            if update:
                moe.update_balance_bias(self.cfg.router_bias_update_rate)

    def parameter_breakdown(self) -> dict[str, float]:
        tot = sum(p.numel() for p in self.parameters())
        exp_per_layer = 3 * self.cfg.d_model * self.cfg.expert_ffn_dim
        inactive = self.cfg.n_layers * (self.cfg.n_routed_experts - self.cfg.top_k) * exp_per_layer
        active = tot - inactive
        audio_size = sum(p.numel() for p in self.audio_frontend.parameters()) if self.audio_frontend else 0
        return {
            "total_M": round(tot / 1e6, 2),
            "keyboard_M": round((tot - audio_size) / 1e6, 2),
            "active_M": round(active / 1e6, 2),
            "audio_frontend_M": round(audio_size / 1e6, 2),
        }


def compute_ratio_gated_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 2.0,
    kl_max_weight: float = 0.50,
    kl_min_ratio: float = 0.10,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blend soft targets with ground truth. The caller calibrates log Z for typing only.

    Why ratio gating `r_t = p_T(y_gold) / max_v p_T(v)` instead of raw `p_T(y_gold)`:
      - Open high-entropy context (e.g. "今天去买了__"): both `p_T(y_gold)` and `p_top1` are small,
        so `r_t` stays high -> preserves valuable Teacher dark knowledge across plausible candidates.
      - Teacher blind spot (new slang/hotwords/memes or CSW switch where Qwen confidently predicts
        the wrong token): `p_top1` is high while `p_T(y_gold)` is tiny -> `r_t -> 0`, automatically
        attenuating KL to `kl_min_ratio` so the student trusts ground-truth CE instead of Teacher bias.
    """
    s_flat = student_logits.reshape(-1, student_logits.size(-1)).float()
    t_flat = teacher_logits.reshape(-1, teacher_logits.size(-1)).float().detach()
    y_flat = targets.reshape(-1)
    valid = y_flat != ignore_index
    sv, tv = s_flat, t_flat
    yv = y_flat.masked_fill(~valid, 0)
    ce_vec = F.cross_entropy(sv, yv, reduction="none")
    with torch.no_grad():
        gold = tv.gather(-1, yv.unsqueeze(-1)).squeeze(-1)
        ratio = (gold - tv.amax(dim=-1)).exp().clamp_min(kl_min_ratio)
        alpha = kl_max_weight * ratio

    inv_t = 1.0 / float(temperature)
    t_logp = F.log_softmax(tv * inv_t, dim=-1)
    s_logp = F.log_softmax(sv * inv_t, dim=-1)
    kl_vec = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1) * (float(temperature) ** 2)

    count = valid.sum().clamp_min(1)
    blend = (1.0 - alpha) * ce_vec + alpha * kl_vec
    return tuple((x * valid).sum() / count for x in (blend, ce_vec, kl_vec, ratio))
