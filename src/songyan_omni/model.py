"""SongyanOmni v10: 2026 Fresh Meal Language-Routed Sparse MoE Architecture (IME + ASR).

Core architectural invariants (locked v3.1):
  1. Fixed V=24,576 tied Embedding / LM Head / Aux-CTC Head (NO Delta-Embedding).
  2. DeepSeek mHC (Sinkhorn-Knopp doubly-stochastic multi-stream residuals) collapsing to
     single-stream 1xD via H_pre before Attention -> 0x KV-cache memory inflation.
  3. W_K and W_V live 100% inside frozen .sybase (NO KV-polluting dynamic LoRA) -> 100%
     language-agnostic prefix-tree KV sharing for librime 16-candidate reranking & rollback.
  4. Per-pack Engram O(1) hashed N-gram conditional memory at shallow layers {2, 6} with
     strict phonetic/control reset mask and Zero-Init context-conditioned gating.
  5. Boundary-aware causal Conv1d (k=3) resets taps across <bos>, <audio_start>, <audio_end>.
  6. Permanently-FP32 Two-Tier Router with IME Schema static masking, Qwen 2026 Global-Batch
     Balancing, Router Prior Bias (RPB), and Stage-2 Replay Margin anchoring.
  7. Progressive QuEST (ICLR 2026) H_32 Walsh-Hadamard Trust-Gradient QAT (pure BF16 for
     first 80%, cooldown Q4_G32 / Q3_G32 for final 20%).
  8. Streaming in-place Multi-Layer Audio Fusion + FP16 MoE Projector + 25Hz 2x-upsampled
     single-char Tied Aux-CTC + audio-only pack_speech (0.00% interference on typing).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .config import SongyanOmniConfig
from .tokenizer import AUDIO_END_ID, AUDIO_START_ID, BOS_ID, BYTE_OFFSET, CTC_BLANK_ID, PHONETIC_START


_CE_Z_CHUNK_COMPILED = None


def _ce_z_chunk_eager(
    h_c: torch.Tensor,
    t_c: torch.Tensor,
    w_e: torch.Tensor,
    b_s: torch.Tensor,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_c = F.linear(h_c, w_e.to(h_c.dtype)).float() + b_s.float()
    lse = torch.logsumexp(logits_c, dim=-1)
    m_c = t_c != ignore_index
    safe_t = torch.where(m_c, t_c, torch.zeros_like(t_c))
    tgt_logit = logits_c.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    mf = m_c.float()
    return ((lse - tgt_logit) * mf).sum(), (lse.pow(2) * mf).sum()


def _get_ce_z_chunk_fn(is_cuda: bool):
    global _CE_Z_CHUNK_COMPILED
    if is_cuda and hasattr(torch, "compile"):
        if _CE_Z_CHUNK_COMPILED is None:
            _CE_Z_CHUNK_COMPILED = torch.compile(_ce_z_chunk_eager, dynamic=True)
        return _CE_Z_CHUNK_COMPILED
    return _ce_z_chunk_eager


def _make_hadamard_matrix(n: int = 32) -> torch.Tensor:
    """Build exact normalized orthogonal Walsh-Hadamard matrix H_n (H @ H.T == I)."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.size(0) < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


class QuESTLinear(nn.Module):
    """Linear layer with progressive BF16 -> QuEST (ICLR 2026) H_32 Trust-Gradient QAT.

    When qat_enabled=False (first 80% pretraining): zero-overhead pure BF16/FP32 F.linear.
    When qat_enabled=True (final 20% cooldown): block-32 Walsh-Hadamard rotation +
    learnable ParetoQ clipping + QuEST trust-region gradient mask for Q4_G32 / Q3_G32.
    """

    _H32_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 32,
        bits: int = 4,
        hadamard: bool = True,
        trust_mult: float = 1.25,
        qat_enabled: bool = False,
    ) -> None:
        super().__init__()
        assert in_features % group_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.bits = bits
        self.hadamard = hadamard and (group_size == 32)
        self.trust_mult = trust_mult
        self.qat_enabled = qat_enabled
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        # Learnable ParetoQ clip ratio in (0.5, 1.0); sigmoid(2.2) ~= 0.90 initial clip
        self.clip_logit = nn.Parameter(torch.tensor(2.2, dtype=torch.float32))
        self._frozen_dq_cache: Optional[torch.Tensor] = None
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(in_features))

    def invalidate_qat_cache(self) -> None:
        self._frozen_dq_cache = None

    def _load_from_state_dict(self, *args, **kwargs):
        self._frozen_dq_cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    @classmethod
    def _get_h32(cls, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        mat = cls._H32_CACHE.get(key)
        if mat is None:
            with torch.inference_mode(False):
                mat = _make_hadamard_matrix(32).to(device=device, dtype=dtype)
            cls._H32_CACHE[key] = mat
        return mat

    def _compute_fake_quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        max_q = 7.0 if self.bits == 4 else 3.0
        wg = w.view(self.out_features, -1, self.group_size)

        if self.hadamard:
            h32 = self._get_h32(w.device, w.dtype)
            w_rot = wg @ h32
        else:
            w_rot = wg

        # ParetoQ learnable clip ratio in [0.55, 1.0] + bit-exact FP16 scale STE matching C++20 runtime
        clip_ratio = 0.55 + 0.45 * torch.sigmoid(self.clip_logit).type_as(w_rot)
        max_abs = w_rot.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        clip_val = (max_abs.type_as(w_rot) * clip_ratio).clamp(min=1e-6)
        scale_raw = (clip_val / max_q).clamp(min=1e-6)
        scale_f16 = scale_raw.to(torch.float16).type_as(scale_raw).clamp(min=1e-6)
        scale = scale_raw + (scale_f16 - scale_raw).detach()

        # LSQ/ParetoQ scale gradient + QuEST trust-region weight gradient
        u = w_rot / scale
        u_clip = torch.clamp(u, -max_q, max_q)
        q_int = torch.round(u_clip)
        q_ste = u_clip + (q_int - u_clip).detach()
        dq_rot = q_ste * scale
        if self.trust_mult > 1.0:
            # Allow trust-band weights in (clip_val, trust_mult * clip_val] to receive STE gradient
            in_band = ((w_rot.detach().abs() > clip_val.detach()) & (w_rot.detach().abs() <= clip_val.detach() * self.trust_mult)).type_as(w_rot)
            ste_rot = dq_rot + (w_rot - w_rot.detach()) * in_band
        else:
            ste_rot = dq_rot

        if self.hadamard:
            # Orthogonal inverse: H_32^T == H_32
            dq = (ste_rot @ h32).view_as(w)
        else:
            dq = ste_rot.view_as(w)
        return dq

    def fake_quant_weight(self) -> torch.Tensor:
        w = self.weight
        if not self.qat_enabled:
            return w
        # Bit-exact cache for genuinely frozen weights (avoids recomputing H_32 rotations on every token/step)
        if (not w.requires_grad) and (not self.clip_logit.requires_grad):
            cached = self._frozen_dq_cache
            if cached is not None and cached.device == w.device and cached.dtype == w.dtype:
                return cached
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.amp.autocast(device_type=w.device.type, enabled=False),
            ):
                dq = self._compute_fake_quant_weight(w).to(dtype=w.dtype).detach()
            self._frozen_dq_cache = dq
            return dq
        return self._compute_fake_quant_weight(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.fake_quant_weight())


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: Optional[torch.device] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0).type_as(x)
        sin = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    else:
        cos = cos.unsqueeze(1).type_as(x)
        sin = sin.unsqueeze(1).type_as(x)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _sinkhorn_knopp_eager(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Project [..., n, n] logits onto the Birkhoff polytope of doubly-stochastic matrices.

    For n=2, the exact infinite-iteration Sinkhorn limit is closed-form via the cross-ratio
    invariant (zero loop overhead, exact row/col sum == 1.0). For n>2, soft-clamped log-domain
    Sinkhorn-Knopp prevents ill-conditioned exp ratios during long runs.
    """
    log_p = 5.0 * torch.tanh(logits.float() / 5.0)
    if log_p.size(-1) == 2 and log_p.size(-2) == 2:
        delta = 0.5 * (log_p[..., 0, 0] + log_p[..., 1, 1] - log_p[..., 0, 1] - log_p[..., 1, 0])
        p = torch.sigmoid(delta)
        q = 1.0 - p
        row0 = torch.stack([p, q], dim=-1)
        row1 = torch.stack([q, p], dim=-1)
        return torch.stack([row0, row1], dim=-2)
    for _ in range(iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    return torch.exp(log_p)


_SINKHORN_COMPILED = None


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    global _SINKHORN_COMPILED
    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if (not is_compiling) and logits.is_cuda and hasattr(torch, "compile") and logits.size(-1) > 2:
        if _SINKHORN_COMPILED is None:
            _SINKHORN_COMPILED = torch.compile(_sinkhorn_knopp_eager, dynamic=True)
        return _SINKHORN_COMPILED(logits, iters)
    return _sinkhorn_knopp_eager(logits, iters)


class SinkhornMHC(nn.Module):
    """DeepSeek mHC (Manifold-Constrained Hyper-Connections) sublayer wrapper.

    Maintains n_streams parallel residual streams [B, T, n, D] while collapsing via
    convex non-negative H_pre to a single 1xD vector BEFORE Attention / FFN so KV-cache
    memory and Attention FLOPs have 0% expansion.
    """

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.mhc_norm = RMSNorm(d_model)
        # Lightweight stream summary projections (in AdamW, tiny parameter footprint)
        self.mhc_proj_pre = nn.Linear(d_model, n_streams, bias=False)
        self.mhc_proj_post = nn.Linear(d_model, n_streams, bias=False)
        self.mhc_proj_res = nn.Linear(d_model, n_streams * n_streams, bias=False)

        # Static biases: near-identity H_res at initialization for rock-solid step-0 stability
        self.mhc_bias_pre = nn.Parameter(torch.zeros(n_streams))
        self.mhc_bias_post = nn.Parameter(torch.zeros(n_streams))
        eye_bias = torch.full((n_streams, n_streams), -2.0)
        eye_bias.fill_diagonal_(3.0)
        self.mhc_bias_res = nn.Parameter(eye_bias)

        # Small dynamic gating scales (DeepSeek mHC paper: 0.01 init)
        self.mhc_alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.mhc_alpha_post = nn.Parameter(torch.tensor(0.01))
        self.mhc_alpha_res = nn.Parameter(torch.tensor(0.01))

        nn.init.zeros_(self.mhc_proj_pre.weight)
        nn.init.zeros_(self.mhc_proj_post.weight)
        nn.init.zeros_(self.mhc_proj_res.weight)

    def collapse_and_mix_weights(
        self, x_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (h_in [B,T,D], h_post [B,T,n], h_res [B,T,n,n])."""
        B, T, n, D = x_streams.shape
        if n == 1:
            ones = torch.ones((B, T, 1), device=x_streams.device, dtype=x_streams.dtype)
            eye = torch.ones((B, T, 1, 1), device=x_streams.device, dtype=x_streams.dtype)
            return x_streams[:, :, 0, :], ones, eye

        # Mean stream summary for lightweight O(D*n^2) routing coefficients
        x_summary = self.mhc_norm(x_streams.mean(dim=2))  # [B, T, D]
        pre_logits = self.mhc_alpha_pre * self.mhc_proj_pre(x_summary) + self.mhc_bias_pre
        h_pre = F.softmax(pre_logits.float(), dim=-1).type_as(x_streams)  # non-negative, sum=1

        post_logits = self.mhc_alpha_post * self.mhc_proj_post(x_summary) + self.mhc_bias_post
        h_post = (2.0 * torch.sigmoid(post_logits.float())).type_as(x_streams)  # [0, 2]

        res_logits = (
            self.mhc_alpha_res * self.mhc_proj_res(x_summary).view(B, T, n, n) + self.mhc_bias_res
        )
        h_res = sinkhorn_knopp(res_logits, iters=self.sinkhorn_iters).type_as(x_streams)

        # Collapse n streams -> single stream 1xD before Attention or FFN (zero einsum dispatch)
        h_in = torch.matmul(h_pre.unsqueeze(-2), x_streams).squeeze(-2)
        return h_in, h_post, h_res

    @staticmethod
    def apply_residual(
        x_streams: torch.Tensor,
        sublayer_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        mixed = torch.matmul(h_res, x_streams)
        scattered = h_post.unsqueeze(-1) * sublayer_out.unsqueeze(-2)
        return mixed + scattered


class BoundaryCausalConv1d(nn.Module):
    """Depthwise causal Conv1d (k=3) that strictly resets taps across audio/BOS boundaries."""

    def __init__(self, d_model: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(
        self,
        x: torch.Tensor,
        reset_mask: Optional[torch.Tensor] = None,
        conv_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply causal depthwise conv with boundary reset.

        Args:
            x: [B, T, D]
            reset_mask: Optional [B, T] bool tensor; True at positions where history must reset
                (e.g. <bos>, <audio_start>, <audio_end>).
            conv_state: Optional [B, D, K-1] streaming cache.
        """
        B, T, D = x.shape
        K = self.kernel_size
        assert K == 3, "BoundaryCausalConv1d currently specialized for k=3"
        w = self.conv.weight.squeeze(1)  # [D, 3]: [w_t-2, w_t-1, w_t]

        if conv_state is None:
            x_prev2_init = torch.zeros((B, 1, D), dtype=x.dtype, device=x.device)
            x_prev1_init = torch.zeros((B, 1, D), dtype=x.dtype, device=x.device)
        else:
            x_prev2_init = conv_state[:, :, 0:1].transpose(1, 2)
            x_prev1_init = conv_state[:, :, 1:2].transpose(1, 2)

        x_full = torch.cat([x_prev2_init, x_prev1_init, x], dim=1)  # [B, T+2, D]
        tap0 = x_full[:, 2 : T + 2, :]  # t
        tap1 = x_full[:, 1 : T + 1, :]  # t-1
        tap2 = x_full[:, 0:T, :]        # t-2

        if reset_mask is not None:
            # If t is a boundary, mask tap1 and tap2; if t-1 is a boundary, mask tap2.
            r0 = reset_mask.bool()
            r1 = F.pad(r0[:, :-1], (1, 0), value=False)
            keep_tap1 = (~r0).unsqueeze(-1).type_as(x)
            keep_tap2 = (~(r0 | r1)).unsqueeze(-1).type_as(x)
            tap1 = tap1 * keep_tap1
            tap2 = tap2 * keep_tap2

        y = tap0 * w[:, 2] + tap1 * w[:, 1] + tap2 * w[:, 0]
        new_state = x_full[:, -2:, :].transpose(1, 2)
        if reset_mask is not None and T > 0:
            # If final emitted token was a reset token, clear older state slot
            last_r = reset_mask[:, -1].bool().view(B, 1, 1)
            new_state = torch.cat(
                [
                    torch.where(last_r, torch.zeros_like(new_state[:, :, 0:1]), new_state[:, :, 0:1]),
                    new_state[:, :, 1:2],
                ],
                dim=2,
            )
        return x + y, new_state


# Deterministic prime multipliers for C++20 bit-exact Engram n-gram hashing
_ENGRAM_PRIMES_A = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F)
_ENGRAM_PRIMES_B = (0x165667B1, 0xD6E8FEB9, 0xA24BAED5, 0x9FB21C65)
_ENGRAM_PRIMES_C = (0x517CC1B7, 0x2545F491, 0x94D049BB, 0xBF58476D)


class EngramPackTable(nn.Module):
    """Per-language-pack O(1) hashed N-gram conditional memory table (DeepSeek Jan 2026).

    Stored read-only inside each .sylp pack (0 dirty RAM via mmap at inference).
    Zero-Init gated residual ensures 0.00% perturbation at initialization.
    """

    def __init__(
        self,
        d_model: int,
        num_buckets: int = 32768,
        engram_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_buckets = num_buckets
        self.engram_dim = engram_dim
        self.num_heads = num_heads
        assert engram_dim % num_heads == 0
        self.head_dim = engram_dim // num_heads

        # 2-gram and 3-gram hash tables packed cleanly for mmap export
        self.engram_table_2g = nn.Embedding(num_buckets, engram_dim)
        self.engram_table_3g = nn.Embedding(num_buckets, engram_dim)
        nn.init.normal_(self.engram_table_2g.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.engram_table_3g.weight, mean=0.0, std=0.02)

        # Context-conditioned key/value gate with Zero-Init scale
        self.engram_k_proj = nn.Linear(engram_dim, d_model, bias=False)
        self.engram_v_proj = nn.Linear(engram_dim, d_model, bias=False)
        self.engram_h_norm = RMSNorm(d_model)
        self.engram_k_norm = RMSNorm(d_model)
        self.engram_alpha = nn.Parameter(torch.zeros(1))

    def _hash_indices(
        self,
        token_ids: torch.Tensor,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute deterministic multi-head 2-gram & 3-gram bucket indices with strict namespace isolation.

        Handles arbitrary T >= 1 (including T=1 incremental KV-cached decode via prev_token_ids [B, 2]).
        """
        B, T = token_ids.shape
        t0 = token_ids.to(torch.int64)
        if prev_token_ids is None:
            prefix = torch.zeros((B, 2), dtype=torch.int64, device=t0.device)
        else:
            prefix = prev_token_ids.to(dtype=torch.int64, device=t0.device)
        t_full = torch.cat([prefix, t0], dim=1)  # [B, T + 2]
        valid_full = (t_full >= BYTE_OFFSET) & (t_full < PHONETIC_START)

        cur = t_full[:, 2 : 2 + T]
        prev1 = t_full[:, 1 : 1 + T]
        prev2 = t_full[:, 0:T]

        valid0 = valid_full[:, 2 : 2 + T]
        valid1 = valid_full[:, 1 : 1 + T]
        valid2 = valid_full[:, 0:T]

        mask_2g = valid0 & valid1
        mask_3g = valid0 & valid1 & valid2

        idx_2g_heads = []
        idx_3g_heads = []
        for h in range(self.num_heads):
            pa = _ENGRAM_PRIMES_A[h % len(_ENGRAM_PRIMES_A)]
            pb = _ENGRAM_PRIMES_B[h % len(_ENGRAM_PRIMES_B)]
            pc = _ENGRAM_PRIMES_C[h % len(_ENGRAM_PRIMES_C)]
            h2 = ((prev1 * pa) ^ (cur * pb)) & 0x7FFFFFFF
            h3 = ((prev2 * pa) ^ (prev1 * pb) ^ (cur * pc)) & 0x7FFFFFFF
            idx_2g_heads.append(h2 % self.num_buckets)
            idx_3g_heads.append(h3 % self.num_buckets)
        return (
            torch.stack(idx_2g_heads, dim=-1),  # [B, T, H]
            torch.stack(idx_3g_heads, dim=-1),  # [B, T, H]
            mask_2g,
            mask_3g,
        )

    def forward(
        self,
        h: torch.Tensor,
        token_ids: torch.Tensor,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return gated Engram delta [B, T, D] (zeros out invalid/phonetic/audio positions)."""
        idx_2g, idx_3g, mask_2g, mask_3g = self._hash_indices(token_ids, prev_token_ids=prev_token_ids)
        B, T, H = idx_2g.shape

        # Gather per-head slice from each hash table
        w2 = self.engram_table_2g.weight.view(self.num_buckets, H, self.head_dim)
        w3 = self.engram_table_3g.weight.view(self.num_buckets, H, self.head_dim)

        head_offsets = torch.arange(H, device=h.device).view(1, 1, H)
        e2 = w2[idx_2g, head_offsets].reshape(B, T, self.engram_dim) * mask_2g.unsqueeze(-1).type_as(h)
        e3 = w3[idx_3g, head_offsets].reshape(B, T, self.engram_dim) * mask_3g.unsqueeze(-1).type_as(h)
        e = (e2 + e3).type_as(h)

        # Context-conditioned scalar gate (DeepSeek Engram Eq. 3-4)
        k = self.engram_k_norm(self.engram_k_proj(e))
        q = self.engram_h_norm(h)
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_model)))
        v = self.engram_v_proj(e)
        any_valid = (mask_2g | mask_3g).unsqueeze(-1).type_as(h)
        return (self.engram_alpha.type_as(h) * gate * v) * any_valid


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN with progressive QuEST QAT."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        group_size: int = 32,
        bits: int = 4,
        hadamard: bool = True,
        trust_mult: float = 1.25,
    ) -> None:
        super().__init__()
        self.w_gate = QuESTLinear(d_model, d_ff, group_size, bits, hadamard, trust_mult)
        self.w_up = QuESTLinear(d_model, d_ff, group_size, bits, hadamard, trust_mult)
        self.w_down = QuESTLinear(d_ff, d_model, group_size, bits, hadamard, trust_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ASRAttentionLoRA(nn.Module):
    """ASR-only low-rank adapters on Decoder Attention (W_Q, W_K, W_V, W_O), strictly bypassed in IME mode.

    Stored exclusively in `.syasr` so `.sybase` and IME typing have 0.000000% drift and 0% IME KV impact.
    """

    def __init__(
        self,
        d_model: int,
        q_dim: int,
        kv_dim: int,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha if alpha > 0.0 else (2.0 * rank))
        self.scale = self.alpha / float(self.rank)
        self.qa = nn.Linear(d_model, self.rank, bias=False)
        self.qb = nn.Linear(self.rank, q_dim, bias=False)
        self.ka = nn.Linear(d_model, self.rank, bias=False)
        self.kb = nn.Linear(self.rank, kv_dim, bias=False)
        self.va = nn.Linear(d_model, self.rank, bias=False)
        self.vb = nn.Linear(self.rank, kv_dim, bias=False)
        self.oa = nn.Linear(q_dim, self.rank, bias=False)
        self.ob = nn.Linear(self.rank, d_model, bias=False)
        for lin_a in (self.qa, self.ka, self.va, self.oa):
            nn.init.kaiming_uniform_(lin_a.weight, a=math.sqrt(5.0))
        for lin_b in (self.qb, self.kb, self.vb, self.ob):
            nn.init.zeros_(lin_b.weight)


class ASRSharedFFNLoRA(nn.Module):
    """ASR-only text-position low-rank adapters on shared_ffn (w_gate, w_up, w_down).

    Strictly gated to `(asr_mode & ~audio_frame_mask)` so IME typing has 0.000000% drift and
    audio frames experience zero modality gradient interference with speech_ffn.
    """

    def __init__(self, d_model: int, d_ff: int, rank: int, alpha: float = 0.0) -> None:
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha if alpha > 0.0 else (2.0 * rank))
        self.scale = self.alpha / float(self.rank)
        self.ga = nn.Linear(d_model, self.rank, bias=False)
        self.gb = nn.Linear(self.rank, d_ff, bias=False)
        self.ua = nn.Linear(d_model, self.rank, bias=False)
        self.ub = nn.Linear(self.rank, d_ff, bias=False)
        self.da = nn.Linear(d_ff, self.rank, bias=False)
        self.db = nn.Linear(self.rank, d_model, bias=False)
        for lin_a in (self.ga, self.ua, self.da):
            nn.init.kaiming_uniform_(lin_a.weight, a=math.sqrt(5.0))
        for lin_b in (self.gb, self.ub, self.db):
            nn.init.zeros_(lin_b.weight)


class EncoderLoRALinear(nn.Module):
    """LoRA wrapper around a frozen encoder `nn.Linear` supporting lossless detached weight merge."""

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        assert isinstance(base_linear, nn.Linear)
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.alpha = float(alpha if alpha > 0.0 else float(rank))
        self.scale = self.alpha / float(self.rank)
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.lora_a = nn.Linear(base_linear.in_features, self.rank, bias=False, device=dev, dtype=dt)
        self.lora_b = nn.Linear(self.rank, base_linear.out_features, bias=False, device=dev, dtype=dt)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_b(self.lora_a(x)) * self.scale
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """Compute `W + scale * (B @ A)` in a detached tensor without mutating live training weights."""
        w = self.base.weight.detach().float()
        dw = (self.lora_b.weight.detach().float() @ self.lora_a.weight.detach().float()) * self.scale
        return (w + dw).to(dtype=self.base.weight.dtype)


def attach_encoder_lora(
    encoder: nn.Module,
    *,
    mid_rank: int = 8,
    mid_alpha: float = 8.0,
    top_rank: int = 16,
    top_alpha: float = 16.0,
) -> list[str]:
    """Freeze 100% of pretrained encoder weights and attach tiered LoRA adapters.

    - `subsampler`, lower layers (`0..n//4-1`), and `ln_post` remain 100% frozen.
    - Mid layers (`n//4..n//2-1`, i.e. L6-L11 on 24L): Q/K/V/O LoRA (`r=mid_rank`).
    - Upper layers (`n//2..n-1`, i.e. L12-L23 on 24L): Q/K/V/O + FC1/FC2 LoRA (`r=top_rank`).
    """
    for p in encoder.parameters():
        p.requires_grad = False
    layers = getattr(encoder, "layers", None)
    assert layers is not None and len(layers) > 0, "Encoder must expose non-empty .layers"
    n_layers = len(layers)
    mid_start = n_layers // 4
    top_start = n_layers // 2
    attached: list[str] = []
    for li, layer in enumerate(layers):
        if li < mid_start:
            continue
        if li < top_start:
            targets = ("q_proj", "k_proj", "v_proj", "o_proj")
            r, a = int(mid_rank), float(mid_alpha)
        else:
            targets = ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2")
            r, a = int(top_rank), float(top_alpha)
        if r <= 0:
            continue
        for attr in targets:
            mod = getattr(layer, attr, None)
            if isinstance(mod, nn.Linear):
                setattr(layer, attr, EncoderLoRALinear(mod, rank=r, alpha=a))
                attached.append(f"layers.{li}.{attr}")
    return attached


def set_encoder_lora_trainable(encoder: nn.Module, trainable: bool) -> None:
    """Toggle ONLY EncoderLoRALinear A/B weights while keeping all base encoder weights 100% frozen."""
    for p in encoder.parameters():
        p.requires_grad = False
    if trainable:
        for mod in encoder.modules():
            if isinstance(mod, EncoderLoRALinear):
                mod.lora_a.weight.requires_grad = True
                mod.lora_b.weight.requires_grad = True


@torch.no_grad()
def export_merged_encoder_state_dict(encoder: nn.Module) -> dict[str, torch.Tensor]:
    """Return a standard CausalAuTEncoder state_dict with LoRA weights losslessly merged (live weights untouched)."""
    lora_prefixes: dict[str, EncoderLoRALinear] = {
        name: mod for name, mod in encoder.named_modules() if isinstance(mod, EncoderLoRALinear)
    }
    if not lora_prefixes:
        return encoder.state_dict()
    merged: dict[str, torch.Tensor] = {}
    for k, v in encoder.state_dict().items():
        handled = False
        for pref, mod in lora_prefixes.items():
            pdot = f"{pref}."
            if k.startswith(pdot):
                suffix = k[len(pdot) :]
                if suffix == "base.weight":
                    merged[f"{pref}.weight"] = mod.merged_weight()
                elif suffix == "base.bias":
                    merged[f"{pref}.bias"] = v.detach().clone()
                handled = True
                break
        if not handled:
            merged[k] = v
    return merged


def extract_encoder_lora_state_dict(encoder: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only EncoderLoRALinear A/B tensors for exact Stage 3 resume."""
    return {
        k: v.detach().cpu().clone()
        for k, v in encoder.state_dict().items()
        if k.endswith(".lora_a.weight") or k.endswith(".lora_b.weight")
    }


def load_encoder_lora_state_dict(encoder: nn.Module, lora_sd: dict[str, torch.Tensor]) -> int:
    """Load saved EncoderLoRALinear A/B tensors into an already-wrapped encoder."""
    sd = encoder.state_dict()
    loaded = 0
    with torch.no_grad():
        for k, v in lora_sd.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))
                loaded += 1
    return loaded


class BaseGQAAttention(nn.Module):
    """Frozen-Base GQA Attention (W_Q, W_K, W_V, W_O 100% inside .sybase; optional ASR-only LoRA in .syasr)."""

    def __init__(self, cfg: SongyanOmniConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.use_qk_norm = cfg.use_qk_norm
        self.use_value_residual = cfg.use_value_residual and (layer_idx > 0)

        self.wq = QuESTLinear(cfg.d_model, cfg.n_heads * cfg.head_dim, cfg.qat_group_size, cfg.qat_bits, cfg.qat_hadamard, cfg.qat_trust_mult)
        self.wk = QuESTLinear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, cfg.qat_group_size, cfg.qat_bits, cfg.qat_hadamard, cfg.qat_trust_mult)
        self.wv = QuESTLinear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, cfg.qat_group_size, cfg.qat_bits, cfg.qat_hadamard, cfg.qat_trust_mult)
        self.wo = QuESTLinear(cfg.n_heads * cfg.head_dim, cfg.d_model, cfg.qat_group_size, cfg.qat_bits, cfg.qat_hadamard, cfg.qat_trust_mult)
        self.speech_lora: Optional[ASRAttentionLoRA] = None

        if self.use_qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        if self.use_value_residual:
            self.v_res_logit = nn.Parameter(torch.zeros(1))

    def attach_speech_lora(self, rank: int, alpha: float = 0.0) -> None:
        if rank > 0 and self.speech_lora is None:
            self.speech_lora = ASRAttentionLoRA(
                d_model=self.d_model,
                q_dim=self.n_heads * self.head_dim,
                kv_dim=self.n_kv_heads * self.head_dim,
                rank=rank,
                alpha=alpha,
            )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        asr_mode: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, _ = x.shape
        use_lora = asr_mode and (self.speech_lora is not None)
        q_lin = self.wq(x)
        k_lin = self.wk(x)
        v_lin = self.wv(x)
        if use_lora:
            sl = self.speech_lora
            assert sl is not None
            q_lin = q_lin + sl.qb(sl.qa(x)) * sl.scale
            k_lin = k_lin + sl.kb(sl.ka(x)) * sl.scale
            v_lin = v_lin + sl.vb(sl.va(x)) * sl.scale
        q = q_lin.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k_lin.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v_lin.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = v

        if self.use_value_residual and v0 is not None:
            alpha = torch.sigmoid(self.v_res_logit).type_as(v)
            v = (1.0 - alpha) * v + alpha * v0

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        past_len = 0 if kv_cache is None else kv_cache[0].size(2)
        if position_ids is None:
            q = apply_rope(q, cos[past_len : past_len + T], sin[past_len : past_len + T])
            k = apply_rope(k, cos[past_len : past_len + T], sin[past_len : past_len + T])
        else:
            pos = position_ids.clamp(min=0, max=cos.size(0) - 1)
            q = apply_rope(q, cos[pos], sin[pos])
            k = apply_rope(k, cos[pos], sin[pos])

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)

        if key_padding_mask is not None:
            # Left-padded batched KV-cache prefill/decode: mask out pad keys strictly.
            total_k = k.size(2)
            if self.n_rep > 1:
                k_att = k.repeat_interleave(self.n_rep, dim=1)
                v_att = v.repeat_interleave(self.n_rep, dim=1)
            else:
                k_att, v_att = k, v
            if kv_cache is None and T > 1:
                causal = torch.tril(torch.ones((T, total_k), dtype=torch.bool, device=q.device))
                mask = causal.unsqueeze(0) & key_padding_mask.unsqueeze(1)
                # Ensure pad query rows attend to themselves so softmax never sees an all-False row.
                mask = mask | torch.eye(T, total_k, dtype=torch.bool, device=q.device).unsqueeze(0)
                out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask.unsqueeze(1))
            elif T == 1:
                out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=key_padding_mask[:, None, None, :])
            else:
                q_pos = torch.arange(past_len, past_len + T, device=q.device).unsqueeze(1)
                k_pos = torch.arange(total_k, device=q.device).unsqueeze(0)
                causal = k_pos <= q_pos
                mask = causal.unsqueeze(0) & key_padding_mask.unsqueeze(1)
                out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask.unsqueeze(1))
        else:
            use_native_gqa = (self.n_rep > 1) and (kv_cache is None or T == 1)
            if use_native_gqa:
                try:
                    out = F.scaled_dot_product_attention(
                        q, k, v, is_causal=(kv_cache is None and T > 1), enable_gqa=True
                    )
                except TypeError:
                    use_native_gqa = False
            if not use_native_gqa:
                if self.n_rep > 1:
                    k_att = k.repeat_interleave(self.n_rep, dim=1)
                    v_att = v.repeat_interleave(self.n_rep, dim=1)
                else:
                    k_att, v_att = k, v

                if kv_cache is None:
                    out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(T > 1))
                elif T == 1:
                    out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
                else:
                    # Multi-token incremental chunk prefill (streaming ASR chunks & librime Trie batches):
                    # query i attends to all cached past keys [0..past_len-1] and new keys [past_len..past_len+i].
                    total_k = k_att.size(2)
                    q_pos = torch.arange(past_len, past_len + T, device=q.device).unsqueeze(1)
                    k_pos = torch.arange(total_k, device=q.device).unsqueeze(0)
                    causal_mask = k_pos <= q_pos  # [T, total_k] bool
                    out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=causal_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        o_out = self.wo(out)
        if use_lora:
            sl = self.speech_lora
            assert sl is not None
            o_out = o_out + sl.ob(sl.oa(out)) * sl.scale
        return o_out, new_kv, v_raw


class TwoTierFP32Router(nn.Module):
    """Permanently-FP32 Modular Language Router with Schema Masking, Global-Batch Balancing, and RPB.

    Each language pack owns its own independent FP32 column vector in `router_cols` and FP32
    scalar bias in `router_biases`, so adding/removing a .sylp pack never touches existing packs.
    """

    def __init__(self, d_model: int, pack_names: Sequence[str], temperature: float = 1.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature
        self.router_cols = nn.ParameterDict()
        self.router_biases = nn.ParameterDict()
        for name in pack_names:
            self.add_pack_column(name, init_bias=0.0)

    def add_pack_column(self, name: str, init_bias: float = 0.0) -> None:
        if name not in self.router_cols:
            col = nn.Parameter(torch.empty(self.d_model, dtype=torch.float32))
            nn.init.normal_(col, mean=0.0, std=0.02)
            self.router_cols[name] = col
            self.router_biases[name] = nn.Parameter(torch.tensor(float(init_bias), dtype=torch.float32))

    def remove_pack_column(self, name: str) -> None:
        if name in self.router_cols:
            del self.router_cols[name]
        if name in self.router_biases:
            del self.router_biases[name]

    def forward(
        self,
        h: torch.Tensor,
        allowed_packs: Optional[Sequence[str]] = None,
        prior_bias: Optional[dict[str, float] | Sequence[dict[str, float]]] = None,
    ) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """Compute FP32 router logits and probabilities over active packs.

        Returns:
            active_names: ordered list of pack names corresponding to last dim
            probs: [B, T, P] float32 routing probabilities
            logits: [B, T, P] float32 raw logits (after optional prior bias, before mask)
        """
        all_names = list(self.router_cols.keys())
        if allowed_packs is not None:
            allowed_set = set(allowed_packs)
            active_names = [n for n in all_names if n in allowed_set]
        else:
            active_names = all_names
        assert active_names, "At least one language pack must be allowed by router mask"

        # Always compute routing dot-products + bias in strict float32
        w_fp32 = torch.stack([self.router_cols[n].float() for n in active_names], dim=-1)  # [D, P]
        b_fp32 = torch.stack([self.router_biases[n].float() for n in active_names], dim=-1)  # [P]
        logits = torch.matmul(h.float(), w_fp32) / self.temperature + b_fp32  # [B, T, P]

        if prior_bias:
            if isinstance(prior_bias, dict):
                bias_vec = torch.tensor(
                    [float(prior_bias.get(n, 0.0)) for n in active_names],
                    device=logits.device,
                    dtype=torch.float32,
                )
                logits = logits + bias_vec
            else:
                # Per-sample router prior bias [B, 1, P] so mixed-language batches match per-item eval routing.
                assert len(prior_bias) == logits.size(0), (
                    f"Per-sample prior_bias length {len(prior_bias)} != batch size {logits.size(0)}"
                )
                bias_mat = torch.tensor(
                    [[float(pb.get(n, 0.0)) for n in active_names] for pb in prior_bias],
                    device=logits.device,
                    dtype=torch.float32,
                ).unsqueeze(1)
                logits = logits + bias_mat

        probs = F.softmax(logits, dim=-1)
        return active_names, probs, logits


class SongyanOmniBlock(nn.Module):
    """Single Transformer block combining mHC, Frozen-Base GQA, Boundary Conv1d, Engram, and Language Packs."""

    def __init__(self, cfg: SongyanOmniConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg

        # Stream-mixing mHC wrappers (single-stream KV collapse)
        self.mhc_attn = SinkhornMHC(cfg.d_model, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)
        self.mhc_ffn = SinkhornMHC(cfg.d_model, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)

        # Frozen .sybase Attention + Boundary Conv1d + Shared FFN
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = BaseGQAAttention(cfg, layer_idx)
        self.conv = BoundaryCausalConv1d(cfg.d_model, cfg.conv_kernel_size) if cfg.use_boundary_conv1d else None

        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.shared_ffn = SwiGLUFFN(
            cfg.d_model, cfg.shared_ffn_dim, cfg.qat_group_size, cfg.qat_bits, cfg.qat_hadamard, cfg.qat_trust_mult
        )

        # Modular .sylp Language Pack FFNs + FP32 Router
        self.router = TwoTierFP32Router(cfg.d_model, cfg.pack_names, cfg.router_temperature)
        self.pack_ffns = nn.ModuleDict()
        for name in cfg.pack_names:
            self.pack_ffns[name] = SwiGLUFFN(
                cfg.d_model, cfg.pack_ffn_dim, cfg.qat_group_size, cfg.qat_bits, cfg.qat_hadamard, cfg.qat_trust_mult
            )

        # Shallow-layer Engram conditional memory per .sylp pack
        self.has_engram = layer_idx in cfg.engram_layers
        self.engram_packs = nn.ModuleDict()
        if self.has_engram:
            for name in cfg.pack_names:
                self.engram_packs[name] = EngramPackTable(
                    cfg.d_model, cfg.engram_num_buckets, cfg.engram_dim, cfg.engram_num_heads
                )

        # Audio-only modality FFN (.syae pack_speech); lazily populated when speech adapter is enabled
        self.speech_ffn: Optional[SwiGLUFFN] = None
        # Text-position ASR-only LoRA on shared_ffn (strictly gated by asr_mode & ~audio_frame_mask)
        self.speech_ffn_lora: Optional[ASRSharedFFNLoRA] = None
        # Teacher-only high-capacity ASR text-position FFN (0 on mobile v10-M/S; strictly gated by asr_mode & ~audio_frame_mask)
        self.speech_text_ffn: Optional[SwiGLUFFN] = None

    def add_language_pack(self, name: str, init_router_bias: float = -1.5) -> None:
        if name not in self.pack_ffns:
            self.pack_ffns[name] = SwiGLUFFN(
                self.cfg.d_model,
                self.cfg.pack_ffn_dim,
                self.cfg.qat_group_size,
                self.cfg.qat_bits,
                self.cfg.qat_hadamard,
                self.cfg.qat_trust_mult,
            )
            self.router.add_pack_column(name, init_bias=init_router_bias)
            if self.has_engram:
                self.engram_packs[name] = EngramPackTable(
                    self.cfg.d_model,
                    self.cfg.engram_num_buckets,
                    self.cfg.engram_dim,
                    self.cfg.engram_num_heads,
                )

    def remove_language_pack(self, name: str) -> None:
        if name in self.pack_ffns:
            del self.pack_ffns[name]
        self.router.remove_pack_column(name)
        if self.has_engram and name in self.engram_packs:
            del self.engram_packs[name]

    def attach_speech_pack(
        self,
        attn_lora_rank: int = 0,
        attn_lora_alpha: float = 0.0,
        ffn_lora_rank: int = 0,
        ffn_lora_alpha: float = 0.0,
        speech_text_ffn_dim: int = 0,
    ) -> None:
        if self.speech_ffn is None:
            self.speech_ffn = SwiGLUFFN(
                self.cfg.d_model,
                self.cfg.speech_pack_ffn_dim,
                self.cfg.qat_group_size,
                self.cfg.qat_bits,
                self.cfg.qat_hadamard,
                self.cfg.qat_trust_mult,
            )
        if attn_lora_rank > 0:
            self.attn.attach_speech_lora(attn_lora_rank, attn_lora_alpha)
        if ffn_lora_rank > 0 and self.speech_ffn_lora is None:
            self.speech_ffn_lora = ASRSharedFFNLoRA(
                d_model=self.cfg.d_model,
                d_ff=self.cfg.shared_ffn_dim,
                rank=ffn_lora_rank,
                alpha=ffn_lora_alpha,
            )
        if speech_text_ffn_dim > 0 and self.speech_text_ffn is None:
            self.speech_text_ffn = SwiGLUFFN(
                self.cfg.d_model,
                int(speech_text_ffn_dim),
                self.cfg.qat_group_size,
                self.cfg.qat_bits,
                self.cfg.qat_hadamard,
                self.cfg.qat_trust_mult,
            )
            # Zero-init w_down so step-0 forward output is bit-exact before SFT begins.
            with torch.no_grad():
                self.speech_text_ffn.w_down.weight.zero_()

    def forward(
        self,
        x_streams: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
        engram_prev_ids: Optional[torch.Tensor] = None,
        boundary_reset_mask: Optional[torch.Tensor] = None,
        audio_frame_mask: Optional[torch.Tensor] = None,
        allowed_packs: Optional[Sequence[str]] = None,
        router_prior_bias: Optional[dict[str, float] | Sequence[dict[str, float]]] = None,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        conv_state: Optional[torch.Tensor] = None,
        v0: Optional[torch.Tensor] = None,
        top_k: int = 1,
        asr_mode: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        # 1. mHC collapse -> Boundary Conv1d -> Frozen-Base GQA Attention (+ optional ASR-only LoRA) -> mHC residual
        h_in, h_post_a, h_res_a = self.mhc_attn.collapse_and_mix_weights(x_streams)
        new_conv_state = conv_state
        if self.conv is not None:
            h_in, new_conv_state = self.conv(h_in, reset_mask=boundary_reset_mask, conv_state=conv_state)
        attn_out, new_kv, v_raw = self.attn(
            self.attn_norm(h_in),
            cos,
            sin,
            kv_cache=kv_cache,
            v0=v0,
            asr_mode=asr_mode,
            position_ids=position_ids,
            key_padding_mask=key_padding_mask,
        )
        x_streams = self.mhc_attn.apply_residual(x_streams, attn_out, h_post_a, h_res_a)

        # 2. mHC collapse -> Shared FFN + Sparse Routed Language Pack FFN (+ Engram / pack_speech) -> mHC residual
        h_f, h_post_f, h_res_f = self.mhc_ffn.collapse_and_mix_weights(x_streams)
        h_norm = self.ffn_norm(h_f)

        if asr_mode and self.speech_ffn_lora is not None:
            fl = self.speech_ffn_lora
            g_lin = self.shared_ffn.w_gate(h_norm)
            u_lin = self.shared_ffn.w_up(h_norm)
            if audio_frame_mask is not None:
                tm = (~audio_frame_mask).unsqueeze(-1).type_as(h_norm)
                g_lin = g_lin + tm * (fl.gb(fl.ga(h_norm)) * fl.scale)
                u_lin = u_lin + tm * (fl.ub(fl.ua(h_norm)) * fl.scale)
                act = F.silu(g_lin) * u_lin
                ffn_out = self.shared_ffn.w_down(act) + tm * (fl.db(fl.da(act)) * fl.scale)
            else:
                g_lin = g_lin + fl.gb(fl.ga(h_norm)) * fl.scale
                u_lin = u_lin + fl.ub(fl.ua(h_norm)) * fl.scale
                act = F.silu(g_lin) * u_lin
                ffn_out = self.shared_ffn.w_down(act) + fl.db(fl.da(act)) * fl.scale
        else:
            ffn_out = self.shared_ffn(h_norm)

        # FP32 Language Router (applied to text tokens; audio frames route exclusively to pack_speech)
        active_names, probs, _logits = self.router(
            h_norm, allowed_packs=allowed_packs, prior_bias=router_prior_bias
        )
        P = len(active_names)
        k_eff = min(top_k, P)
        if k_eff < P:
            top_vals, top_idx = torch.topk(probs, k=k_eff, dim=-1)
            if k_eff == 1:
                # Straight-through unit weight (1.0 forward, exact d(p_top1)/d(logit) backward)
                # so CE loss trains the FP32 router even on unsupervised CSW / speech / punct tokens.
                st_val = top_vals + (1.0 - top_vals).detach()
                sparse_weights = torch.zeros_like(probs).scatter(-1, top_idx, st_val)
            else:
                sparse_weights = torch.zeros_like(probs).scatter(-1, top_idx, top_vals)
                sparse_weights = sparse_weights / sparse_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            sparse_weights = probs

        # If multimodal sequence has audio frames, mask text pack weights to 0 on audio positions
        if audio_frame_mask is not None:
            text_gate = (~audio_frame_mask).unsqueeze(-1).type_as(sparse_weights)
            eff_weights = sparse_weights * text_gate
        else:
            eff_weights = sparse_weights

        B_f, T_f, D_f = h_norm.shape
        if (self.training or B_f >= 2) and P <= 3:
            # Zero-sync branchless MoE dispatch during training AND batched eval/decode
            # (eliminates 48-72x/step cudaStreamSynchronize stalls from torch.nonzero and
            # unlocks full-block torch.compile without graph breaks).
            delta = torch.zeros_like(h_norm)
            for p_idx, pname in enumerate(active_names):
                p_out = self.pack_ffns[pname](h_norm)
                if self.has_engram and token_ids is not None and pname in self.engram_packs:
                    p_out = p_out + self.engram_packs[pname](h_norm, token_ids, prev_token_ids=engram_prev_ids)
                w_p = eff_weights[..., p_idx : p_idx + 1].type_as(h_norm)
                delta = delta + w_p * p_out
            ffn_out = ffn_out + delta
        else:
            flat_h = h_norm.reshape(-1, D_f)
            flat_delta = torch.zeros_like(flat_h)
            for p_idx, pname in enumerate(active_names):
                w_flat = eff_weights[..., p_idx].reshape(-1)  # [B*T] fp32
                nz = torch.nonzero(w_flat > 0, as_tuple=False).squeeze(-1)
                if nz.numel() == 0:
                    continue
                if nz.numel() == flat_h.size(0):
                    p_out = self.pack_ffns[pname](h_norm)
                    if self.has_engram and token_ids is not None and pname in self.engram_packs:
                        p_out = p_out + self.engram_packs[pname](h_norm, token_ids, prev_token_ids=engram_prev_ids)
                    flat_delta = flat_delta + w_flat.unsqueeze(-1).type_as(h_norm) * p_out.reshape(-1, D_f)
                else:
                    # True sparse MoE token dispatch at eval / inference: only compute pack FFN on routed tokens!
                    h_sel = flat_h.index_select(0, nz)
                    p_sel = self.pack_ffns[pname](h_sel)
                    if self.has_engram and token_ids is not None and pname in self.engram_packs:
                        eng_full = self.engram_packs[pname](h_norm, token_ids, prev_token_ids=engram_prev_ids)
                        p_sel = p_sel + eng_full.reshape(-1, D_f).index_select(0, nz)
                    w_sel = w_flat.index_select(0, nz).unsqueeze(-1).type_as(h_norm)
                    flat_delta = flat_delta.index_add(0, nz, w_sel * p_sel)
            ffn_out = ffn_out + flat_delta.view(B_f, T_f, D_f)

        # Audio frames execute pack_speech ONLY (zero interference on text tokens; zero GPU->CPU sync!)
        if audio_frame_mask is not None and self.speech_ffn is not None:
            am = audio_frame_mask.unsqueeze(-1).type_as(h_norm)
            ffn_out = ffn_out + am * self.speech_ffn(h_norm)

        # Teacher-only ASR text-position parallel FFN (strictly bypassed when asr_mode=False -> 0.0% IME drift)
        if asr_mode and self.speech_text_ffn is not None:
            st_out = self.speech_text_ffn(h_norm)
            if audio_frame_mask is not None:
                tm = (~audio_frame_mask).unsqueeze(-1).type_as(h_norm)
                ffn_out = ffn_out + tm * st_out
            else:
                ffn_out = ffn_out + st_out

        x_streams = self.mhc_ffn.apply_residual(x_streams, ffn_out, h_post_f, h_res_f)

        router_stats = {
            "active_names": active_names,
            "probs": probs,  # [B, T, P] fp32 for global-batch balancing & replay margin loss
        }
        return x_streams, new_kv, new_conv_state, v_raw, router_stats


class StreamingMultiLayerAudioAdapter(nn.Module):
    """Streaming in-place Multi-Layer Audio Fusion + FP16 MoE Projector + 25Hz 2x Aux-CTC.

    - Per-tap RMSNorm + top-layer-anchored softmax fusion weights (starts ~97% top layer so
      pretrained ASR features are never diluted at step 0, while smoothly pulling in middle-layer
      tone/burst cues where they reduce loss; 0 extra multi-layer buffers in C++ runtime).
    - 2-expert SwiGLU MoE Projector with FP32 routing maps audio_encoder_dim -> d_model.
    - Asymmetric 2-phase sub-pixel 2x temporal upsampling (12.5 Hz -> 25 Hz) before Tied Aux-CTC
      breaks left/right half-frame symmetry immediately and prevents fast-speech CTC collapse.
    """

    def __init__(self, cfg: SongyanOmniConfig) -> None:
        super().__init__()
        self.num_tap_layers = len(cfg.audio_fusion_layers)
        self.audio_dim = cfg.audio_encoder_dim
        self.d_model = cfg.d_model

        # Per-tap RMSNorm equalizes scale differences between early/mid/top encoder layers
        self.tap_norms = nn.ModuleList(
            [RMSNorm(self.audio_dim, cfg.rms_norm_eps) for _ in range(self.num_tap_layers)]
        )
        # Top-layer-anchored init: softmax([-2.5, ..., -2.5, +2.5]) ~= 98% top layer at step 0
        init_logits = torch.full((self.num_tap_layers,), -2.5, dtype=torch.float32)
        init_logits[-1] = 2.5
        self.fusion_logits = nn.Parameter(init_logits)
        self.fusion_norm = RMSNorm(self.audio_dim, cfg.rms_norm_eps)

        # FP16 MoE Projector (2 SwiGLU experts + FP32 router)
        self.num_experts = cfg.audio_projector_experts
        self.proj_router = nn.Linear(self.audio_dim, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "w_gate": nn.Linear(self.audio_dim, cfg.audio_projector_ffn_dim, bias=False),
                        "w_up": nn.Linear(self.audio_dim, cfg.audio_projector_ffn_dim, bias=False),
                        "w_down": nn.Linear(cfg.audio_projector_ffn_dim, self.d_model, bias=False),
                    }
                )
                for _ in range(self.num_experts)
            ]
        )
        self.out_norm = RMSNorm(self.d_model, cfg.rms_norm_eps)

        # Decoupled 2-phase sub-pixel 2x upsampler (12.5 Hz -> 25 Hz) before Tied Aux-CTC Head
        # Separate MLP neck keeps audio_embeds free for Decoder alignment while preserving -21% fast-speech CTC win.
        self.ctc_neck = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ctc_phase_proj = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        nn.init.normal_(self.ctc_phase_proj.weight, mean=0.0, std=0.02)
        self.ctc_norm = RMSNorm(self.d_model, cfg.rms_norm_eps)
        # Trainable ASR-only control token embeddings for IDs 4..15 (<ctx_start>..<ctc_blank>)
        # and scalar blank logit bias; stored strictly in .syasr (0.000000% drift on IME typing).
        self.asr_ctrl_embeds = nn.Parameter(torch.randn(12, self.d_model) * 0.02)
        self.ctc_blank_bias = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def fuse_encoder_taps(self, tap_features: Sequence[torch.Tensor]) -> torch.Tensor:
        """Streaming in-place normalized weighted sum over selected encoder tap layers [B, T_a, D_a]."""
        assert len(tap_features) == self.num_tap_layers
        weights = F.softmax(self.fusion_logits.float(), dim=0)
        acc = self.tap_norms[0](tap_features[0]) * weights[0].type_as(tap_features[0])
        for i in range(1, self.num_tap_layers):
            acc = acc + self.tap_norms[i](tap_features[i]) * weights[i].type_as(tap_features[i])
        return self.fusion_norm(acc)

    def forward(
        self,
        tap_features: Sequence[torch.Tensor],
        tied_embed_weight: torch.Tensor,
        compute_aux_ctc: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Project multi-layer audio taps to LM space and optionally emit 25Hz Aux-CTC logits.

        Returns:
            audio_embeds: [B, T_a, d_model] (12.5 Hz)
            ctc_logits_25hz: [B, 2*T_a, V=24576] (25 Hz) or None
        """
        fused = self.fuse_encoder_taps(tap_features)  # [B, T_a, D_a]
        # FP32 router for MoE projector
        r_probs = F.softmax(
            F.linear(fused.float(), self.proj_router.weight.float()), dim=-1
        ).type_as(fused)
        proj = torch.zeros(
            (fused.size(0), fused.size(1), self.d_model), device=fused.device, dtype=fused.dtype
        )
        for idx, exp in enumerate(self.experts):
            e_out = exp["w_down"](F.silu(exp["w_gate"](fused)) * exp["w_up"](fused))
            proj = proj + r_probs[..., idx : idx + 1] * e_out
        audio_embeds = self.out_norm(proj)

        ctc_logits = None
        if compute_aux_ctc:
            # Decoupled asymmetric sub-pixel 2x upsample: [B, T_a, D] -> [B, 2*T_a, D]
            B, T_a, D = audio_embeds.shape
            neck = F.silu(self.ctc_neck(audio_embeds))
            phase_delta = self.ctc_phase_proj(neck).view(B, T_a, 2, D)
            up = (neck.unsqueeze(2) + phase_delta).reshape(B, 2 * T_a, D)
            up_n = self.ctc_norm(up)
            ctc_logits = F.linear(up_n, tied_embed_weight)  # [B, 2*T_a, V]
            # Replace frozen untrained CTC_BLANK_ID (15) logit with trainable asr_ctrl_embeds[11] + blank bias.
            blank_w = self.asr_ctrl_embeds[11].type_as(up_n)
            blank_logit = (up_n * blank_w).sum(dim=-1) + self.ctc_blank_bias.type_as(up_n)
            ctc_logits = ctc_logits.clone()
            ctc_logits[..., 15] = blank_logit
        return audio_embeds, ctc_logits


class GlobalBatchBalanceAccumulator:
    """Qwen 2026 Global-Batch MoE Load Balancing compatible with zero-VRAM gradient accumulation.

    Tracks detached global assignment fractions across the full gradient-accumulation window
    (and across steps via EMA), then supplies a detached global fraction weight to each
    micro-batch's differentiable router probabilities so micro-batch `.backward()` frees
    graphs immediately without retaining activations.
    """

    def __init__(self, ema_decay: float = 0.9) -> None:
        self.ema_decay = ema_decay
        self.global_frac_ema: Optional[torch.Tensor] = None
        self.sum_fracs: Optional[torch.Tensor] = None
        self.sum_probs_detached: Optional[torch.Tensor] = None
        self._n_tok_t: Optional[torch.Tensor] = None

    def reset(self) -> None:
        if self.sum_fracs is not None and self._n_tok_t is not None:
            cur_f = (self.sum_fracs / self._n_tok_t.clamp(min=1.0)).detach()
            if self.global_frac_ema is None or self.global_frac_ema.shape != cur_f.shape:
                self.global_frac_ema = cur_f
            else:
                self.global_frac_ema = (
                    self.ema_decay * self.global_frac_ema.to(cur_f.device)
                    + (1.0 - self.ema_decay) * cur_f
                )
        self.sum_fracs = None
        self.sum_probs_detached = None
        self._n_tok_t = None

    def micro_loss_and_accumulate(
        self,
        router_stats_list: Sequence[dict[str, torch.Tensor]],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute differentiable global-weighted balance loss for one micro-batch and update global stats."""
        losses = []
        for st in router_stats_list:
            probs = st["probs"]  # [B, T, P]
            P = probs.size(-1)
            flat = probs.reshape(-1, P)
            top1 = flat.detach().argmax(dim=-1)
            one_hot = F.one_hot(top1, num_classes=P).float()
            if valid_mask is not None:
                # Zero-sync branchless masked reduction (avoids CUDA->CPU sync from boolean indexing flat[m]!)
                m = valid_mask.reshape(-1, 1).float()
                n_tok_t = m.sum()
                f_sum = (one_hot * m).sum(dim=0)
                p_sum = (flat * m).sum(dim=0)
                p_mean = p_sum / n_tok_t.clamp(min=1.0)
                p_det_sum = (flat.detach() * m).sum(dim=0)
                self._n_tok_t = n_tok_t if self._n_tok_t is None else (self._n_tok_t + n_tok_t)
            else:
                f_sum = one_hot.sum(dim=0)
                p_mean = flat.mean(dim=0)
                p_det_sum = flat.detach().sum(dim=0)
                n_tok_t = torch.tensor(float(flat.size(0)), device=flat.device, dtype=torch.float32)
                self._n_tok_t = n_tok_t if self._n_tok_t is None else (self._n_tok_t + n_tok_t)

            if self.sum_fracs is None:
                self.sum_fracs = f_sum
                self.sum_probs_detached = p_det_sum
            else:
                self.sum_fracs = self.sum_fracs + f_sum
                self.sum_probs_detached = self.sum_probs_detached + p_det_sum

            # Use global EMA fraction once available, else running cumulative global fraction
            if self.global_frac_ema is not None and self.global_frac_ema.shape == f_sum.shape:
                f_global = self.global_frac_ema.to(probs.device).detach()
            else:
                f_global = (self.sum_fracs / self._n_tok_t.clamp(min=1.0)).detach()
            losses.append(float(P) * torch.sum(f_global * p_mean))
        if not losses:
            return torch.tensor(0.0)
        return torch.stack(losses).mean()

    # Backwards-compatible helpers for single-batch callers
    def accumulate(
        self,
        router_stats_list: Sequence[dict[str, torch.Tensor]],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> None:
        self._last_loss = self.micro_loss_and_accumulate(router_stats_list, valid_mask=valid_mask)

    def compute_loss(self) -> torch.Tensor:
        return getattr(self, "_last_loss", torch.tensor(0.0))


class SongyanOmniV10(nn.Module):
    """Unified Language-Routed Sparse MoE Foundation Model (IME + ASR)."""

    def __init__(self, cfg: SongyanOmniConfig, with_speech_adapter: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

        self.layers = nn.ModuleList([SongyanOmniBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        # Single scalar logit offset initialized to -ln(V) so self-normalizing Z-loss (log(Z) -> 0)
        # converges without distorting tied embed_tokens geometry (0% change to softmax probs).
        self.lm_head_bias = nn.Parameter(torch.tensor(-math.log(float(cfg.vocab_size)), dtype=torch.float32))

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.speech_adapter: Optional[StreamingMultiLayerAudioAdapter] = None
        self.grad_checkpointing: bool = False
        if with_speech_adapter:
            self.enable_speech_adapter()

    def enable_speech_adapter(
        self,
        attn_lora_rank: Optional[int] = None,
        attn_lora_alpha: Optional[float] = None,
        ffn_lora_rank: Optional[int] = None,
        ffn_lora_alpha: Optional[float] = None,
        speech_text_ffn_dim: Optional[int] = None,
    ) -> None:
        rank = int(self.cfg.speech_attn_lora_rank if attn_lora_rank is None else attn_lora_rank)
        alpha = float(
            (self.cfg.speech_attn_lora_alpha if self.cfg.speech_attn_lora_alpha > 0.0 else 2.0 * rank)
            if attn_lora_alpha is None
            else attn_lora_alpha
        )
        ffn_r = int(self.cfg.speech_ffn_lora_rank if ffn_lora_rank is None else ffn_lora_rank)
        ffn_a = float(
            (self.cfg.speech_ffn_lora_alpha if self.cfg.speech_ffn_lora_alpha > 0.0 else 2.0 * ffn_r)
            if ffn_lora_alpha is None
            else ffn_lora_alpha
        )
        st_dim = int(self.cfg.speech_text_ffn_dim if speech_text_ffn_dim is None else speech_text_ffn_dim)
        self.cfg.speech_attn_lora_rank = rank
        self.cfg.speech_attn_lora_alpha = alpha if rank > 0 else 0.0
        self.cfg.speech_ffn_lora_rank = ffn_r
        self.cfg.speech_ffn_lora_alpha = ffn_a if ffn_r > 0 else 0.0
        self.cfg.speech_text_ffn_dim = st_dim
        if self.speech_adapter is None:
            self.speech_adapter = StreamingMultiLayerAudioAdapter(self.cfg)
            self.init_asr_ctrl_embeds_from_vocab()
        for layer in self.layers:
            layer.attach_speech_pack(
                attn_lora_rank=rank,
                attn_lora_alpha=self.cfg.speech_attn_lora_alpha,
                ffn_lora_rank=ffn_r,
                ffn_lora_alpha=self.cfg.speech_ffn_lora_alpha,
                speech_text_ffn_dim=st_dim,
            )

    @torch.no_grad()
    def init_asr_ctrl_embeds_from_vocab(self) -> None:
        """Scale ASR control embeddings (IDs 4..15) to match trained vocab L2 norm (avoids frozen random outliers)."""
        if self.speech_adapter is None or self.embed_tokens.weight.is_meta:
            return
        w = self.embed_tokens.weight.detach().float()
        hi = min(w.size(0), 22088)
        lo = min(288, hi - 1)
        target_norm = float(w[lo:hi].norm(dim=-1).mean().clamp(min=0.1).item())
        cur = self.speech_adapter.asr_ctrl_embeds.data.float()
        cur_n = cur.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self.speech_adapter.asr_ctrl_embeds.data.copy_((cur / cur_n * target_norm).to(self.speech_adapter.asr_ctrl_embeds.dtype))

    def embed_tokens_for_asr(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup token embeddings using trainable ASR control rows for IDs 4..15 while keeping base vocab frozen."""
        emb = self.embed_tokens(token_ids)
        if self.speech_adapter is None or self.embed_tokens.weight.is_meta:
            return emb
        ctrl_mask = (token_ids >= 4) & (token_ids <= 15)
        if not bool(ctrl_mask.any()):
            return emb
        ctrl_idx = (token_ids - 4).clamp(0, 11)
        ctrl_emb = F.embedding(ctrl_idx, self.speech_adapter.asr_ctrl_embeds.type_as(emb))
        return torch.where(ctrl_mask.unsqueeze(-1), ctrl_emb, emb)

    def add_language_pack(self, name: str) -> None:
        for layer in self.layers:
            layer.add_language_pack(name)
        if name not in self.cfg.pack_names:
            self.cfg.pack_names = tuple(self.cfg.pack_names) + (name,)

    def remove_language_pack(self, name: str) -> None:
        for layer in self.layers:
            layer.remove_language_pack(name)
        self.cfg.pack_names = tuple(p for p in self.cfg.pack_names if p != name)

    def invalidate_qat_caches(self) -> None:
        for m in self.modules():
            if isinstance(m, QuESTLinear):
                m.invalidate_qat_cache()

    def set_qat(self, enabled: bool, bits: Optional[int] = None) -> None:
        """Toggle progressive QuEST QAT across all QuESTLinear layers."""
        for m in self.modules():
            if isinstance(m, QuESTLinear):
                m.qat_enabled = enabled
                if bits is not None:
                    m.bits = bits
                m.invalidate_qat_cache()

    def freeze_base_and_packs(
        self,
        trainable_packs: Sequence[str] = (),
        train_speech: bool = False,
        freeze_speech_ffns: bool = False,
    ) -> None:
        """Freeze .sybase and existing packs so Stage 2 (new pack) or Stage 3 (speech) has 0.00% drift."""
        self.invalidate_qat_caches()
        for p in self.parameters():
            p.requires_grad = False
        trainable_set = set(trainable_packs)
        for layer in self.layers:
            for pname in trainable_set:
                if pname in layer.pack_ffns:
                    for p in layer.pack_ffns[pname].parameters():
                        p.requires_grad = True
                if pname in layer.router.router_cols:
                    layer.router.router_cols[pname].requires_grad = True
                if pname in layer.router.router_biases:
                    layer.router.router_biases[pname].requires_grad = True
                if layer.has_engram and pname in layer.engram_packs:
                    for p in layer.engram_packs[pname].parameters():
                        p.requires_grad = True
            if train_speech and (not freeze_speech_ffns) and layer.speech_ffn is not None:
                for p in layer.speech_ffn.parameters():
                    p.requires_grad = True
            if train_speech and (not freeze_speech_ffns) and layer.speech_text_ffn is not None:
                for p in layer.speech_text_ffn.parameters():
                    p.requires_grad = True
            if train_speech and layer.attn.speech_lora is not None:
                for p in layer.attn.speech_lora.parameters():
                    p.requires_grad = True
            if train_speech and layer.speech_ffn_lora is not None:
                for p in layer.speech_ffn_lora.parameters():
                    p.requires_grad = True
        if train_speech and self.speech_adapter is not None:
            for p in self.speech_adapter.parameters():
                p.requires_grad = True

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        token_ids_for_engram: Optional[torch.Tensor] = None,
        engram_prev_ids: Optional[torch.Tensor] = None,
        boundary_reset_mask: Optional[torch.Tensor] = None,
        audio_frame_mask: Optional[torch.Tensor] = None,
        allowed_packs: Optional[Sequence[str]] = None,
        router_prior_bias: Optional[dict[str, float] | Sequence[dict[str, float]]] = None,
        kv_caches: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        conv_states: Optional[list[Optional[torch.Tensor]]] = None,
        top_k: Optional[int] = None,
        return_logits: bool = True,
        asr_mode: Optional[bool] = None,
        position_ids: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, object]:
        """Unified forward pass for both IME text-only and multimodal ASR sequences."""
        eff_asr_mode = (audio_frame_mask is not None) if asr_mode is None else bool(asr_mode)
        if inputs_embeds is None:
            assert input_ids is not None
            x = self.embed_tokens_for_asr(input_ids) if eff_asr_mode else self.embed_tokens(input_ids)
            if token_ids_for_engram is None:
                token_ids_for_engram = input_ids
            if boundary_reset_mask is None:
                boundary_reset_mask = (
                    (input_ids == BOS_ID) | (input_ids == AUDIO_START_ID) | (input_ids == AUDIO_END_ID)
                )
        else:
            x = inputs_embeds

        B, T, D = x.shape
        # Expand input embedding into n_streams parallel residual streams [B, T, n, D]
        x_streams = x.unsqueeze(2).expand(B, T, self.cfg.mhc_streams, D).contiguous()

        eff_top_k = self.cfg.router_top_k if top_k is None else top_k
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        new_convs: list[Optional[torch.Tensor]] = []
        router_stats_all: list[dict[str, torch.Tensor]] = []
        v0: Optional[torch.Tensor] = None

        use_ckpt = self.grad_checkpointing and self.training and kv_caches is None and conv_states is None
        for i, layer in enumerate(self.layers):
            kv_i = None if kv_caches is None else kv_caches[i]
            conv_i = None if conv_states is None else conv_states[i]
            if use_ckpt:
                _an_box: list[Any] = []
                if i == 0:
                    def _ckpt_l0(
                        _x: torch.Tensor,
                        _layer: SongyanOmniBlock = layer,
                        _box: list[Any] = _an_box,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        xs, _, _, vr, rs = _layer(
                            x_streams=_x,
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            token_ids=token_ids_for_engram,
                            engram_prev_ids=engram_prev_ids,
                            boundary_reset_mask=boundary_reset_mask,
                            audio_frame_mask=audio_frame_mask,
                            allowed_packs=allowed_packs,
                            router_prior_bias=router_prior_bias,
                            kv_cache=None,
                            conv_state=None,
                            v0=None,
                            top_k=eff_top_k,
                            asr_mode=eff_asr_mode,
                            position_ids=position_ids,
                            key_padding_mask=key_padding_mask,
                        )
                        if not _box:
                            _box.append(rs["active_names"])
                        return xs, vr, rs["probs"]

                    x_streams, v_raw, probs_i = torch.utils.checkpoint.checkpoint(
                        _ckpt_l0, x_streams, use_reentrant=False
                    )
                else:
                    def _ckpt_li(
                        _x: torch.Tensor,
                        _v0: torch.Tensor,
                        _layer: SongyanOmniBlock = layer,
                        _box: list[Any] = _an_box,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        xs, _, _, _, rs = _layer(
                            x_streams=_x,
                            cos=self.rope_cos,
                            sin=self.rope_sin,
                            token_ids=token_ids_for_engram,
                            engram_prev_ids=engram_prev_ids,
                            boundary_reset_mask=boundary_reset_mask,
                            audio_frame_mask=audio_frame_mask,
                            allowed_packs=allowed_packs,
                            router_prior_bias=router_prior_bias,
                            kv_cache=None,
                            conv_state=None,
                            v0=_v0,
                            top_k=eff_top_k,
                            asr_mode=eff_asr_mode,
                            position_ids=position_ids,
                            key_padding_mask=key_padding_mask,
                        )
                        if not _box:
                            _box.append(rs["active_names"])
                        return xs, rs["probs"]

                    x_streams, probs_i = torch.utils.checkpoint.checkpoint(
                        _ckpt_li, x_streams, v0, use_reentrant=False
                    )
                    v_raw = None
                new_kv, new_conv = None, None
                r_stats = {"active_names": _an_box[0], "probs": probs_i}
            else:
                x_streams, new_kv, new_conv, v_raw, r_stats = layer(
                    x_streams=x_streams,
                    cos=self.rope_cos,
                    sin=self.rope_sin,
                    token_ids=token_ids_for_engram,
                    engram_prev_ids=engram_prev_ids,
                    boundary_reset_mask=boundary_reset_mask,
                    audio_frame_mask=audio_frame_mask,
                    allowed_packs=allowed_packs,
                    router_prior_bias=router_prior_bias,
                    kv_cache=kv_i,
                    conv_state=conv_i,
                    v0=v0,
                    top_k=eff_top_k,
                    asr_mode=eff_asr_mode,
                    position_ids=position_ids,
                    key_padding_mask=key_padding_mask,
                )
            if i == 0:
                v0 = v_raw
            new_kvs.append(new_kv)
            new_convs.append(new_conv)
            router_stats_all.append(r_stats)

        # Update rolling 2-token Engram history for exact incremental T=1 KV-cached decode parity
        new_engram_prev = None
        if token_ids_for_engram is not None:
            t_eng = token_ids_for_engram.to(torch.int64)
            prev_in = (
                torch.zeros((B, 2), dtype=torch.int64, device=t_eng.device)
                if engram_prev_ids is None
                else engram_prev_ids.to(dtype=torch.int64, device=t_eng.device)
            )
            new_engram_prev = torch.cat([prev_in, t_eng], dim=1)[:, -2:]

        # Collapse final multi-stream state cleanly by stream mean -> RMSNorm -> Tied LM Head
        h_final = self.final_norm(x_streams.mean(dim=2))
        logits = (
            F.linear(h_final, self.embed_tokens.weight) + self.lm_head_bias.type_as(h_final)
            if return_logits
            else None
        )
        return {
            "logits": logits,
            "hidden": h_final,
            "kv_caches": new_kvs,
            "conv_states": new_convs,
            "engram_prev_ids": new_engram_prev,
            "router_stats": router_stats_all,
        }

    def fused_chunked_ce_and_z_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        chunk_size: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory-fused chunked LM-Head + Cross-Entropy + Self-Normalizing Z-loss.

        Avoids materializing `[B*T, V=24576]` FP32 logits in HBM (cuts LM-head VRAM ~10x
        from ~9 GB -> <0.8 GB and computes both CE and log(Z)^2 from a single logsumexp).
        Mathematically bit-equivalent to separate `F.cross_entropy` + `compute_z_loss`.
        """
        from torch.utils.checkpoint import checkpoint as _ckpt

        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_t = targets.reshape(-1)
        valid_mask = flat_t != ignore_index
        denom = valid_mask.float().sum().clamp(min=1.0)
        w_embed = self.embed_tokens.weight
        bias = self.lm_head_bias

        chunk_fn_impl = _get_ce_z_chunk_fn(hidden.is_cuda)

        def _chunk_fn(h_c: torch.Tensor, t_c: torch.Tensor, w_e: torch.Tensor, b_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return chunk_fn_impl(h_c, t_c, w_e, b_s, ignore_index)

        ce_total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        z_total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        n = flat_h.size(0)
        for s0 in range(0, n, chunk_size):
            h_c = flat_h[s0 : s0 + chunk_size]
            t_c = flat_t[s0 : s0 + chunk_size]
            if self.training and torch.is_grad_enabled():
                ce_c, z_c = _ckpt(_chunk_fn, h_c, t_c, w_embed, bias, use_reentrant=False)
            else:
                ce_c, z_c = _chunk_fn(h_c, t_c, w_embed, bias)
            ce_total = ce_total + ce_c
            z_total = z_total + z_c
        return ce_total / denom, z_total / denom

    def compile_blocks(self, *, mode: str = "default") -> bool:
        """In-place torch.compile of every SongyanOmniBlock (preserves exact state_dict keys!)."""
        if not hasattr(torch, "compile"):
            return False
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.cache_size_limit = max(32, int(torch._dynamo.config.cache_size_limit))
        for layer in self.layers:
            layer.compile(mode=mode)
        return True

    @staticmethod
    def compute_z_loss(logits: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Self-normalizing log(Z)^2 penalty for O(1) IME candidate log-prob scoring."""
        lse = torch.logsumexp(logits.float(), dim=-1)
        sq = lse.pow(2)
        if mask is not None:
            m = mask.float()
            return (sq * m).sum() / m.sum().clamp(min=1.0)
        return sq.mean()

    @staticmethod
    def compute_replay_margin_loss(
        router_stats_list: Sequence[dict[str, torch.Tensor]],
        new_pack_name: str,
        replay_mask: torch.Tensor,
        margin: float = 0.02,
    ) -> torch.Tensor:
        """Stage-2 anti-hijack anchor: zero-sync branchless penalty on old-language replay tokens."""
        losses = []
        mf = replay_mask.float()
        denom = mf.sum().clamp(min=1.0)
        for st in router_stats_list:
            names = st["active_names"]
            if new_pack_name not in names:
                continue
            idx = names.index(new_pack_name)
            p_new = st["probs"][..., idx]
            losses.append((F.relu(p_new - margin).pow(2) * mf).sum() / denom)
        if not losses:
            return torch.tensor(0.0, device=replay_mask.device)
        return torch.stack(losses).mean()

    def parameter_summary(self) -> dict[str, int]:
        """Breakdown of parameter counts by artifact boundary (.sybase, .sylp, .syae)."""
        base_p = 0
        pack_p: dict[str, int] = {}
        speech_p = 0
        for name, p in self.named_parameters():
            n = p.numel()
            if (
                "speech_adapter" in name
                or "speech_ffn" in name
                or "speech_text_ffn" in name
                or "speech_lora" in name
            ):
                speech_p += n
            elif (
                ".pack_ffns." in name
                or ".engram_packs." in name
                or ".router.router_cols." in name
                or ".router.router_biases." in name
            ):
                parts = name.split(".")
                for tag in ("pack_ffns", "engram_packs", "router_cols", "router_biases"):
                    if tag in parts:
                        pname = parts[parts.index(tag) + 1]
                        pack_p[pname] = pack_p.get(pname, 0) + n
                        break
            else:
                base_p += n
        out = {"base_params": base_p, "speech_adapter_params": speech_p}
        for k, v in sorted(pack_p.items()):
            out[f"pack_{k}_params"] = v
        out["total_params"] = sum(p.numel() for p in self.parameters())
        return out
