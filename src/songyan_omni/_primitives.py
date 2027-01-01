"""Private shared primitives for SongyanOmni and SongyanLM model modules."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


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


def fused_chunked_ce_and_z_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 2048,
    branchless: bool = False,
    checkpoint: bool = False,
    compile_cuda: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient chunked LM-head cross-entropy + log(Z)^2 self-normalization loss.

    Supports two execution modes:
    - ``branchless=False`` (default): filters valid targets upfront with ``valid.any()``
      short-circuiting, casts ``hc.type_as(weight)``, and computes ``F.cross_entropy`` plus
      ``torch.logsumexp(lc, dim=-1).pow(2)``.
    - ``branchless=True``: avoids host syncs by masking per chunk, casts
      ``weight.to(h_c.dtype)``, computes CE and Z-loss from a single ``logsumexp`` via
      ``gather``, and optionally checkpoints chunks during training and uses
      ``torch.compile`` on CUDA.
    """
    flat_h = hidden.reshape(-1, hidden.size(-1))
    flat_t = targets.reshape(-1)

    if branchless:
        valid_mask = flat_t != ignore_index
        denom = valid_mask.float().sum().clamp(min=1.0)
        chunk_fn_impl = _get_ce_z_chunk_fn(hidden.is_cuda) if compile_cuda else _ce_z_chunk_eager

        def _chunk_fn(
            h_c: torch.Tensor,
            t_c: torch.Tensor,
            w_e: torch.Tensor,
            b_s: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return chunk_fn_impl(h_c, t_c, w_e, b_s, ignore_index)

        ce_total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        z_total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        n = flat_h.size(0)
        for s0 in range(0, n, chunk_size):
            h_c = flat_h[s0 : s0 + chunk_size]
            t_c = flat_t[s0 : s0 + chunk_size]
            if checkpoint and torch.is_grad_enabled():
                ce_c, z_c = torch.utils.checkpoint.checkpoint(
                    _chunk_fn, h_c, t_c, weight, bias, use_reentrant=False
                )
            else:
                ce_c, z_c = _chunk_fn(h_c, t_c, weight, bias)
            ce_total = ce_total + ce_c
            z_total = z_total + z_c
        return ce_total / denom, z_total / denom

    valid = flat_t != ignore_index
    if not valid.any():
        z0 = torch.zeros((), device=hidden.device, dtype=torch.float32)
        return z0, z0
    h_v = flat_h[valid]
    t_v = flat_t[valid]
    n_tot = h_v.size(0)
    bias_f = bias.float()

    ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    z_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for s in range(0, n_tot, chunk_size):
        hc = h_v[s : s + chunk_size]
        tc = t_v[s : s + chunk_size]
        lc = F.linear(hc.type_as(weight), weight).float() + bias_f
        ce_sum = ce_sum + F.cross_entropy(lc, tc, reduction="sum")
        z_sum = z_sum + torch.logsumexp(lc, dim=-1).pow(2).sum()
    denom_f = float(max(1, n_tot))
    return ce_sum / denom_f, z_sum / denom_f


class RMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        *,
        use_fused: bool = True,
        cast_weight: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.use_fused = use_fused
        self.cast_weight = cast_weight
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused and hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)
        xf = x.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x)
        w = self.weight.type_as(x) if self.cast_weight else self.weight
        return y * w


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | None = None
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
