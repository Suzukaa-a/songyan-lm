"""Unit tests for consolidated shared primitives in songyan_omni._primitives."""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from songyan_lm import model as lm_model
from songyan_omni import _primitives, model as omni_model, unified_moe
from songyan_omni.qwen3_unified_teacher import SongyanQwen3UnifiedTeacher


# ---------------------------------------------------------------------------
# Reference implementations matching original pre-consolidation behavior
# ---------------------------------------------------------------------------

def _ref_rmsnorm_omni_v10(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.size(-1),), weight.to(x.dtype), eps)
    norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x.float() * norm).type_as(x) * weight


def _ref_rmsnorm_unified_moe(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return y.type_as(x) * weight.type_as(x)


def _ref_rmsnorm_songyan_lm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x.float() * norm).type_as(x) * weight


def _ref_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    if cos.ndim == 2:
        cos_b = cos.unsqueeze(0).unsqueeze(0).type_as(x)
        sin_b = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    else:
        cos_b = cos.unsqueeze(1).type_as(x)
        sin_b = sin.unsqueeze(1).type_as(x)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _ref_filtered_chunked_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_flat = hidden.reshape(-1, hidden.size(-1))
    t_flat = targets.reshape(-1)
    valid = t_flat != ignore_index
    if not valid.any():
        z0 = torch.zeros((), device=hidden.device, dtype=torch.float32)
        return z0, z0
    h_v = h_flat[valid]
    t_v = t_flat[valid]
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
    denom = float(max(1, n_tot))
    return ce_sum / denom, z_sum / denom


def _ref_branchless_chunked_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat_h = hidden.reshape(-1, hidden.size(-1))
    flat_t = targets.reshape(-1)
    valid_mask = flat_t != ignore_index
    denom = valid_mask.float().sum().clamp(min=1.0)
    ce_total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    z_total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for s0 in range(0, flat_h.size(0), chunk_size):
        h_c = flat_h[s0 : s0 + chunk_size]
        t_c = flat_t[s0 : s0 + chunk_size]
        logits_c = F.linear(h_c, weight.to(h_c.dtype)).float() + bias.float()
        lse = torch.logsumexp(logits_c, dim=-1)
        m_c = t_c != ignore_index
        safe_t = torch.where(m_c, t_c, torch.zeros_like(t_c))
        tgt_logit = logits_c.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        mf = m_c.float()
        ce_total = ce_total + ((lse - tgt_logit) * mf).sum()
        z_total = z_total + (lse.pow(2) * mf).sum()
    return ce_total / denom, z_total / denom


# ---------------------------------------------------------------------------
# RMSNorm tests
# ---------------------------------------------------------------------------

def test_rmsnorm_defaults_and_state_dict():
    m_omni = omni_model.RMSNorm(16)
    m_moe = unified_moe.RMSNorm(16)
    m_lm = lm_model.RMSNorm(16)

    assert m_omni.eps == 1e-5
    assert m_moe.eps == 1e-6
    assert m_lm.eps == 1e-5

    for mod in (m_omni, m_moe, m_lm):
        assert isinstance(mod, _primitives.RMSNorm)
        assert list(mod.state_dict().keys()) == ["weight"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_numerical_and_dtype_equivalence(dtype: torch.dtype):
    torch.manual_seed(42)
    x = torch.randn(2, 5, 16, dtype=dtype)
    w = torch.randn(16, dtype=torch.float32)

    m_omni = omni_model.RMSNorm(16)
    m_moe = unified_moe.RMSNorm(16)
    m_lm = lm_model.RMSNorm(16)
    with torch.no_grad():
        m_omni.weight.copy_(w)
        m_moe.weight.copy_(w)
        m_lm.weight.copy_(w)

    y_omni = m_omni(x)
    ref_omni = _ref_rmsnorm_omni_v10(x, w, 1e-5)
    assert y_omni.dtype == ref_omni.dtype
    assert torch.equal(y_omni, ref_omni)

    y_moe = m_moe(x)
    ref_moe = _ref_rmsnorm_unified_moe(x, w, 1e-6)
    assert y_moe.dtype == ref_moe.dtype == dtype
    assert torch.equal(y_moe, ref_moe)

    y_lm = m_lm(x)
    ref_lm = _ref_rmsnorm_songyan_lm(x, w, 1e-5)
    assert y_lm.dtype == ref_lm.dtype == torch.float32
    assert torch.equal(y_lm, ref_lm)


def test_rmsnorm_omni_fallback_without_f_rms_norm(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(7)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    w = torch.randn(16, dtype=torch.float32)

    m_omni = omni_model.RMSNorm(16)
    with torch.no_grad():
        m_omni.weight.copy_(w)

    monkeypatch.delattr(F, "rms_norm", raising=False)
    y = m_omni(x)
    ref = _ref_rmsnorm_songyan_lm(x, w, 1e-5)
    assert y.dtype == ref.dtype == torch.float32
    assert torch.equal(y, ref)


# ---------------------------------------------------------------------------
# Interleaved RoPE tests
# ---------------------------------------------------------------------------

def test_interleaved_rope_reexports_and_parity():
    assert omni_model.precompute_rope_freqs is _primitives.precompute_rope_freqs
    assert lm_model.precompute_rope_freqs is _primitives.precompute_rope_freqs
    assert omni_model.apply_rope is _primitives.apply_rope
    assert lm_model.apply_rope is _primitives.apply_rope

    torch.manual_seed(11)
    head_dim = 16
    seq_len = 8
    cos, sin = _primitives.precompute_rope_freqs(head_dim, seq_len, theta=10000.0)
    assert cos.shape == (seq_len, head_dim // 2)
    assert sin.shape == (seq_len, head_dim // 2)

    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(2, 4, seq_len, head_dim, dtype=dtype)

        # 2D cos/sin: [T, head_dim // 2]
        y2d = _primitives.apply_rope(x, cos, sin)
        ref2d = _ref_interleaved_rope(x, cos, sin)
        assert y2d.dtype == dtype
        assert torch.equal(y2d, ref2d)

        # 3D cos/sin: [B, T, head_dim // 2]
        pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]])
        y3d = _primitives.apply_rope(x, cos[pos], sin[pos])
        ref3d = _ref_interleaved_rope(x, cos[pos], sin[pos])
        assert y3d.dtype == dtype
        assert torch.equal(y3d, ref3d)

    # Confirm unified_moe split-half NeoX RoPE remains untouched and distinct
    u_cos, u_sin = unified_moe._build_rope_cache(seq_len, head_dim, 10000.0, torch.device("cpu"))
    x_fp32 = torch.randn(2, 4, seq_len, head_dim)
    y_interleaved = _primitives.apply_rope(x_fp32, cos, sin)
    y_neox = unified_moe._apply_rope(x_fp32, u_cos, u_sin)
    assert not torch.allclose(y_interleaved, y_neox)


# ---------------------------------------------------------------------------
# Chunked CE + Z-loss tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("h_dtype", "w_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
)
def test_chunked_loss_filtered_and_branchless_parity(h_dtype: torch.dtype, w_dtype: torch.dtype):
    torch.manual_seed(123)
    B, T, D, V = 2, 7, 16, 32
    hidden = torch.randn(B, T, D, dtype=h_dtype)
    targets = torch.randint(0, V, (B, T))
    targets[0, 0] = -100
    targets[1, 3:5] = -100
    weight = torch.randn(V, D, dtype=w_dtype)
    bias = torch.randn(V, dtype=torch.float32)

    # 1. Upfront-filtered eager path (chunk_size=3 forces multiple chunks)
    ce_f, z_f = _primitives.fused_chunked_ce_and_z_loss(
        hidden, targets, weight, bias, ignore_index=-100, chunk_size=3, branchless=False
    )
    ref_ce_f, ref_z_f = _ref_filtered_chunked_loss(
        hidden, targets, weight, bias, ignore_index=-100, chunk_size=3
    )
    assert ce_f.dtype == torch.float32 and z_f.dtype == torch.float32
    assert torch.equal(ce_f, ref_ce_f)
    assert torch.equal(z_f, ref_z_f)

    # 2. Branchless path without and with checkpointing
    for use_ckpt in (False, True):
        h_in = hidden.clone().detach().requires_grad_(True)
        w_in = weight.clone().detach().requires_grad_(True)
        b_in = bias.clone().detach().requires_grad_(True)

        ce_b, z_b = _primitives.fused_chunked_ce_and_z_loss(
            h_in,
            targets,
            w_in,
            b_in,
            ignore_index=-100,
            chunk_size=3,
            branchless=True,
            checkpoint=use_ckpt,
            compile_cuda=False,
        )
        ref_ce_b, ref_z_b = _ref_branchless_chunked_loss(
            hidden, targets, weight, bias, ignore_index=-100, chunk_size=3
        )
        assert ce_b.dtype == torch.float32 and z_b.dtype == torch.float32
        assert torch.equal(ce_b, ref_ce_b)
        assert torch.equal(z_b, ref_z_b)

        # Verify gradients flow cleanly through both uncheckpointed and checkpointed paths
        (ce_b + 1e-4 * z_b).backward()
        assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
        assert w_in.grad is not None and torch.isfinite(w_in.grad).all()
        assert b_in.grad is not None and torch.isfinite(b_in.grad).all()


@pytest.mark.parametrize("branchless", [False, True])
def test_chunked_loss_empty_valid_targets(branchless: bool):
    torch.manual_seed(99)
    hidden = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    targets = torch.full((2, 4), -100, dtype=torch.long)
    weight = torch.randn(16, 8, dtype=torch.float32)
    bias = torch.randn(16, dtype=torch.float32)

    ce, z = _primitives.fused_chunked_ce_and_z_loss(
        hidden,
        targets,
        weight,
        bias,
        ignore_index=-100,
        chunk_size=3,
        branchless=branchless,
    )
    assert ce.dtype == torch.float32 and z.dtype == torch.float32
    assert ce.shape == () and z.shape == ()
    assert ce.item() == 0.0 and z.item() == 0.0


def test_model_delegation_signatures_and_parity():
    expected_params = ["self", "hidden", "targets", "ignore_index", "chunk_size"]
    for cls in (omni_model.SongyanOmniV10, unified_moe.SongyanUnifiedMoE, SongyanQwen3UnifiedTeacher):
        sig = inspect.signature(cls.fused_chunked_ce_and_z_loss)
        assert list(sig.parameters.keys()) == expected_params
        assert sig.parameters["ignore_index"].kind == inspect.Parameter.KEYWORD_ONLY
        assert sig.parameters["ignore_index"].default == -100
        assert sig.parameters["chunk_size"].kind == inspect.Parameter.KEYWORD_ONLY
        assert sig.parameters["chunk_size"].default == 2048

    class _DummyModel(nn.Module):
        def __init__(self, vocab: int, dim: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, dim)
            self.lm_head_bias = nn.Parameter(torch.randn(vocab))

    torch.manual_seed(55)
    dummy = _DummyModel(24, 12)
    dummy.eval()
    hidden = torch.randn(2, 5, 12, dtype=torch.bfloat16)
    targets = torch.randint(0, 24, (2, 5))
    targets[0, 1] = -100

    ce_v10, z_v10 = omni_model.SongyanOmniV10.fused_chunked_ce_and_z_loss(
        dummy, hidden, targets, chunk_size=4
    )
    ref_ce_v10, ref_z_v10 = _ref_branchless_chunked_loss(
        hidden, targets, dummy.embed_tokens.weight, dummy.lm_head_bias, chunk_size=4
    )
    assert torch.equal(ce_v10, ref_ce_v10)
    assert torch.equal(z_v10, ref_z_v10)

    ce_moe, z_moe = unified_moe.SongyanUnifiedMoE.fused_chunked_ce_and_z_loss(
        dummy, hidden, targets, chunk_size=4
    )
    ce_teacher, z_teacher = SongyanQwen3UnifiedTeacher.fused_chunked_ce_and_z_loss(
        dummy, hidden, targets, chunk_size=4
    )
    ref_ce_f, ref_z_f = _ref_filtered_chunked_loss(
        hidden, targets, dummy.embed_tokens.weight, dummy.lm_head_bias, chunk_size=4
    )
    assert torch.equal(ce_moe, ref_ce_f) and torch.equal(z_moe, ref_z_f)
    assert torch.equal(ce_teacher, ref_ce_f) and torch.equal(z_teacher, ref_z_f)
