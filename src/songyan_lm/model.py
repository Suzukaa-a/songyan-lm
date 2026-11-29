"""SongyanLM: Dual-Mode Causal Language Model with Native QAT-INT4, Causal Conv1d, QK-Norm & MTP-2.

100% compatible with both:
  - Zero-dependency C++20 + ARM NEON (vdotq_s32 INT4 group-32 & INT8)
  - Apple Neural Engine (Core ML W4A16 block-32 linear quantization)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


class QATInt4Linear(nn.Module):
    """Linear layer with Native Group-wise Symmetric INT4 QAT (Straight-Through Estimator).

    During training: forward uses fake-quantized group-32 INT4 weights ([-7, 7]) so the model
    adapts natively to 4-bit precision; gradients pass straight through to master weights.
    """

    def __init__(self, in_features: int, out_features: int, group_size: int = 32, enabled: bool = True) -> None:
        super().__init__()
        assert in_features % group_size == 0, f"in_features={in_features} must divide group_size={group_size}"
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.qat_enabled = enabled
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def fake_quant_weight(self) -> torch.Tensor:
        w = self.weight
        if not self.qat_enabled:
            return w
        # Group-wise symmetric INT4 in [-7, 7] (safe for signed int4 + ARM NEON / ANE)
        orig_shape = w.shape
        wg = w.view(self.out_features, -1, self.group_size)
        # Compute scale in float32 without gradient through scale
        max_abs = wg.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = (max_abs / 7.0).type_as(w)
        q = torch.clamp(torch.round(wg / scale), -7.0, 7.0)
        dq = (q * scale).view(orig_shape)
        # Straight-Through Estimator (STE)
        return w + (dq - w).detach()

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
    cos = cos.unsqueeze(0).unsqueeze(0).type_as(x)
    sin = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalDepthwiseConv1d(nn.Module):
    """Lightweight Canon/Mamba-style local n-gram mixer (k=3, only 3*d_model params)."""

    def __init__(self, d_model: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False
        )
        # Initialize as near-identity residual so early training is rock-solid
        nn.init.zeros_(self.conv.weight)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, D], conv_state: [B, D, K-1] or None
        B, T, D = x.shape
        xt = x.transpose(1, 2)  # [B, D, T]
        pad_len = self.kernel_size - 1
        if conv_state is None:
            pad = torch.zeros((B, D, pad_len), dtype=xt.dtype, device=xt.device)
        else:
            pad = conv_state
        xt_padded = torch.cat([pad, xt], dim=2)  # [B, D, T + K - 1]
        new_state = xt_padded[:, :, -pad_len:]
        y = self.conv(xt_padded).transpose(1, 2)  # [B, T, D]
        return x + y, new_state


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.use_qk_norm = cfg.use_qk_norm
        self.use_value_residual = cfg.use_value_residual and (layer_idx > 0)

        self.wq = QATInt4Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, cfg.qat_group_size, cfg.use_qat_int4)
        self.wk = QATInt4Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, cfg.qat_group_size, cfg.use_qat_int4)
        self.wv = QATInt4Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, cfg.qat_group_size, cfg.use_qat_int4)
        self.wo = QATInt4Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, cfg.qat_group_size, cfg.use_qat_int4)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        if self.use_value_residual:
            # Sigmoid(0.0) = 0.5 initial blend with layer-0 value tensor (ResFormer)
            self.v_res_logit = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = v

        if self.use_value_residual and v0 is not None:
            alpha = torch.sigmoid(self.v_res_logit).type_as(v)
            v = (1.0 - alpha) * v + alpha * v0

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        if kv_cache is None:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        elif T == 1:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            T_prev = k_exp.shape[2] - T
            mask = torch.ones((T, T_prev + T), dtype=torch.bool, device=q.device)
            mask[:, T_prev:] = torch.tril(torch.ones((T, T), dtype=torch.bool, device=q.device))
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.wo(attn_out), new_cache, v_raw


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = QATInt4Linear(cfg.d_model, cfg.d_ff, cfg.qat_group_size, cfg.use_qat_int4)
        self.w_up = QATInt4Linear(cfg.d_model, cfg.d_ff, cfg.qat_group_size, cfg.use_qat_int4)
        self.w_down = QATInt4Linear(cfg.d_ff, cfg.d_model, cfg.qat_group_size, cfg.use_qat_int4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.use_conv1d = cfg.use_conv1d
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        if self.use_conv1d:
            self.local_conv = CausalDepthwiseConv1d(cfg.d_model, cfg.conv_kernel)
        self.attn = GQAAttention(cfg, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        conv_state: Optional[torch.Tensor] = None,
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        xn = self.attn_norm(x)
        new_conv_state = None
        if self.use_conv1d:
            xn, new_conv_state = self.local_conv(xn, conv_state)
        h, new_cache, v_raw = self.attn(xn, cos, sin, kv_cache, v0=v0)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache, new_conv_state, v_raw


class MTPHead(nn.Module):
    """DeepSeek-V3 style Multi-Token Prediction (MTP-2) training module.

    Predicts token t+2 from concat(RMSNorm(h_t), RMSNorm(emb(x_{t+1}))),
    sharing the main tied LM head. Strengthens multi-char Chinese phrase representations
    during training with zero extra runtime cost in rerank mode.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.h_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.e_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
        self.out_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.h_norm(h), self.e_norm(next_emb)], dim=-1)
        return self.out_norm(h + F.silu(self.proj(z)))


class SongyanLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.mtp_head = MTPHead(cfg) if cfg.use_mtp else None

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        for name, p in self.named_parameters():
            if "local_conv" in name:
                continue  # keep near-identity zero init
            if p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=std)
                if name.endswith(("wo.weight", "w_down.weight")):
                    nn.init.normal_(p, mean=0.0, std=std / math.sqrt(2 * self.cfg.n_layers))

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return F.linear(hidden, self.tok_emb.weight)

    def set_qat_enabled(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QATInt4Linear):
                m.qat_enabled = enabled

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        kv_caches: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        conv_states: Optional[list[Optional[torch.Tensor]]] = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], list[Optional[torch.Tensor]]]:
        _, T = input_ids.shape
        x = self.tok_emb(input_ids)
        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        new_convs: list[Optional[torch.Tensor]] = []
        v0: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.layers):
            cache_i = kv_caches[idx] if kv_caches is not None else None
            conv_i = conv_states[idx] if conv_states is not None else None
            x, new_c, new_cs, v_raw = layer(x, cos, sin, cache_i, conv_i, v0=v0)
            if idx == 0:
                v0 = v_raw
            new_caches.append(new_c)
            new_convs.append(new_cs)
        return self.final_norm(x), new_caches, new_convs

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        sn_weight: float = 0.05,
        mtp_weight: float = 0.25,
        ignore_index: int = 0,
    ) -> dict[str, torch.Tensor]:
        hidden, _, _ = self.forward_hidden(input_ids)
        logits = self.project(hidden)
        out: dict[str, torch.Tensor] = {"logits": logits}
        if targets is not None:
            flat_logits = logits.reshape(-1, self.cfg.vocab_size)
            flat_targets = targets.reshape(-1)
            mask = flat_targets != ignore_index
            ce_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=ignore_index)
            log_z = torch.logsumexp(flat_logits[mask].float(), dim=-1)
            sn_loss = (log_z * log_z).mean()

            total_loss = ce_loss + sn_weight * sn_loss
            if self.mtp_head is not None and targets.shape[1] >= 2:
                # Predict targets[:, 1:] using hidden[:, :-1] + tok_emb(targets[:, :-1])
                next_emb = self.tok_emb(targets[:, :-1])
                mtp_h = self.mtp_head(hidden[:, :-1, :], next_emb)
                mtp_logits = self.project(mtp_h)
                mtp_loss = F.cross_entropy(
                    mtp_logits.reshape(-1, self.cfg.vocab_size),
                    targets[:, 1:].reshape(-1),
                    ignore_index=ignore_index,
                )
                out["mtp_loss"] = mtp_loss
                total_loss = total_loss + mtp_weight * mtp_loss

            out["ce_loss"] = ce_loss
            out["sn_loss"] = sn_loss
            out["loss"] = total_loss
        return out

    @torch.no_grad()
    def score_candidates(
        self,
        context_ids: list[int],
        candidate_token_lists: list[list[int]],
        use_self_norm: bool = True,
        length_norm: bool = False,
    ) -> list[float]:
        device = self.tok_emb.weight.device
        max_ctx = self.cfg.max_seq_len - 32
        ctx = context_ids[-max_ctx:] if len(context_ids) > max_ctx else context_ids
        if not ctx:
            ctx = [1]

        ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)
        ctx_hidden, base_cache, base_conv = self.forward_hidden(ctx_tensor, start_pos=0)
        last_hidden = ctx_hidden[:, -1, :]
        start_pos = len(ctx)
        emb_w = self.tok_emb.weight if self.lm_head is None else self.lm_head.weight
        scores: list[float] = []

        for cand_ids in candidate_token_lists:
            if not cand_ids:
                scores.append(-1e9)
                continue
            avail = self.cfg.max_seq_len - start_pos
            cids = cand_ids[: max(1, avail)]
            total_lp = 0.0

            if use_self_norm:
                total_lp += float(torch.dot(last_hidden[0], emb_w[cids[0]]).item())
            else:
                lp = F.log_softmax(self.project(last_hidden), dim=-1)
                total_lp += float(lp[0, cids[0]].item())

            if len(cids) > 1:
                inp = torch.tensor([cids[:-1]], dtype=torch.long, device=device)
                h_rest, _, _ = self.forward_hidden(inp, kv_caches=base_cache, conv_states=base_conv, start_pos=start_pos)
                if use_self_norm:
                    for j, tid in enumerate(cids[1:]):
                        total_lp += float(torch.dot(h_rest[0, j], emb_w[tid]).item())
                else:
                    lp_rest = F.log_softmax(self.project(h_rest), dim=-1)
                    for j, tid in enumerate(cids[1:]):
                        total_lp += float(lp_rest[0, j, tid].item())

            if length_norm:
                total_lp /= len(cids)
            scores.append(total_lp)
        return scores

    @torch.no_grad()
    def predict_next(
        self,
        context_ids: list[int],
        beam_width: int = 6,
        max_steps: int = 3,
        top_k: int = 6,
        forbid_ids: Optional[set[int]] = None,
    ) -> list[tuple[list[int], float]]:
        device = self.tok_emb.weight.device
        max_ctx = self.cfg.max_seq_len - max_steps - 1
        ctx = context_ids[-max_ctx:] if len(context_ids) > max_ctx else context_ids
        if not ctx:
            ctx = [1]
        forbid = forbid_ids or {0, 1, 2, 3}

        ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)
        h0, cache0, conv0 = self.forward_hidden(ctx_tensor, start_pos=0)
        lp0 = F.log_softmax(self.project(h0[:, -1, :]), dim=-1)[0]
        for fid in forbid:
            lp0[fid] = -1e9

        vals, idxs = torch.topk(lp0, beam_width)
        beams = []
        results: list[tuple[list[int], float]] = []
        for v, tid in zip(vals.tolist(), idxs.tolist()):
            results.append(([tid], v))
            beams.append(([tid], v, cache0, conv0))

        pos = len(ctx)
        for step in range(1, max_steps):
            next_beams = []
            for seq, score, cache, conv in beams:
                inp = torch.tensor([[seq[-1]]], dtype=torch.long, device=device)
                h, new_cache, new_conv = self.forward_hidden(inp, kv_caches=cache, conv_states=conv, start_pos=pos + step - 1)
                lp = F.log_softmax(self.project(h[:, -1, :]), dim=-1)[0]
                for fid in forbid:
                    lp[fid] = -1e9
                v_sub, i_sub = torch.topk(lp, min(3, beam_width))
                for dv, tid in zip(v_sub.tolist(), i_sub.tolist()):
                    new_seq = seq + [tid]
                    new_score = score + dv
                    results.append((new_seq, new_score / (len(new_seq) ** 0.75)))
                    next_beams.append((new_seq, new_score, new_cache, new_conv))
            next_beams.sort(key=lambda x: x[1], reverse=True)
            beams = next_beams[:beam_width]

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
