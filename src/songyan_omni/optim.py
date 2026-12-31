"""Muon + AdamW partitioned optimizer for SongyanOmni v10.

Strict v3.1 partitioning invariant:
  - Muon (Newton-Schulz orthogonalized Nesterov momentum): ONLY internal 2D linear
    projections (split W_Q, W_K, W_V, W_O, shared FFN, language pack FFNs, speech FFN,
    MoE audio projector projections).
  - AdamW: Tied Embedding / LM Head (also Aux-CTC Head), all RMSNorm weights, Conv1d,
    Engram lookup tables & gates, mHC stream parameters, QuEST clip logits, v_res_logit,
    audio layer fusion weights, and permanently-FP32 Router columns.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch
from torch.optim import AdamW, Optimizer


def newton_schulz_5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Jordan / Keller 2024-2025 Muon)."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(dtype=torch.bfloat16 if g.device.type == "cuda" else torch.float32)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


def _newton_schulz_5_batched_eager(g_batch: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz over [N, R, C] identical-shape Muon matrices via bmm."""
    assert g_batch.ndim == 3
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g_batch.to(dtype=torch.bfloat16 if g_batch.device.type == "cuda" else torch.float32)
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2).contiguous()
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1) + eps
    x = x / norms
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(1, 2))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(1, 2)
    return x.to(dtype=g_batch.dtype)


_NS5_BATCHED_COMPILED = None


def newton_schulz_5_batched(g_batch: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    global _NS5_BATCHED_COMPILED
    if g_batch.is_cuda and hasattr(torch, "compile"):
        if _NS5_BATCHED_COMPILED is None:
            _NS5_BATCHED_COMPILED = torch.compile(_newton_schulz_5_batched_eager, dynamic=True)
        return _NS5_BATCHED_COMPILED(g_batch, steps, eps)
    return _newton_schulz_5_batched_eager(g_batch, steps, eps)


class Muon(Optimizer):
    """Moonlight-scaled Muon optimizer for internal 2D hidden linear matrices.

    Uses Kimi/Moonlight RMS scaling `0.2 * sqrt(max(A, B))` so `lr` matches AdamW LR scale
    (`~5e-4` to `1.5e-3`, NEVER Jordan's unscaled `0.02`!).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            # Group 2D parameters by identical (shape, device, dtype) to run ONE batched bmm
            # Newton-Schulz per shape bucket (turns ~312 Python loops into ~5 GPU bmm calls!).
            buckets: dict[tuple[tuple[int, int], torch.device, torch.dtype], list[tuple[torch.Tensor, torch.Tensor]]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"Muon only accepts 2D matrices, got shape {tuple(g.shape)}")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update_in = g.add(buf, alpha=beta) if nesterov else buf
                key = ((int(p.size(0)), int(p.size(1))), p.device, p.dtype)
                buckets.setdefault(key, []).append((p, update_in))

            for (shape_2d, _dev, _dt), items in buckets.items():
                rms_scale = 0.2 * math.sqrt(max(shape_2d[0], shape_2d[1]))
                if len(items) == 1:
                    p, u_in = items[0]
                    orth = newton_schulz_5(u_in, steps=ns_steps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)
                else:
                    stacked = torch.stack([u_in for _, u_in in items], dim=0)
                    orth_b = newton_schulz_5_batched(stacked, steps=ns_steps)
                    p_list = [p for p, _ in items]
                    if wd != 0.0:
                        torch._foreach_mul_(p_list, 1.0 - lr * wd)
                    torch._foreach_add_(p_list, list(orth_b.unbind(0)), alpha=-lr * rms_scale)
        return loss


# Parameter name fragments that MUST stay in AdamW (never Muon).
_ADAMW_ONLY_MARKERS = (
    "embed_tokens",
    "lm_head",
    "ctc_head",
    "router",
    "engram",
    "mhc",
    "conv",
    "norm",
    "clip_logit",
    "v_res_logit",
    "fusion_logits",
    "asr_ctrl_embeds",
    "ctc_blank_bias",
    "speech_lora",
    "speech_ffn_lora",
    "alpha",
    "bias",
)


def partition_muon_adamw_params(
    model: torch.nn.Module,
) -> tuple[list[tuple[str, torch.nn.Parameter]], list[tuple[str, torch.nn.Parameter]], list[tuple[str, torch.nn.Parameter]]]:
    """Partition trainable parameters into (muon_2d, adamw_decay, adamw_nodecay).

    Returns named parameter lists so unit tests can verify exact assignment invariants.
    """
    muon_params: list[tuple[str, torch.nn.Parameter]] = []
    adamw_decay: list[tuple[str, torch.nn.Parameter]] = []
    adamw_nodecay: list[tuple[str, torch.nn.Parameter]] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_adamw_only = any(m in lname for m in _ADAMW_ONLY_MARKERS)
        if (not is_adamw_only) and p.ndim == 2 and min(p.shape) >= 32:
            muon_params.append((name, p))
        elif p.ndim >= 2 and ("embed_tokens" not in lname) and ("engram" not in lname) and ("asr_ctrl_embeds" not in lname):
            adamw_decay.append((name, p))
        else:
            adamw_nodecay.append((name, p))
    return muon_params, adamw_decay, adamw_nodecay


class PartitionedMuonAdamW:
    """Combined scheduler-friendly wrapper holding Moonlight Muon (hidden 2D) + AdamW (embed/router/Engram)."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 1e-3,
        adamw_lr: float = 4e-4,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        engram_lr_mult: float = 5.0,
        lr_mult_fn: Callable[[str], float] | None = None,
    ) -> None:
        muon_named, adamw_dec_named, adamw_nodec_named = partition_muon_adamw_params(model)
        self.muon_names = [n for n, _ in muon_named]
        self.adamw_decay_names = [n for n, _ in adamw_dec_named]
        self.adamw_nodecay_names = [n for n, _ in adamw_nodec_named]

        def _mult(name: str, base: float = 1.0) -> float:
            return base * (float(lr_mult_fn(name)) if lr_mult_fn is not None else 1.0)

        self.optimizers: list[Optimizer] = []
        if muon_named:
            muon_buckets: dict[float, list[torch.nn.Parameter]] = {}
            for n, p in muon_named:
                m = round(_mult(n, 1.0), 6)
                muon_buckets.setdefault(m, []).append(p)
            muon_groups = [
                {"params": ps, "lr": muon_lr * m, "weight_decay": weight_decay, "lr_mult": m}
                for m, ps in sorted(muon_buckets.items())
            ]
            self.muon = Muon(muon_groups, lr=muon_lr, weight_decay=weight_decay)
            self.optimizers.append(self.muon)
        else:
            self.muon = None

        adam_buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
        for n, p in adamw_dec_named:
            key = (float(weight_decay), round(_mult(n, 1.0), 6))
            adam_buckets.setdefault(key, []).append(p)
        for n, p in adamw_nodec_named:
            base_m = float(engram_lr_mult) if "engram_table" in n.lower() else 1.0
            key = (0.0, round(_mult(n, base_m), 6))
            adam_buckets.setdefault(key, []).append(p)
        adam_groups = [
            {"params": ps, "weight_decay": wd, "lr_mult": m}
            for (wd, m), ps in sorted(adam_buckets.items())
        ]
        if adam_groups:
            all_cuda = all(p.is_cuda for grp in adam_groups for p in grp["params"])
            adam_kwargs: dict[str, object] = {"lr": adamw_lr, "betas": betas, "eps": 1e-8}
            if all_cuda:
                adam_kwargs["fused"] = True
            try:
                self.adamw = AdamW(adam_groups, **adam_kwargs)
            except (TypeError, RuntimeError):
                adam_kwargs.pop("fused", None)
                self.adamw = AdamW(adam_groups, **adam_kwargs)
            for g in self.adamw.param_groups:
                g["lr"] = adamw_lr * float(g.get("lr_mult", 1.0))
            self.optimizers.append(self.adamw)
        else:
            self.adamw = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, scale: float, muon_base_lr: float, adamw_base_lr: float) -> None:
        if self.muon is not None:
            for g in self.muon.param_groups:
                g["lr"] = muon_base_lr * float(g.get("lr_mult", 1.0)) * scale
        if self.adamw is not None:
            for g in self.adamw.param_groups:
                g["lr"] = adamw_base_lr * float(g.get("lr_mult", 1.0)) * scale
