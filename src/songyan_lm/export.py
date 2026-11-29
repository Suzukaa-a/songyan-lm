"""Export SongyanLM + SongyanTokenizer to mmap-ready .sylm binary format (v1 INT8 & v2 Native QAT-INT4).

Binary layout (little-endian, 64-byte aligned tensor blocks):
  [Header: 128 bytes]
    magic:          4s  b"SYLM"
    version:        u32 (1 = INT8 baseline, 2 = QAT-INT4 + optional Conv1d + QK-Norm)
    vocab_size:     u32
    d_model:        u32
    n_layers:       u32
    n_heads:        u32
    n_kv_heads:     u32
    d_ff:           u32
    max_seq_len:    u32
    flags:          u32
      bit 0 (1):  tied_embeddings
      bit 1 (2):  use_conv1d (k=3 causal depthwise conv per layer)
      bit 2 (4):  use_qk_norm (RMSNorm on Q and K heads)
      bit 3 (8):  quant_int4_g32 (transformer linear layers packed INT4 group-32; tok_emb stays INT8)
    rope_theta:     f32
    rms_norm_eps:   f32
    tok_offset:     u64
    tok_size:       u64
    weights_offset: u64
    conv_kernel:    u32 (default 3)
    qat_group_size: u32 (default 32)
  [Tokenizer blob at tok_offset]
    vocab_size * u16 (byte lengths) + concatenated raw UTF-8 bytes
  [Weights blob at weights_offset, each tensor aligned to 64 bytes]
    1. tok_emb:      INT8 per-row [vocab_size, d_model] + fp32 scales[vocab_size]
    2. For each layer 0..n_layers-1:
       - attn_norm:  fp32[d_model]
       - (if use_conv1d) local_conv: fp32[d_model, conv_kernel]
       - wq, wk, wv, wo: INT4-g32 (if bit 3) else INT8 per-row
       - (if use_qk_norm) q_norm: fp32[head_dim], k_norm: fp32[head_dim]
       - ffn_norm:   fp32[d_model]
       - w_gate, w_up, w_down: INT4-g32 (if bit 3) else INT8 per-row
    3. final_norm:   fp32[d_model]

INT4-g32 packing format (optimized for ARM NEON vdotq_s32):
  For each row of `cols` elements (cols % 32 == 0), split into `n_groups = cols / 32`:
  - Packed data: `rows * (cols / 2)` uint8 bytes.
    For each group of 32 weights w[0..31] quantized to signed int4 q in [-7, 7]:
      Store low 16 weights q[0..15] + 8 in low nibbles of bytes 0..15,
      Store high 16 weights q[16..31] + 8 in high nibbles of bytes 0..15!
      (This layout unpacks 32 weights in TWO single-cycle NEON instructions: vandq_u8 & vshrq_n_u8!)
  - Scales: `rows * n_groups` fp32 (or fp16 -> fp32; using fp32 scales adds only ~0.4 MB and avoids fp16 decode overhead).
"""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import torch

from .config import ModelConfig
from .model import SongyanLM
from .tokenizer import SongyanTokenizer

SYLM_MAGIC = b"SYLM"
HEADER_SIZE = 128
ALIGN = 64

FLAG_TIED_EMB = 1 << 0
FLAG_USE_CONV1D = 1 << 1
FLAG_USE_QK_NORM = 1 << 2
FLAG_QUANT_INT4_G32 = 1 << 3
FLAG_USE_VALUE_RESIDUAL = 1 << 4
FLAG_FP16_SCALES = 1 << 5


def _align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def quantize_per_row_int8(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    w = tensor.detach().float().cpu().numpy()
    assert w.ndim == 2
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def quantize_group32_int4_packed(tensor: torch.Tensor, group_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 INT4 [-7, 7] packed for single-instruction ARM NEON nibble unpack."""
    w = tensor.detach().float().cpu().numpy()
    assert w.ndim == 2 and w.shape[1] % group_size == 0
    rows, cols = w.shape
    n_groups = cols // group_size
    wg = w.reshape(rows, n_groups, group_size)
    max_abs = np.max(np.abs(wg), axis=-1)  # [rows, n_groups]
    scales = np.where(max_abs > 1e-6, max_abs / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(wg / scales[..., None]), -7, 7).astype(np.int16)  # [-7, 7]
    # Shift to unsigned [1, 15] by adding 8 (0..15 fits in 4 bits)
    u = (q + 8).astype(np.uint8)
    # Split each 32-element group into low 16 (u[..., :16]) and high 16 (u[..., 16:])
    lo = u[:, :, :16]
    hi = u[:, :, 16:]
    packed = (lo | (hi << 4)).reshape(rows, cols // 2).astype(np.uint8)
    return packed, scales.reshape(rows * n_groups)


def export_sylm(
    model: SongyanLM,
    tokenizer: SongyanTokenizer,
    out_path: str | Path,
    fp16_scales: bool = True,
) -> dict[str, float]:
    cfg: ModelConfig = model.cfg
    assert tokenizer.vocab_size == cfg.vocab_size

    lengths = np.array([len(b) for b in tokenizer.id_to_bytes], dtype=np.uint16)
    tok_blob = lengths.tobytes() + b"".join(tokenizer.id_to_bytes)
    tok_offset = HEADER_SIZE
    weights_offset = _align_up(tok_offset + len(tok_blob), ALIGN)

    use_v2 = cfg.use_conv1d or cfg.use_qk_norm or cfg.use_qat_int4 or cfg.use_value_residual
    version = 2 if use_v2 else 1
    use_f16_scales = bool(fp16_scales and cfg.use_qat_int4 and version >= 2)

    buf = bytearray()

    def write_aligned(raw: bytes) -> None:
        pad = _align_up(len(buf), ALIGN) - len(buf)
        if pad:
            buf.extend(b"\x00" * pad)
        buf.extend(raw)

    def write_fp32(tensor: torch.Tensor) -> None:
        arr = tensor.detach().float().cpu().numpy().astype(np.float32)
        write_aligned(arr.tobytes())

    def write_qint8(tensor: torch.Tensor) -> None:
        q, scales = quantize_per_row_int8(tensor)
        write_aligned(q.tobytes())
        write_aligned(scales.tobytes())

    def write_linear(tensor: torch.Tensor) -> None:
        if cfg.use_qat_int4:
            packed, scales = quantize_group32_int4_packed(tensor, cfg.qat_group_size)
            write_aligned(packed.tobytes())
            if use_f16_scales:
                write_aligned(scales.astype(np.float16).tobytes())
            else:
                write_aligned(scales.tobytes())
        else:
            write_qint8(tensor)

    # Tied embedding always INT8 for razor-sharp output logits
    write_qint8(model.tok_emb.weight)

    for idx, layer in enumerate(model.layers):
        write_fp32(layer.attn_norm.weight)
        if cfg.use_conv1d:
            # conv.weight shape [d_model, 1, K] -> [d_model, K]
            write_fp32(layer.local_conv.conv.weight.squeeze(1))
        write_linear(layer.attn.wq.weight)
        write_linear(layer.attn.wk.weight)
        write_linear(layer.attn.wv.weight)
        write_linear(layer.attn.wo.weight)
        if cfg.use_qk_norm:
            write_fp32(layer.attn.q_norm.weight)
            write_fp32(layer.attn.k_norm.weight)
        if cfg.use_value_residual and idx > 0:
            alpha = torch.sigmoid(layer.attn.v_res_logit.detach().float())
            write_fp32(alpha)
        write_fp32(layer.ffn_norm.weight)
        write_linear(layer.ffn.w_gate.weight)
        write_linear(layer.ffn.w_up.weight)
        write_linear(layer.ffn.w_down.weight)

    write_fp32(model.final_norm.weight)

    flags = 0
    if cfg.tie_word_embeddings:
        flags |= FLAG_TIED_EMB
    if cfg.use_conv1d:
        flags |= FLAG_USE_CONV1D
    if cfg.use_qk_norm:
        flags |= FLAG_USE_QK_NORM
    if cfg.use_qat_int4:
        flags |= FLAG_QUANT_INT4_G32
    if cfg.use_value_residual:
        flags |= FLAG_USE_VALUE_RESIDUAL
    if use_f16_scales:
        flags |= FLAG_FP16_SCALES

    header = struct.pack(
        "<4sIIIIIIIIIffQQQII",
        SYLM_MAGIC,
        version,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.d_ff,
        cfg.max_seq_len,
        flags,
        cfg.rope_theta,
        cfg.rms_norm_eps,
        tok_offset,
        len(tok_blob),
        weights_offset,
        cfg.conv_kernel,
        cfg.qat_group_size,
    )
    assert len(header) <= HEADER_SIZE
    header = header.ljust(HEADER_SIZE, b"\x00")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        f.write(tok_blob)
        pad = weights_offset - (tok_offset + len(tok_blob))
        if pad:
            f.write(b"\x00" * pad)
        f.write(buf)

    size_mb = out.stat().st_size / (1024 * 1024)
    return {
        "version": version,
        "file_size_bytes": float(out.stat().st_size),
        "file_size_mb": round(size_mb, 3),
        "params": float(cfg.param_count_estimate()),
    }
