"""Binary exporter for SongyanOmni v10 (.sybase, .sypack, .syasr).

Produces 64-byte aligned, zero-copy mmap-ready binary containers with:
  - Magic headers ("SYBS" / "SYPK" / "SYAS") + version + header CRC32
  - Full payload CRC32 and SHA-256 integrity digests
  - 32-byte SHA-256 architecture binding hash (arch_hash / base_arch_hash)
  - Embedded SongyanUnifiedTokenizer v10 blob inside .sybase
  - Exact QuEST (ICLR 2026) H_32 Walsh-Hadamard Q4_G32 / Q3_G32 weight packing
    matching QuESTLinear._compute_fake_quant_weight() in model.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Iterable, Optional, Sequence
import zlib

import numpy as np
import torch

from .config import SongyanOmniConfig
from .model import (
    EngramPackTable,
    QuESTLinear,
    SinkhornMHC,
    SongyanOmniV10,
    SwiGLUFFN,
    _make_hadamard_matrix,
)
from .tokenizer import VOCAB_SIZE, SongyanUnifiedTokenizer

ALIGN = 64

SYBASE_MAGIC = b"SYBS"
SYPACK_MAGIC = b"SYPK"
SYASR_MAGIC = b"SYAS"
FORMAT_VERSION = 1

SYBASE_HEADER_SIZE = 320
SYPACK_HEADER_SIZE = 256
SYASR_HEADER_SIZE = 256
TENSOR_ENTRY_SIZE = 96

# Base header flags
BFLAG_USE_QK_NORM = 1 << 0
BFLAG_USE_VALUE_RESIDUAL = 1 << 1
BFLAG_USE_BOUNDARY_CONV1D = 1 << 2
BFLAG_QAT_HADAMARD = 1 << 3

# Pack header flags
PFLAG_HAS_ENGRAM = 1 << 0
PFLAG_HAS_SYGR = 1 << 1
PFLAG_QAT_HADAMARD = 1 << 2

# ASR header flags
AFLAG_HAS_SPEECH_FFN = 1 << 0
AFLAG_HAS_AUX_CTC = 1 << 1
AFLAG_QAT_HADAMARD = 1 << 2
AFLAG_HAS_ASR_CTRL_EMBEDS = 1 << 3
AFLAG_HAS_ATTN_LORA = 1 << 4
AFLAG_HAS_FFN_LORA = 1 << 5

# Tensor dtypes
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_ROW = 2
DTYPE_Q8_G32 = 3
DTYPE_Q4_G32 = 4
DTYPE_Q3_G32 = 5

# Tensor flags
TFLAG_HADAMARD = 1 << 0
TFLAG_FP32_SCALES = 1 << 1


def _align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def _crc32(data: bytes | bytearray | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def compute_base_arch_hash(cfg: SongyanOmniConfig, salt: bytes = b"") -> bytes:
    """Compute canonical 32-byte SHA-256 hash binding .sypack and .syasr to .sybase."""
    spec = {
        "format": "songyan_omni_v10",
        "vocab_size": int(cfg.vocab_size),
        "d_model": int(cfg.d_model),
        "n_layers": int(cfg.n_layers),
        "n_heads": int(cfg.n_heads),
        "n_kv_heads": int(cfg.n_kv_heads),
        "head_dim": int(cfg.head_dim),
        "shared_ffn_dim": int(cfg.shared_ffn_dim),
        "pack_ffn_dim": int(cfg.pack_ffn_dim),
        "mhc_streams": int(cfg.mhc_streams),
        "mhc_sinkhorn_iters": int(cfg.mhc_sinkhorn_iters),
        "engram_layers": [int(x) for x in cfg.engram_layers],
        "engram_num_buckets": int(cfg.engram_num_buckets),
        "engram_dim": int(cfg.engram_dim),
        "engram_num_heads": int(cfg.engram_num_heads),
        "use_qk_norm": bool(cfg.use_qk_norm),
        "use_value_residual": bool(cfg.use_value_residual),
        "use_boundary_conv1d": bool(cfg.use_boundary_conv1d),
        "conv_kernel_size": int(cfg.conv_kernel_size),
        "rope_theta": round(float(cfg.rope_theta), 4),
        "rms_norm_eps": float(f"{cfg.rms_norm_eps:.8g}"),
        "router_temperature": round(float(cfg.router_temperature), 6),
        "qat_group_size": int(cfg.qat_group_size),
        "qat_bits": int(cfg.qat_bits),
        "qat_hadamard": bool(cfg.qat_hadamard),
    }
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h = hashlib.sha256(payload)
    if salt:
        h.update(salt)
    return h.digest()


def _engram_layer_mask(layers: Sequence[int]) -> int:
    mask = 0
    for idx in layers:
        if idx < 0 or idx >= 64:
            raise ValueError(f"Engram layer index out of bitmask range [0, 63]: {idx}")
        mask |= 1 << int(idx)
    return mask


def quantize_per_row_int8(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    w = tensor.detach().float().cpu().numpy()
    if w.ndim != 2:
        raise ValueError(f"quantize_per_row_int8 expects 2D tensor, got {w.shape}")
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def quantize_group32_int8(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    w = tensor.detach().float().cpu().numpy()
    if w.ndim != 2 or w.shape[1] % 32 != 0:
        raise ValueError(f"quantize_group32_int8 expects 2D tensor with cols % 32 == 0, got {w.shape}")
    rows, cols = w.shape
    n_groups = cols // 32
    wg = w.reshape(rows, n_groups, 32)
    max_abs = np.max(np.abs(wg), axis=-1)
    scale_raw = np.maximum(max_abs / 127.0, 1e-6).astype(np.float32)
    scale_f16 = scale_raw.astype(np.float16)
    scale_eff = np.maximum(scale_f16.astype(np.float32), 1e-6)
    q = np.clip(np.rint(wg / scale_eff[..., None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q.reshape(rows, cols)), np.ascontiguousarray(scale_f16.reshape(rows * n_groups))


def quantize_quest_linear(
    linear: QuESTLinear,
    bits_override: Optional[int] = None,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Quantize a QuESTLinear identically to QuESTLinear._compute_fake_quant_weight().

    Returns: (dtype, tflags, packed_uint8, scales_fp16)
    """
    bits = int(linear.bits if bits_override is None else bits_override)
    if bits not in (3, 4):
        raise ValueError(f"Unsupported QuEST bits: {bits}")
    group_size = int(linear.group_size)
    if group_size != 32:
        raise ValueError(f"Only group_size=32 is supported, got {group_size}")

    w = linear.weight.detach().float().cpu()
    rows, cols = w.shape
    n_groups = cols // group_size
    wg = w.view(rows, n_groups, group_size)

    use_hadamard = bool(linear.hadamard)
    if use_hadamard:
        h32 = _make_hadamard_matrix(32)
        w_rot = wg @ h32
    else:
        w_rot = wg

    # Mirror model.py lines 145-155 exactly (including FP16 scale quantization).
    max_q = 7.0 if bits == 4 else 3.0
    clip_ratio = 0.55 + 0.45 * torch.sigmoid(linear.clip_logit.detach().float().cpu())
    max_abs = w_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    clip_val = (max_abs * clip_ratio).clamp(min=1e-6)
    scale_raw = (clip_val / max_q).clamp(min=1e-6)
    scale_f16_t = scale_raw.to(torch.float16)
    scale_eff = scale_f16_t.float().clamp(min=1e-6)

    q_int = torch.round(torch.clamp(w_rot / scale_eff, -max_q, max_q)).to(torch.int16).numpy()
    scales_f16 = np.ascontiguousarray(scale_f16_t.squeeze(-1).numpy().astype(np.float16).reshape(rows * n_groups))

    tflags = TFLAG_HADAMARD if use_hadamard else 0
    if bits == 4:
        # Shift [-7, 7] -> [1, 15]; low 16 weights in low nibbles, high 16 in high nibbles.
        u = (q_int + 8).astype(np.uint8)
        lo = u[:, :, :16]
        hi = u[:, :, 16:]
        packed = np.ascontiguousarray((lo | (hi << 4)).reshape(rows, cols // 2).astype(np.uint8))
        return DTYPE_Q4_G32, tflags, packed, scales_f16

    # Q3_G32: shift [-3, 3] -> [1, 7] (3 bits each); pack 8 values into 3 bytes -> 12 bytes/group.
    u = (q_int + 4).astype(np.uint32).reshape(rows, n_groups, 4, 8)
    v = (
        u[..., 0]
        | (u[..., 1] << 3)
        | (u[..., 2] << 6)
        | (u[..., 3] << 9)
        | (u[..., 4] << 12)
        | (u[..., 5] << 15)
        | (u[..., 6] << 18)
        | (u[..., 7] << 21)
    )
    b0 = (v & 0xFF).astype(np.uint8)
    b1 = ((v >> 8) & 0xFF).astype(np.uint8)
    b2 = ((v >> 16) & 0xFF).astype(np.uint8)
    packed = np.stack([b0, b1, b2], axis=-1).reshape(rows, n_groups * 12)
    return DTYPE_Q3_G32, tflags, np.ascontiguousarray(packed), scales_f16


class _TensorBuilder:
    """Collects named 64-byte-aligned tensors and serializes directory + data payload."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, int, int, int, int, bytes, bytes]] = []

    def add_raw(
        self,
        name: str,
        dtype: int,
        flags: int,
        rows: int,
        cols: int,
        data: bytes,
        scales: bytes = b"",
    ) -> None:
        raw_name = name.encode("ascii")
        if len(raw_name) >= 48:
            raise ValueError(f"Tensor name exceeds 47 ASCII bytes: {name}")
        self.entries.append((name, dtype, flags, int(rows), int(cols), data, scales))

    def add_fp32(self, name: str, tensor: torch.Tensor) -> None:
        arr = np.ascontiguousarray(tensor.detach().float().cpu().numpy().astype(np.float32))
        if arr.ndim == 0:
            rows, cols = 1, 1
        elif arr.ndim == 1:
            rows, cols = arr.shape[0], 1
        elif arr.ndim == 2:
            rows, cols = arr.shape
        else:
            rows, cols = arr.shape[0], int(np.prod(arr.shape[1:]))
        self.add_raw(name, DTYPE_F32, 0, rows, cols, arr.tobytes())

    def add_fp16(self, name: str, tensor: torch.Tensor) -> None:
        arr = np.ascontiguousarray(tensor.detach().float().cpu().numpy().astype(np.float16))
        if arr.ndim == 1:
            rows, cols = arr.shape[0], 1
        elif arr.ndim == 2:
            rows, cols = arr.shape
        else:
            rows, cols = arr.shape[0], int(np.prod(arr.shape[1:]))
        self.add_raw(name, DTYPE_F16, 0, rows, cols, arr.tobytes())

    def add_matrix(self, name: str, tensor: torch.Tensor, dtype_mode: str) -> None:
        if dtype_mode == "f32":
            self.add_fp32(name, tensor)
        elif dtype_mode == "f16":
            self.add_fp16(name, tensor)
        elif dtype_mode == "q8_row":
            q, scales = quantize_per_row_int8(tensor)
            self.add_raw(name, DTYPE_Q8_ROW, TFLAG_FP32_SCALES, q.shape[0], q.shape[1], q.tobytes(), scales.tobytes())
        elif dtype_mode == "q8_g32":
            q, scales = quantize_group32_int8(tensor)
            self.add_raw(name, DTYPE_Q8_G32, 0, q.shape[0], q.shape[1], q.tobytes(), scales.tobytes())
        else:
            raise ValueError(f"Unsupported matrix dtype_mode: {dtype_mode}")

    def add_quest(self, name: str, linear: QuESTLinear, bits_override: Optional[int] = None) -> None:
        dtype, tflags, packed, scales = quantize_quest_linear(linear, bits_override=bits_override)
        rows, cols = linear.weight.shape
        self.add_raw(name, dtype, tflags, rows, cols, packed.tobytes(), scales.tobytes())

    def add_mhc(self, prefix: str, mhc: SinkhornMHC) -> None:
        self.add_fp32(f"{prefix}.norm", mhc.mhc_norm.weight)
        self.add_fp32(f"{prefix}.proj_pre", mhc.mhc_proj_pre.weight)
        self.add_fp32(f"{prefix}.proj_post", mhc.mhc_proj_post.weight)
        self.add_fp32(f"{prefix}.proj_res", mhc.mhc_proj_res.weight)
        self.add_fp32(f"{prefix}.bias_pre", mhc.mhc_bias_pre)
        self.add_fp32(f"{prefix}.bias_post", mhc.mhc_bias_post)
        self.add_fp32(f"{prefix}.bias_res", mhc.mhc_bias_res)
        alphas = torch.tensor(
            [
                float(mhc.mhc_alpha_pre.detach().float().item()),
                float(mhc.mhc_alpha_post.detach().float().item()),
                float(mhc.mhc_alpha_res.detach().float().item()),
            ],
            dtype=torch.float32,
        )
        self.add_fp32(f"{prefix}.alphas", alphas)

    def add_swiglu(self, prefix: str, ffn: SwiGLUFFN, bits_override: Optional[int] = None) -> None:
        self.add_quest(f"{prefix}.w_gate", ffn.w_gate, bits_override=bits_override)
        self.add_quest(f"{prefix}.w_up", ffn.w_up, bits_override=bits_override)
        self.add_quest(f"{prefix}.w_down", ffn.w_down, bits_override=bits_override)

    def add_engram(
        self,
        prefix: str,
        eng: EngramPackTable,
        table_dtype: str = "q8_row",
        proj_dtype: str = "f16",
    ) -> None:
        self.add_matrix(f"{prefix}.table_2g", eng.engram_table_2g.weight, table_dtype)
        self.add_matrix(f"{prefix}.table_3g", eng.engram_table_3g.weight, table_dtype)
        self.add_matrix(f"{prefix}.k_proj", eng.engram_k_proj.weight, proj_dtype)
        self.add_matrix(f"{prefix}.v_proj", eng.engram_v_proj.weight, proj_dtype)
        self.add_fp32(f"{prefix}.h_norm", eng.engram_h_norm.weight)
        self.add_fp32(f"{prefix}.k_norm", eng.engram_k_norm.weight)
        self.add_fp32(f"{prefix}.alpha", eng.engram_alpha)

    def serialize(self, base_offset: int) -> tuple[bytes, bytes, int, int]:
        """Serialize tensor directory and 64-byte aligned data blob starting at base_offset.

        Returns: (dir_bytes, data_blob, dir_offset, data_start_offset)
        """
        dir_offset = _align_up(base_offset, ALIGN)
        dir_size = len(self.entries) * TENSOR_ENTRY_SIZE
        data_start = _align_up(dir_offset + dir_size, ALIGN)

        data_buf = bytearray()
        dir_buf = bytearray()

        for name, dtype, flags, rows, cols, data, scales in self.entries:
            pad = _align_up(len(data_buf), ALIGN) - len(data_buf)
            if pad:
                data_buf.extend(b"\x00" * pad)
            data_offset = data_start + len(data_buf)
            data_buf.extend(data)

            scales_offset = 0
            if scales:
                pad_s = _align_up(len(data_buf), ALIGN) - len(data_buf)
                if pad_s:
                    data_buf.extend(b"\x00" * pad_s)
                scales_offset = data_start + len(data_buf)
                data_buf.extend(scales)

            name_bytes = name.encode("ascii").ljust(48, b"\x00")
            entry = struct.pack(
                "<48sIIIIQQQQ",
                name_bytes,
                dtype,
                flags,
                rows,
                cols,
                data_offset,
                len(data),
                scales_offset,
                len(scales),
            )
            assert len(entry) == TENSOR_ENTRY_SIZE
            dir_buf.extend(entry)

        return bytes(dir_buf), bytes(data_buf), dir_offset, data_start


def _serialize_tokenizer(tokenizer: SongyanUnifiedTokenizer) -> bytes:
    if tokenizer.vocab_size != VOCAB_SIZE:
        raise ValueError(f"Expected vocab_size={VOCAB_SIZE}, got {tokenizer.vocab_size}")
    lengths = np.array([len(b) for b in tokenizer.id_to_bytes], dtype=np.uint16)
    return lengths.tobytes() + b"".join(tokenizer.id_to_bytes)


def _pack_pack_tensors(
    tb: _TensorBuilder,
    model: SongyanOmniV10,
    pack_name: str,
    prefix: str,
    engram_table_dtype: str = "q8_row",
    engram_proj_dtype: str = "f16",
    bits_override: Optional[int] = None,
) -> None:
    cfg = model.cfg
    for l_idx, layer in enumerate(model.layers):
        if pack_name not in layer.pack_ffns:
            raise KeyError(f"Language pack '{pack_name}' not found in layer {l_idx}")
        lp = f"{prefix}L{l_idx}"
        tb.add_swiglu(f"{lp}.ffn", layer.pack_ffns[pack_name], bits_override=bits_override)
        tb.add_fp32(f"{lp}.router_col", layer.router.router_cols[pack_name])
        tb.add_fp32(f"{lp}.router_bias", layer.router.router_biases[pack_name])
        if layer.has_engram and pack_name in layer.engram_packs:
            tb.add_engram(
                f"{lp}.engram",
                layer.engram_packs[pack_name],
                table_dtype=engram_table_dtype,
                proj_dtype=engram_proj_dtype,
            )


def _write_with_header(out_path: str | Path, header_no_crc: bytes, payload: bytes) -> dict[str, object]:
    """Patch header_crc32 at byte offset 12, then write header + payload atomically."""
    header_crc = _crc32(header_no_crc)
    header = header_no_crc[:12] + struct.pack("<I", header_crc) + header_no_crc[16:]
    assert len(header) == len(header_no_crc)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        f.write(payload)

    fsize = out.stat().st_size
    return {
        "path": str(out),
        "file_size_bytes": fsize,
        "file_size_mb": round(fsize / (1024.0 * 1024.0), 3),
        "header_crc32": f"{header_crc:08x}",
    }


def export_sybase(
    model: SongyanOmniV10,
    tokenizer: SongyanUnifiedTokenizer,
    out_path: str | Path,
    *,
    embedded_packs: Sequence[str] = (),
    embed_dtype: str = "q8_row",
    engram_table_dtype: str = "q8_row",
    engram_proj_dtype: str = "f16",
    bits_override: Optional[int] = None,
    arch_salt: bytes = b"",
) -> dict[str, object]:
    """Export frozen SongyanOmniV10 base backbone (+ optional embedded packs + tokenizer) to .sybase."""
    cfg = model.cfg
    if len(embedded_packs) > 4:
        raise ValueError(f"At most 4 embedded packs supported in .sybase, got {len(embedded_packs)}")
    for pname in embedded_packs:
        if len(pname.encode("ascii")) >= 12:
            raise ValueError(f"Embedded pack name too long (>=12 chars): {pname}")

    arch_hash = compute_base_arch_hash(cfg, salt=arch_salt)
    tok_blob = _serialize_tokenizer(tokenizer)
    tok_offset = SYBASE_HEADER_SIZE

    tb = _TensorBuilder()
    tb.add_matrix("embed_tokens", model.embed_tokens.weight, embed_dtype)
    tb.add_fp32("final_norm", model.final_norm.weight)

    for l_idx, layer in enumerate(model.layers):
        lp = f"L{l_idx}"
        tb.add_mhc(f"{lp}.mhc_a", layer.mhc_attn)
        tb.add_mhc(f"{lp}.mhc_f", layer.mhc_ffn)
        if cfg.use_boundary_conv1d and layer.conv is not None:
            tb.add_fp32(f"{lp}.conv", layer.conv.conv.weight.squeeze(1))
        tb.add_fp32(f"{lp}.attn_norm", layer.attn_norm.weight)
        tb.add_quest(f"{lp}.attn.wq", layer.attn.wq, bits_override=bits_override)
        tb.add_quest(f"{lp}.attn.wk", layer.attn.wk, bits_override=bits_override)
        tb.add_quest(f"{lp}.attn.wv", layer.attn.wv, bits_override=bits_override)
        tb.add_quest(f"{lp}.attn.wo", layer.attn.wo, bits_override=bits_override)
        if cfg.use_qk_norm:
            tb.add_fp32(f"{lp}.attn.q_norm", layer.attn.q_norm.weight)
            tb.add_fp32(f"{lp}.attn.k_norm", layer.attn.k_norm.weight)
        if cfg.use_value_residual and l_idx > 0:
            alpha = torch.sigmoid(layer.attn.v_res_logit.detach().float())
            tb.add_fp32(f"{lp}.attn.v_res_alpha", alpha)
        tb.add_fp32(f"{lp}.ffn_norm", layer.ffn_norm.weight)
        tb.add_swiglu(f"{lp}.sh_ffn", layer.shared_ffn, bits_override=bits_override)

    for p_idx, pname in enumerate(embedded_packs):
        _pack_pack_tensors(
            tb,
            model,
            pname,
            prefix=f"P{p_idx}.",
            engram_table_dtype=engram_table_dtype,
            engram_proj_dtype=engram_proj_dtype,
            bits_override=bits_override,
        )

    dir_bytes, data_blob, dir_offset, data_start = tb.serialize(tok_offset + len(tok_blob))

    payload = bytearray()
    payload.extend(tok_blob)
    payload.extend(b"\x00" * (dir_offset - (tok_offset + len(tok_blob))))
    payload.extend(dir_bytes)
    payload.extend(b"\x00" * (data_start - (dir_offset + len(dir_bytes))))
    payload.extend(data_blob)

    total_file_size = SYBASE_HEADER_SIZE + len(payload)
    payload_crc32 = _crc32(payload)
    payload_sha256 = hashlib.sha256(payload).digest()

    flags = 0
    if cfg.use_qk_norm:
        flags |= BFLAG_USE_QK_NORM
    if cfg.use_value_residual:
        flags |= BFLAG_USE_VALUE_RESIDUAL
    if cfg.use_boundary_conv1d:
        flags |= BFLAG_USE_BOUNDARY_CONV1D
    if cfg.qat_hadamard:
        flags |= BFLAG_QAT_HADAMARD

    eff_bits = int(cfg.qat_bits if bits_override is None else bits_override)
    tier_bytes = cfg.tier.encode("ascii")[:15].ljust(16, b"\x00")
    pack_names_blob = b"".join(
        (embedded_packs[i].encode("ascii")[:11] if i < len(embedded_packs) else b"").ljust(12, b"\x00")
        for i in range(4)
    )
    assert len(pack_names_blob) == 48

    header_core = struct.pack(
        "<4sIIIQII32s32s18IQffffIIQQQQ16s48s",
        SYBASE_MAGIC,
        FORMAT_VERSION,
        SYBASE_HEADER_SIZE,
        0,  # header_crc32 placeholder
        total_file_size,
        payload_crc32,
        flags,
        arch_hash,
        payload_sha256,
        int(cfg.vocab_size),
        int(cfg.d_model),
        int(cfg.n_layers),
        int(cfg.n_heads),
        int(cfg.n_kv_heads),
        int(cfg.head_dim),
        int(cfg.shared_ffn_dim),
        int(cfg.pack_ffn_dim),
        int(cfg.max_seq_len),
        int(cfg.mhc_streams),
        int(cfg.mhc_sinkhorn_iters),
        int(cfg.conv_kernel_size),
        int(cfg.qat_group_size),
        eff_bits,
        int(cfg.router_top_k),
        int(cfg.engram_num_buckets),
        int(cfg.engram_dim),
        int(cfg.engram_num_heads),
        _engram_layer_mask(cfg.engram_layers),
        float(cfg.rope_theta),
        float(cfg.rms_norm_eps),
        float(cfg.router_temperature),
        float(model.lm_head_bias.detach().float().item()),
        len(embedded_packs),
        len(tb.entries),
        tok_offset,
        len(tok_blob),
        dir_offset,
        len(dir_bytes),
        tier_bytes,
        pack_names_blob,
    )
    assert len(header_core) <= SYBASE_HEADER_SIZE, f"Header overflow: {len(header_core)}"
    header_no_crc = header_core.ljust(SYBASE_HEADER_SIZE, b"\x00")

    meta = _write_with_header(out_path, header_no_crc, bytes(payload))
    meta["arch_hash_hex"] = arch_hash.hex()
    meta["payload_sha256_hex"] = payload_sha256.hex()
    meta["num_tensors"] = len(tb.entries)
    meta["embedded_packs"] = list(embedded_packs)
    return meta


def export_sypack(
    model: SongyanOmniV10,
    pack_name: str,
    out_path: str | Path,
    *,
    base_arch_hash: Optional[bytes] = None,
    engram_table_dtype: str = "q8_row",
    engram_proj_dtype: str = "f16",
    bits_override: Optional[int] = None,
    sygr_blob: bytes = b"",
    arch_salt: bytes = b"",
) -> dict[str, object]:
    """Export one modular language pack (FFN + FP32 Router col/bias + Engram + optional .sygr) to .sypack."""
    cfg = model.cfg
    if not pack_name or len(pack_name.encode("ascii")) >= 32:
        raise ValueError(f"Invalid pack_name: {pack_name!r}")
    if base_arch_hash is None:
        base_arch_hash = compute_base_arch_hash(cfg, salt=arch_salt)
    if len(base_arch_hash) != 32:
        raise ValueError("base_arch_hash must be 32 bytes")

    tb = _TensorBuilder()
    _pack_pack_tensors(
        tb,
        model,
        pack_name,
        prefix="",
        engram_table_dtype=engram_table_dtype,
        engram_proj_dtype=engram_proj_dtype,
        bits_override=bits_override,
    )

    sygr_offset = 0
    cursor = SYPACK_HEADER_SIZE
    payload = bytearray()
    if sygr_blob:
        sygr_offset = SYPACK_HEADER_SIZE
        payload.extend(sygr_blob)
        cursor += len(sygr_blob)

    dir_bytes, data_blob, dir_offset, data_start = tb.serialize(cursor)
    payload.extend(b"\x00" * (dir_offset - cursor))
    payload.extend(dir_bytes)
    payload.extend(b"\x00" * (data_start - (dir_offset + len(dir_bytes))))
    payload.extend(data_blob)

    total_file_size = SYPACK_HEADER_SIZE + len(payload)
    payload_crc32 = _crc32(payload)
    payload_sha256 = hashlib.sha256(payload).digest()

    has_engram = any(layer.has_engram and pack_name in layer.engram_packs for layer in model.layers)
    flags = 0
    if has_engram:
        flags |= PFLAG_HAS_ENGRAM
    if sygr_blob:
        flags |= PFLAG_HAS_SYGR
    if cfg.qat_hadamard:
        flags |= PFLAG_QAT_HADAMARD

    eff_bits = int(cfg.qat_bits if bits_override is None else bits_override)
    pname_bytes = pack_name.encode("ascii").ljust(32, b"\x00")

    header_core = struct.pack(
        "<4sIIIQII32s32s32s8IQIIQQQQ",
        SYPACK_MAGIC,
        FORMAT_VERSION,
        SYPACK_HEADER_SIZE,
        0,  # header_crc32 placeholder
        total_file_size,
        payload_crc32,
        flags,
        base_arch_hash,
        payload_sha256,
        pname_bytes,
        int(cfg.d_model),
        int(cfg.n_layers),
        int(cfg.pack_ffn_dim),
        int(cfg.qat_group_size),
        eff_bits,
        int(cfg.engram_num_buckets),
        int(cfg.engram_dim),
        int(cfg.engram_num_heads),
        _engram_layer_mask(cfg.engram_layers) if has_engram else 0,
        len(tb.entries),
        0,
        dir_offset,
        len(dir_bytes),
        sygr_offset,
        len(sygr_blob),
    )
    assert len(header_core) <= SYPACK_HEADER_SIZE, f"Header overflow: {len(header_core)}"
    header_no_crc = header_core.ljust(SYPACK_HEADER_SIZE, b"\x00")

    meta = _write_with_header(out_path, header_no_crc, bytes(payload))
    meta["pack_name"] = pack_name
    meta["base_arch_hash_hex"] = base_arch_hash.hex()
    meta["payload_sha256_hex"] = payload_sha256.hex()
    meta["num_tensors"] = len(tb.entries)
    return meta


def export_syasr(
    model: SongyanOmniV10,
    out_path: str | Path,
    *,
    base_arch_hash: Optional[bytes] = None,
    projector_dtype: str = "f16",
    bits_override: Optional[int] = None,
    arch_salt: bytes = b"",
) -> dict[str, object]:
    """Export Speech Adapter (Multi-Layer Fusion + MoE Projector + 25Hz Aux-CTC) & per-layer speech_ffn to .syasr."""
    cfg = model.cfg
    if model.speech_adapter is None:
        raise ValueError("Model does not have speech_adapter enabled; call model.enable_speech_adapter() first")
    if base_arch_hash is None:
        base_arch_hash = compute_base_arch_hash(cfg, salt=arch_salt)
    if len(base_arch_hash) != 32:
        raise ValueError("base_arch_hash must be 32 bytes")
    if len(cfg.audio_fusion_layers) > 8:
        raise ValueError(f"At most 8 audio fusion tap layers supported, got {len(cfg.audio_fusion_layers)}")

    sa = model.speech_adapter
    tb = _TensorBuilder()

    for i, tn in enumerate(sa.tap_norms):
        tb.add_fp32(f"sa.tap_norm.{i}", tn.weight)
    tb.add_fp32("sa.fusion_logits", sa.fusion_logits)
    tb.add_fp32("sa.fusion_norm", sa.fusion_norm.weight)
    tb.add_fp32("sa.proj_router", sa.proj_router.weight)
    for e_idx, exp in enumerate(sa.experts):
        tb.add_matrix(f"sa.exp.{e_idx}.w_gate", exp["w_gate"].weight, projector_dtype)
        tb.add_matrix(f"sa.exp.{e_idx}.w_up", exp["w_up"].weight, projector_dtype)
        tb.add_matrix(f"sa.exp.{e_idx}.w_down", exp["w_down"].weight, projector_dtype)
    tb.add_fp32("sa.out_norm", sa.out_norm.weight)
    tb.add_matrix("sa.ctc_neck", sa.ctc_neck.weight, projector_dtype)
    tb.add_matrix("sa.ctc_phase_proj", sa.ctc_phase_proj.weight, projector_dtype)
    tb.add_fp32("sa.ctc_norm", sa.ctc_norm.weight)

    has_asr_ctrl_embeds = hasattr(sa, "asr_ctrl_embeds") and hasattr(sa, "ctc_blank_bias")
    if has_asr_ctrl_embeds:
        tb.add_fp32("sa.asr_ctrl_embeds", sa.asr_ctrl_embeds)
        tb.add_fp32("sa.ctc_blank_bias", sa.ctc_blank_bias.reshape(1))

    has_speech_ffn = all(layer.speech_ffn is not None for layer in model.layers)
    if has_speech_ffn:
        for l_idx, layer in enumerate(model.layers):
            assert layer.speech_ffn is not None
            tb.add_swiglu(f"L{l_idx}.sp_ffn", layer.speech_ffn, bits_override=bits_override)

    has_attn_lora = all(layer.attn.speech_lora is not None for layer in model.layers)
    if has_attn_lora:
        sl0 = model.layers[0].attn.speech_lora
        assert sl0 is not None
        q_dim = int(cfg.n_heads * cfg.head_dim)
        kv_dim = int(cfg.n_kv_heads * cfg.head_dim)
        lora_cfg = torch.tensor(
            [float(sl0.rank), float(sl0.scale), float(q_dim), float(kv_dim)],
            dtype=torch.float32,
        )
        tb.add_fp32("sa.lora_cfg", lora_cfg)
        for l_idx, layer in enumerate(model.layers):
            sl = layer.attn.speech_lora
            assert sl is not None
            tb.add_matrix(f"L{l_idx}.lora.qa", sl.qa.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.lora.qb", sl.qb.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.lora.ka", sl.ka.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.lora.kb", sl.kb.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.lora.va", sl.va.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.lora.vb", sl.vb.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.lora.oa", sl.oa.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.lora.ob", sl.ob.weight, projector_dtype)

    has_ffn_lora = all(layer.speech_ffn_lora is not None for layer in model.layers)
    if has_ffn_lora:
        fl0 = model.layers[0].speech_ffn_lora
        assert fl0 is not None
        ffn_lora_cfg = torch.tensor(
            [float(fl0.rank), float(fl0.scale), float(cfg.shared_ffn_dim), float(cfg.d_model)],
            dtype=torch.float32,
        )
        tb.add_fp32("sa.ffn_lora_cfg", ffn_lora_cfg)
        for l_idx, layer in enumerate(model.layers):
            fl = layer.speech_ffn_lora
            assert fl is not None
            tb.add_matrix(f"L{l_idx}.fl.ga", fl.ga.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.fl.gb", fl.gb.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.fl.ua", fl.ua.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.fl.ub", fl.ub.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.fl.da", fl.da.weight, projector_dtype)
            tb.add_matrix(f"L{l_idx}.fl.db", fl.db.weight, projector_dtype)

    dir_bytes, data_blob, dir_offset, data_start = tb.serialize(SYASR_HEADER_SIZE)
    payload = bytearray()
    payload.extend(b"\x00" * (dir_offset - SYASR_HEADER_SIZE))
    payload.extend(dir_bytes)
    payload.extend(b"\x00" * (data_start - (dir_offset + len(dir_bytes))))
    payload.extend(data_blob)

    total_file_size = SYASR_HEADER_SIZE + len(payload)
    payload_crc32 = _crc32(payload)
    payload_sha256 = hashlib.sha256(payload).digest()

    flags = AFLAG_HAS_AUX_CTC
    if has_speech_ffn:
        flags |= AFLAG_HAS_SPEECH_FFN
    if cfg.qat_hadamard:
        flags |= AFLAG_QAT_HADAMARD
    if has_asr_ctrl_embeds:
        flags |= AFLAG_HAS_ASR_CTRL_EMBEDS
    if has_attn_lora:
        flags |= AFLAG_HAS_ATTN_LORA
    if has_ffn_lora:
        flags |= AFLAG_HAS_FFN_LORA

    eff_bits = int(cfg.qat_bits if bits_override is None else bits_override)
    taps_padded = [int(x) for x in cfg.audio_fusion_layers] + [0] * (8 - len(cfg.audio_fusion_layers))

    header_core = struct.pack(
        "<4sIIIQII32s32s10I8IQQfI",
        SYASR_MAGIC,
        FORMAT_VERSION,
        SYASR_HEADER_SIZE,
        0,  # header_crc32 placeholder
        total_file_size,
        payload_crc32,
        flags,
        base_arch_hash,
        payload_sha256,
        int(cfg.d_model),
        int(cfg.n_layers),
        int(cfg.audio_encoder_dim),
        len(cfg.audio_fusion_layers),
        int(cfg.audio_projector_experts),
        int(cfg.audio_projector_ffn_dim),
        int(cfg.speech_pack_ffn_dim),
        int(cfg.qat_group_size),
        eff_bits,
        len(tb.entries),
        *taps_padded,
        dir_offset,
        len(dir_bytes),
        float(cfg.rms_norm_eps),
        0,
    )
    assert len(header_core) <= SYASR_HEADER_SIZE, f"Header overflow: {len(header_core)}"
    header_no_crc = header_core.ljust(SYASR_HEADER_SIZE, b"\x00")

    meta = _write_with_header(out_path, header_no_crc, bytes(payload))
    meta["base_arch_hash_hex"] = base_arch_hash.hex()
    meta["payload_sha256_hex"] = payload_sha256.hex()
    meta["num_tensors"] = len(tb.entries)
    return meta


def export_v10_bundle(
    model: SongyanOmniV10,
    tokenizer: SongyanUnifiedTokenizer,
    out_dir: str | Path,
    *,
    embedded_packs: Sequence[str] = (),
    standalone_packs: Optional[Sequence[str]] = None,
    export_speech: bool = True,
    embed_dtype: str = "q8_row",
    engram_table_dtype: str = "q8_row",
    engram_proj_dtype: str = "f16",
    projector_dtype: str = "f16",
    bits_override: Optional[int] = None,
) -> dict[str, object]:
    """Export a complete v10 artifact bundle (.sybase + .sypack files + optional .syasr)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_hash = compute_base_arch_hash(model.cfg)

    report: dict[str, object] = {}
    report["sybase"] = export_sybase(
        model,
        tokenizer,
        out / f"songyan_{model.cfg.tier}.sybase",
        embedded_packs=embedded_packs,
        embed_dtype=embed_dtype,
        engram_table_dtype=engram_table_dtype,
        engram_proj_dtype=engram_proj_dtype,
        bits_override=bits_override,
    )

    packs_to_export: Iterable[str] = (
        [p for p in model.cfg.pack_names if p not in set(embedded_packs)]
        if standalone_packs is None
        else standalone_packs
    )
    packs_report: dict[str, object] = {}
    for pname in packs_to_export:
        packs_report[pname] = export_sypack(
            model,
            pname,
            out / f"pack_{pname}.sypack",
            base_arch_hash=base_hash,
            engram_table_dtype=engram_table_dtype,
            engram_proj_dtype=engram_proj_dtype,
            bits_override=bits_override,
        )
    report["packs"] = packs_report

    if export_speech and model.speech_adapter is not None:
        report["syasr"] = export_syasr(
            model,
            out / f"songyan_{model.cfg.tier}.syasr",
            base_arch_hash=base_hash,
            projector_dtype=projector_dtype,
            bits_override=bits_override,
        )
    return report
