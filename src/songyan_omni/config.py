"""Configuration presets for SongyanOmni v10 (Flagship L, Mobile M, Ultra-Lite S)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .tokenizer import VOCAB_SIZE


@dataclass
class SongyanOmniConfig:
    tier: str = "v10_l"
    vocab_size: int = VOCAB_SIZE

    # Core Transformer (.sybase)
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 64
    shared_ffn_dim: int = 1536
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    use_qk_norm: bool = True
    use_value_residual: bool = True
    use_boundary_conv1d: bool = True
    conv_kernel_size: int = 3

    # DeepSeek mHC (Manifold-Constrained Hyper-Connections) with single-stream KV collapse
    mhc_streams: int = 4
    mhc_sinkhorn_iters: int = 16

    # Language-Routed Sparse MoE (.sylp packs; W_K, W_V remain 100% frozen in .sybase)
    pack_names: tuple[str, ...] = ("cmn", "en")
    pack_ffn_dim: int = 3072
    router_top_k: int = 1
    router_temperature: float = 1.0

    # DeepSeek Engram O(1) hashed N-gram conditional memory per .sylp pack (read-only mmap)
    engram_layers: tuple[int, ...] = (2, 6)
    engram_num_buckets: int = 32768
    engram_dim: int = 256
    engram_num_heads: int = 4

    # Progressive QuEST QAT (80% pure BF16 -> 20% cooldown H_32 Walsh-Hadamard Trust-Gradient)
    qat_group_size: int = 32
    qat_bits: int = 4  # 4 -> [-7, 7], 3 -> [-3, 3]
    qat_hadamard: bool = True
    qat_trust_mult: float = 1.25

    # Speech Adapter (.syae): Streaming Multi-Layer Fusion + FP16 MoE Projector + 25Hz Aux-CTC + pack_speech
    # NOTE: audio_fusion_layers are strictly 0-indexed Causal-AuT encoder layer indices (always including top layer!).
    audio_encoder_dim: int = 1024
    audio_fusion_layers: tuple[int, ...] = (5, 11, 17, 23)
    audio_projector_experts: int = 2
    audio_projector_ffn_dim: int = 2048
    speech_pack_ffn_dim: int = 2048
    speech_attn_lora_rank: int = 0
    speech_attn_lora_alpha: float = 0.0
    speech_ffn_lora_rank: int = 0
    speech_ffn_lora_alpha: float = 0.0
    # Teacher-only ASR text-position parallel SwiGLU FFN (0 on mobile v10-M/S; 0.0% IME drift)
    speech_text_ffn_dim: int = 0

    # Z-loss & regularization
    z_loss_weight: float = 1e-4

    def __post_init__(self) -> None:
        assert self.vocab_size == VOCAB_SIZE, f"Fixed vocab invariant broken: {self.vocab_size} != {VOCAB_SIZE}"
        assert self.d_model == self.n_heads * self.head_dim
        assert self.n_heads % self.n_kv_heads == 0
        assert self.d_model % self.qat_group_size == 0
        assert self.shared_ffn_dim % self.qat_group_size == 0
        assert self.pack_ffn_dim % self.qat_group_size == 0
        if self.speech_text_ffn_dim > 0:
            assert self.speech_text_ffn_dim % self.qat_group_size == 0
        assert self.mhc_streams >= 1
        assert self.qat_bits in (3, 4)


def preset_v10_l(packs: tuple[str, ...] = ("cmn", "en")) -> SongyanOmniConfig:
    """Flagship Teacher (~1.3B total / ~430M active)."""
    return SongyanOmniConfig(
        tier="v10_l",
        d_model=1024,
        n_layers=24,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
        shared_ffn_dim=1536,
        mhc_streams=4,
        pack_names=packs,
        pack_ffn_dim=3072,
        engram_layers=(2, 6),
        engram_num_buckets=32768,
        engram_dim=256,
        audio_encoder_dim=1024,
        audio_fusion_layers=(5, 11, 17, 23),
        audio_projector_ffn_dim=2048,
        speech_pack_ffn_dim=2048,
    )


def preset_v10_m(packs: tuple[str, ...] = ("cmn", "en")) -> SongyanOmniConfig:
    """Mobile Standard (Android primary; 14L x 512D calibrated by ARM64 NEON Trie probe <= 6 ms)."""
    return SongyanOmniConfig(
        tier="v10_m",
        d_model=512,
        n_layers=14,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        shared_ffn_dim=512,
        mhc_streams=2,
        pack_names=packs,
        pack_ffn_dim=1024,
        engram_layers=(2, 6),
        engram_num_buckets=16384,
        engram_dim=192,
        audio_encoder_dim=896,
        audio_fusion_layers=(3, 8, 13, 17),
        audio_projector_ffn_dim=1024,
        speech_pack_ffn_dim=1024,
    )


def preset_v10_s(packs: tuple[str, ...] = ("cmn", "en")) -> SongyanOmniConfig:
    """Ultra-Lite (iOS KeyboardExtension & lightweight IME; 12L x 384D, faster than v9_30m & <= 42 MB RSS)."""
    return SongyanOmniConfig(
        tier="v10_s",
        d_model=384,
        n_layers=12,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        shared_ffn_dim=384,
        mhc_streams=2,
        pack_names=packs,
        pack_ffn_dim=896,
        engram_layers=(2, 6),
        engram_num_buckets=8192,
        engram_dim=128,
        audio_encoder_dim=896,
        audio_fusion_layers=(2, 5, 8, 11),
        audio_projector_ffn_dim=768,
        speech_pack_ffn_dim=768,
    )
