"""Model configuration for SongyanLM (supports v1 INT8 and v3 Native QAT-INT4 + Conv1d + QK-Norm + MTP)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class ModelConfig:
    """Compact GQA Transformer designed for dual-mode IME inference (ARM NEON + Apple ANE).

    v1 (~8.13M INT8, ~7.9 MB):
      d_model=256, n_layers=8, n_heads=8, n_kv_heads=2, d_ff=768, use_conv1d=False, use_qk_norm=False, use_qat_int4=False

    v3 (~15.35M Native QAT-INT4, ~10.1 MB):
      d_model=384, n_layers=8, n_heads=12, n_kv_heads=2, d_ff=1024,
      use_conv1d=True (k=3 causal depthwise), use_qk_norm=True, use_qat_int4=True (group_size=32),
      use_mtp=True (DeepSeek-V3 style MTP-2 during training).
    """

    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 12
    n_kv_heads: int = 2
    d_ff: int = 1024
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    # v3 advanced IME-tailored LLM features (100% ARM NEON + Apple ANE friendly)
    use_conv1d: bool = True
    conv_kernel: int = 3
    use_qk_norm: bool = True
    use_qat_int4: bool = True
    qat_group_size: int = 32
    use_mtp: bool = True
    use_value_residual: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def param_count_estimate(self) -> int:
        emb = self.vocab_size * self.d_model
        if not self.tie_word_embeddings:
            emb *= 2
        per_layer = (
            self.d_model * self.d_model  # q
            + 2 * self.d_model * self.kv_dim  # k, v
            + self.d_model * self.d_model  # o
            + 3 * self.d_model * self.d_ff  # gate, up, down
            + 2 * self.d_model  # norms
        )
        if self.use_conv1d:
            per_layer += self.d_model * self.conv_kernel
        if self.use_qk_norm:
            per_layer += 2 * self.head_dim
        return emb + self.n_layers * per_layer + self.d_model

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        # Backward compatible with v1 configs lacking new fields
        defaults = {
            "use_conv1d": False,
            "conv_kernel": 3,
            "use_qk_norm": False,
            "use_qat_int4": False,
            "qat_group_size": 32,
            "use_mtp": False,
            "use_value_residual": False,
        }
        for k, v in defaults.items():
            data.setdefault(k, v)
        return cls(**data)
