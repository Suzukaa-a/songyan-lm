"""Export SongyanLM to Apple Neural Engine / Core ML (.mlpackage, iOS 17+ W4A16 block-32).

Usage (macOS or Linux with coremltools>=8.0):
  python -m songyan_lm.export_coreml --ckpt artifacts/v3/songyan_lm.pt --out artifacts/v3/SongyanLM_W4A16.mlpackage
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from .config import ModelConfig
from .model import SongyanLM


class CoreMLStepWrapper(nn.Module):
    """ANE-friendly static-shape wrapper for Core ML tracing.

    Takes a fixed context window [1, seq_len] and outputs the final hidden states [1, seq_len, d_model]
    and next-token logits [1, vocab_size] for the last position, using only ANE-native ops
    (RMSNorm, Conv1d, Linear, SDPA, SiLU).
    """

    def __init__(self, model: SongyanLM) -> None:
        super().__init__()
        self.model = model
        # Bake QAT fake-quantized weights into plain fp32 weights before Core ML W4A16 pass
        for m in self.model.modules():
            if hasattr(m, "qat_enabled") and m.qat_enabled:
                with torch.no_grad():
                    m.weight.copy_(m.fake_quant_weight())
                m.qat_enabled = False

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, _, _ = self.model.forward_hidden(input_ids, start_pos=0)
        last_hidden = hidden[:, -1, :]
        logits = self.model.project(last_hidden)
        return last_hidden, logits


def export_coreml(ckpt_path: str | Path, out_path: str | Path, seq_len: int = 64) -> Path:
    import coremltools as ct
    import coremltools.optimize as cto

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = SongyanLM(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()

    wrapper = CoreMLStepWrapper(model).eval()
    example_ids = torch.ones((1, seq_len), dtype=torch.int32)
    traced = torch.jit.trace(wrapper, example_ids)

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType(name="input_ids", shape=(1, seq_len), dtype=int)],
        outputs=[
            ct.TensorType(name="last_hidden"),
            ct.TensorType(name="logits"),
        ],
    )

    # Apply Apple Neural Engine native block-32 symmetric INT4 linear weight quantization (W4A16)
    op_config = cto.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int4",
        granularity="per_block",
        block_size=cfg.qat_group_size,
        weight_threshold=1024,
    )
    quant_config = cto.coreml.OptimizationConfig(global_config=op_config)
    mlmodel_int4 = cto.coreml.linear_quantize_weights(mlmodel, config=quant_config)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel_int4.save(str(out))
    print(f"[coreml] Exported ANE-ready W4A16 .mlpackage to {out}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seq-len", type=int, default=64)
    args = p.parse_args()
    export_coreml(args.ckpt, args.out, args.seq_len)


if __name__ == "__main__":
    main()
