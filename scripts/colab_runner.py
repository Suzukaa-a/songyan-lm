"""Remote Colab GPU runner for SongyanLM-v5:
  Stage 1: 15.9M (12L×320D + Value Residual + Conv1d + QK-Norm + MTP-2 + Progressive QAT-INT4)
           on 180M fresh colloquial + Weibo LCCC + internet-slang + daily CSW tokens (15,000 steps)
  Stage 2: Multi-layout (26/18/14/9-key merged-key + CSW) hard-negative ranking fine-tuning (800 steps)
"""

import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path("/content/songyan_lm_work")
BUNDLE = Path("/content/songyan_lm_bundle.tar.gz")

def stream_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    print(f"[colab_runner] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command exited with code {rc}")

def main() -> None:
    import torch
    print(f"[colab_runner] PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"[colab_runner] GPU: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

    ROOT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(ROOT, filter="data")

    # Ensure datasets + pypinyin are installed
    need = []
    for pkg in ("datasets", "pypinyin"):
        try:
            __import__(pkg)
        except ImportError:
            need.append(pkg)
    if need:
        stream_cmd([sys.executable, "-m", "pip", "install", "-q"] + need)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["TOKENIZERS_PARALLELISM"] = "false"

    # Stage 1: Base LM + Progressive QAT-INT4
    s1_cmd = [
        sys.executable, "-u", "-m", "songyan_lm.train",
        "--out-dir", "/content/artifacts/v5_s1",
        "--eval-path", str(ROOT / "eval/benchmark_v2.json"),
        "--vocab-size", "8192",
        "--d-model", "320",
        "--n-layers", "12",
        "--n-heads", "10",
        "--n-kv-heads", "2",
        "--d-ff", "896",
        "--seq-len", "128",
        "--batch-size", "256",
        "--steps", "15000",
        "--lr", "1.8e-3",
        "--sn-weight", "0.05",
        "--mtp-weight", "0.25",
        "--target-tokens", "180000000",
        "--tok-docs", "30000",
        "--log-every", "300",
        "--eval-every", "3000",
        "--use-conv1d",
        "--use-qk-norm",
        "--use-value-residual",
        "--use-qat-int4",
        "--progressive-qat-ratio", "0.70",
        "--use-mtp",
        "--compile",
    ]
    stream_cmd(s1_cmd, cwd=ROOT, env=env)

    # Stage 2: Multi-layout (26/18/14/9-key + CSW) Hard-Negative Ranking Fine-Tuning
    s2_cmd = [
        sys.executable, "-u", "-m", "songyan_lm.train_stage2_rank",
        "--init-ckpt", "/content/artifacts/v5_s1/songyan_lm.pt",
        "--tokenizer", "/content/artifacts/v5_s1/tokenizer.json",
        "--out-dir", "/content/artifacts/v5_s2",
        "--eval-path", str(ROOT / "eval/benchmark_v2.json"),
        "--steps", "800",
        "--batch-size", "16",
        "--lr", "1.2e-4",
        "--lm-weight", "0.5",
        "--mine-docs", "15000",
        "--max-samples", "40000",
        "--log-every", "100",
        "--eval-every", "400",
    ]
    stream_cmd(s2_cmd, cwd=ROOT, env=env)
    print("[colab_runner] SongyanLM-v5 Stage 1 + Stage 2 complete!", flush=True)

if __name__ == "__main__":
    main()
