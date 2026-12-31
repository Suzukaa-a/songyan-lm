"""Shared training, anti-overfitting, acoustic augmentation, sharded speech, and encoder utilities.

Used across Stage 1B (Colloquial/IME annealing), Stage 3 (Flagship Speech Align + GRPO),
and Stage 4A/4B (Cross-stream B-Distill for v10-M / v10-S).
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import contextlib
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import queue
import random
import re
import shutil
import sys
import tarfile
import threading
import time
from typing import Any
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from songyan_omni.config import SongyanOmniConfig
from songyan_omni.data_utils import (
    decode_audio_bytes_16k,
    is_clean_cantonese_guard,
    is_wild_csw,
    normalize_asr_transcript,
)
from songyan_omni.eval_isolator import (
    EvalIsolator,
    is_blacklisted_source,
    normalize_for_isolation,
    uses_qwen_asr_transcript,
)
from songyan_omni.model import QuESTLinear, SongyanOmniV10
from songyan_omni.tokenizer import VOCAB_SIZE

# ---------------------------------------------------------------------------
# 1. LR Schedule, FP32 Parameter Hygiene, Atomic Checkpointing & Overfit Guard
# ---------------------------------------------------------------------------


def cosine_warmup_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int = 300,
    min_scale: float = 0.08,
) -> float:
    """Linear warmup followed by cosine decay down to `min_scale`."""
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    w = max(0, min(int(warmup_steps), tot))
    if w > 0 and s <= w:
        return max(1e-3, s / float(w))
    prog = min(1.0, max(0.0, (s - w) / float(max(1, tot - w))))
    return min_scale + (1.0 - min_scale) * 0.5 * (1.0 + math.cos(math.pi * prog))


def eval_eager_context():
    """Run variable-length single-sentence validation / KV decode eagerly without Dynamo recompilation thrashing."""
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "set_stance"):
        return compiler.set_stance("force_eager")
    return contextlib.nullcontext()


def ensure_fp32_critical_params(model: SongyanOmniV10) -> None:
    """Keep router, lm_head_bias, QuEST clip_logit, and audio fusion_logits strictly FP32."""
    if hasattr(model, "lm_head_bias") and model.lm_head_bias is not None:
        model.lm_head_bias.data = model.lm_head_bias.data.float()
    for layer in model.layers:
        for col in layer.router.router_cols.values():
            col.data = col.data.float()
        for b in layer.router.router_biases.values():
            b.data = b.data.float()
    for m in model.modules():
        if isinstance(m, QuESTLinear):
            m.clip_logit.data = m.clip_logit.data.float()
    if model.speech_adapter is not None:
        model.speech_adapter.fusion_logits.data = model.speech_adapter.fusion_logits.data.float()
        model.speech_adapter.proj_router.weight.data = model.speech_adapter.proj_router.weight.data.float()


_ASYNC_SAVE_LOCK = threading.Lock()
_ASYNC_SAVE_QUEUE: queue.Queue[tuple[Path, dict[str, Any], Path | None, str, Callable[[Path], None] | None] | None] | None = None
_ASYNC_SAVE_THREAD: threading.Thread | None = None
_ASYNC_SAVE_ERRORS: list[str] = []


def _clone_payload_to_cpu(obj: Any) -> Any:
    """Deep-copy tensors to CPU on the caller thread so subsequent GPU optimizer steps never race with background torch.save."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _clone_payload_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_payload_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_payload_to_cpu(v) for v in obj)
    return obj


def _write_and_mirror_checkpoint(
    path: Path,
    payload: dict[str, Any],
    drive_dir: Path | None,
    tag: str,
    *,
    async_drive: bool = False,
    post_save_hook: Callable[[Path], None] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    if post_save_hook is not None:
        try:
            post_save_hook(path)
        except Exception as exc:
            msg = f"[{tag}-post-save] ERROR syncing {path.name}: {exc}"
            _ASYNC_SAVE_ERRORS.append(msg)
            print(msg, flush=True)
    if drive_dir is not None and drive_dir.parent.is_dir():
        drive_dir.mkdir(parents=True, exist_ok=True)
        dst = drive_dir / path.name
        if dst.resolve() != path.resolve():
            step_num = payload.get("step")

            def _mirror() -> None:
                try:
                    dtmp = dst.with_name(dst.name + ".tmp")
                    shutil.copy2(path, dtmp)
                    dtmp.replace(dst)
                    print(f"[{tag}-drive] Atomically synced {path.name} (step={step_num}) -> {dst}", flush=True)
                except Exception as exc:
                    print(f"[{tag}-drive] Async mirror warning for {path.name}: {exc}", flush=True)

            if async_drive:
                threading.Thread(target=_mirror, daemon=True).start()
            else:
                _mirror()


def _ensure_async_save_worker() -> queue.Queue[tuple[Path, dict[str, Any], Path | None, str, Callable[[Path], None] | None] | None]:
    global _ASYNC_SAVE_QUEUE, _ASYNC_SAVE_THREAD
    with _ASYNC_SAVE_LOCK:
        if _ASYNC_SAVE_QUEUE is None:
            q: queue.Queue[tuple[Path, dict[str, Any], Path | None, str, Callable[[Path], None] | None] | None] = queue.Queue()

            def _worker() -> None:
                while True:
                    job = q.get()
                    try:
                        if job is None:
                            return
                        p, cpu_payload, ddir, t, hook = job
                        _write_and_mirror_checkpoint(p, cpu_payload, ddir, t, async_drive=False, post_save_hook=hook)
                    except Exception as exc:
                        msg = f"[async-save] Warning saving checkpoint: {exc}"
                        _ASYNC_SAVE_ERRORS.append(msg)
                        print(msg, flush=True)
                    finally:
                        q.task_done()

            t = threading.Thread(target=_worker, name="songyan-async-ckpt-saver", daemon=True)
            t.start()
            _ASYNC_SAVE_QUEUE = q
            _ASYNC_SAVE_THREAD = t
        return _ASYNC_SAVE_QUEUE


def flush_async_saves() -> None:
    """Block until every queued background `atomic_save_checkpoint(..., async_save=True)` has finished disk+Drive write."""
    q = _ASYNC_SAVE_QUEUE
    if q is not None:
        q.join()


at_exit_registered = atexit.register(flush_async_saves)


def atomic_save_checkpoint(
    path: Path,
    payload: dict[str, Any],
    drive_dir: Path | None = None,
    tag: str = "ckpt",
    async_drive: bool = False,
    async_save: bool = False,
    post_save_hook: Callable[[Path], None] | None = None,
) -> None:
    """Write checkpoint atomically locally and mirror atomically to Google Drive when mounted.

    When `async_save=True`, snapshots tensors to CPU on the calling thread and runs `torch.save`,
    atomic rename, optional `post_save_hook`, and Drive mirroring sequentially on a single background worker thread.
    Always call `flush_async_saves()` before reloading saved files or exiting.
    """
    if async_save:
        cpu_payload = _clone_payload_to_cpu(payload)
        q = _ensure_async_save_worker()
        q.put((Path(path), cpu_payload, drive_dir, tag, post_save_hook))
        return
    _write_and_mirror_checkpoint(
        Path(path), payload, drive_dir, tag, async_drive=async_drive, post_save_hook=post_save_hook
    )


def resolve_existing_checkpoint(candidates: Sequence[str | Path]) -> Path | None:
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.is_file():
            return p
    return None


def reconstruct_omni_config(cfg_dict: dict[str, Any]) -> SongyanOmniConfig:
    d = dict(cfg_dict)
    for k in ("pack_names", "engram_layers", "audio_fusion_layers"):
        if k in d and not isinstance(d[k], tuple):
            d[k] = tuple(d[k])
    # Upgrade legacy Stage 1A config fields losslessly (RoPE is computed dynamically; no speech layers yet).
    if d.get("tier") in ("v10_l", "v10_m", "v10_s"):
        d["max_seq_len"] = max(int(d.get("max_seq_len", 2048)), 2048)
    afl = d.get("audio_fusion_layers")
    n_enc = int(d.get("audio_encoder_layers", 24))
    if isinstance(afl, tuple) and afl and max(afl) >= n_enc:
        d["audio_fusion_layers"] = tuple(max(0, min(n_enc - 1, int(x) - 1)) for x in afl)
    return SongyanOmniConfig(**d)


def wake_asleep_bf16_modules(model: SongyanOmniV10) -> dict[str, int]:
    """Wake Engram alpha & mHC dynamic projections if they were trapped by legacy pure-BF16 underflow."""
    woken = {"engram_alpha": 0, "mhc_proj": 0}
    with torch.no_grad():
        for layer in model.layers:
            for ep in layer.engram_packs.values():
                if abs(float(ep.engram_alpha.item())) < 0.02:
                    ep.engram_alpha.data.fill_(0.05)
                    woken["engram_alpha"] += 1
            for mhc in (layer.mhc_attn, layer.mhc_ffn):
                for proj in (mhc.mhc_proj_pre, mhc.mhc_proj_res):
                    if float(proj.weight.abs().max().item()) == 0.0:
                        torch.nn.init.normal_(proj.weight, mean=0.0, std=1e-3)
                        woken["mhc_proj"] += 1
    return woken


def load_omni_checkpoint(
    ckpt_path: str | Path,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    master_dtype: torch.dtype = torch.float32,
    with_speech_adapter: bool = False,
    pack_yue_ckpt: str | Path | None = None,
    allow_missing_keys: frozenset[str] = frozenset({"lm_head_bias"}),
    require_pre_qat: bool = False,
) -> tuple[SongyanOmniV10, dict[str, Any]]:
    """Load a SongyanOmniV10 checkpoint safely with FP32 master weights (for BF16 autocast) & optional pack_yue merge."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if require_pre_qat:
        assert not ckpt.get("qat_active", False), (
            f"Expected pre-QAT pure-BF16 checkpoint, but {ckpt_path} has qat_active=True!"
        )
    cfg = reconstruct_omni_config(ckpt["config"])
    sd = ckpt["model_state_dict"]
    has_speech_in_sd = any(
        k.startswith("speech_adapter.")
        or ".speech_ffn." in k
        or ".speech_text_ffn." in k
        or ".speech_lora." in k
        or ".speech_ffn_lora." in k
        for k in sd
    )
    if cfg.speech_attn_lora_rank <= 0:
        for k, v in sd.items():
            if k.endswith(".speech_lora.qa.weight") and v.ndim == 2:
                cfg.speech_attn_lora_rank = int(v.shape[0])
                if cfg.speech_attn_lora_alpha <= 0.0:
                    cfg.speech_attn_lora_alpha = float(2 * cfg.speech_attn_lora_rank)
                break
    if cfg.speech_ffn_lora_rank <= 0:
        for k, v in sd.items():
            if k.endswith(".speech_ffn_lora.ga.weight") and v.ndim == 2:
                cfg.speech_ffn_lora_rank = int(v.shape[0])
                if cfg.speech_ffn_lora_alpha <= 0.0:
                    cfg.speech_ffn_lora_alpha = float(2 * cfg.speech_ffn_lora_rank)
                break
    if cfg.speech_text_ffn_dim <= 0:
        for k, v in sd.items():
            if k.endswith(".speech_text_ffn.w_gate.weight") and v.ndim == 2:
                cfg.speech_text_ffn_dim = int(v.shape[0])
                break
    model = SongyanOmniV10(cfg, with_speech_adapter=(with_speech_adapter or has_speech_in_sd))

    legacy_speech_optional = {"speech_adapter.asr_ctrl_embeds", "speech_adapter.ctc_blank_bias"}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if k not in allow_missing_keys and k not in legacy_speech_optional]
    if with_speech_adapter and not has_speech_in_sd:
        bad_missing = [
            k
            for k in bad_missing
            if not (
                k.startswith("speech_adapter.")
                or ".speech_ffn." in k
                or ".speech_text_ffn." in k
                or ".speech_lora." in k
                or ".speech_ffn_lora." in k
            )
        ]
    assert not unexpected, f"Unexpected keys loading {ckpt_path}: {unexpected[:8]}"
    assert not bad_missing, f"Missing required keys loading {ckpt_path}: {bad_missing[:8]}"
    if "speech_adapter.asr_ctrl_embeds" in missing and model.speech_adapter is not None:
        model.init_asr_ctrl_embeds_from_vocab()

    if "lm_head_bias" in missing:
        expected_bias = -math.log(float(cfg.vocab_size))
        with torch.no_grad():
            model.lm_head_bias.data.fill_(expected_bias)
        print(
            f"[ckpt] Initialized newly added lm_head_bias = {expected_bias:.4f} (-ln({cfg.vocab_size})) "
            f"from legacy Stage 1A checkpoint {Path(ckpt_path).name}",
            flush=True,
        )

    if pack_yue_ckpt is not None and str(pack_yue_ckpt).strip():
        yp = Path(pack_yue_ckpt)
        if not yp.is_file():
            raise FileNotFoundError(
                f"Requested pack_yue_ckpt does not exist: {yp} (pass '' explicitly to disable Cantonese pack merge)"
            )
        if "yue" not in model.cfg.pack_names:
            model.add_language_pack("yue")
        y_ckpt = torch.load(yp, map_location="cpu", weights_only=False)
        y_sd = y_ckpt.get("state_dict") or y_ckpt.get("model_state_dict") or y_ckpt
        y_res = model.load_state_dict(y_sd, strict=False)
        assert not y_res.unexpected_keys, f"Unexpected keys in pack_yue {yp}: {y_res.unexpected_keys[:6]}"
        yue_missing = [k for k in y_res.missing_keys if ".yue." in k or k.endswith(".yue")]
        assert not yue_missing, f"Incomplete pack_yue load from {yp}: missing {yue_missing[:6]}"
        print(f"[ckpt] Merged Stage-2 pack_yue ({len(y_sd)} tensors) from {yp.name}", flush=True)

    # Apply QAT AFTER optional pack_yue merge so pack_yue QuESTLinear layers match the frozen base's QAT state!
    # Flagship v10-L (Stage 1/2/3) stays pure BF16 (qat_active=False); distilled v10-M/S (Stage 4A/4B) have
    # base_qat_active=True with clean BF16 speech_ffn (speech_qat_active=False).
    base_qat = bool(ckpt.get("qat_active", False) or ckpt.get("base_qat_active", False))
    if base_qat:
        if has_speech_in_sd and not ckpt.get("speech_qat_active", False):
            from songyan_omni.model import QuESTLinear

            for m_name, mod in model.named_modules():
                if isinstance(mod, QuESTLinear) and (".speech_ffn." not in m_name):
                    mod.qat_enabled = True
                    mod.bits = int(cfg.qat_bits)
            model.invalidate_qat_caches()
        else:
            model.set_qat(enabled=True, bits=cfg.qat_bits)

    # Keep trainable master weights in FP32 (preventing BF16 ULP underflow in AdamW/RMSNorm/Engram/mHC);
    # matmuls still execute in BF16 Tensor Cores via torch.amp.autocast!
    model = model.to(device=device, dtype=master_dtype)
    ensure_fp32_critical_params(model)
    return model, ckpt


class OverfitGuardTracker:
    """Tracks held-out validation metric, train-val gap, best-val checkpointing, and plateau/overfit warnings."""

    def __init__(
        self,
        *,
        metric_name: str = "val_ce",
        lower_is_better: bool = True,
        min_delta: float = 1e-3,
        warn_patience: int = 3,
        stop_patience: int = 0,
        ema_alpha: float = 0.05,
        history_path: Path | None = None,
    ) -> None:
        self.metric_name = metric_name
        self.lower_is_better = lower_is_better
        self.min_delta = min_delta
        self.warn_patience = warn_patience
        self.stop_patience = stop_patience
        self.ema_alpha = ema_alpha
        self.history_path = history_path

        self.best_val: float = float("inf") if lower_is_better else float("-inf")
        self.best_step: int = 0
        self.consecutive_worse: int = 0
        self.train_ema: float | None = None
        self.warnings_emitted: int = 0
        self.history: list[dict[str, Any]] = []

    def update_train_loss(self, val: float) -> float:
        if not math.isfinite(val):
            return self.train_ema if self.train_ema is not None else val
        if self.train_ema is None:
            self.train_ema = float(val)
        else:
            self.train_ema = (1.0 - self.ema_alpha) * self.train_ema + self.ema_alpha * float(val)
        return self.train_ema

    def record_eval(
        self,
        step: int,
        val_score: float,
        *,
        val_ce_for_gap: float | None = None,
        metrics: dict[str, Any] | None = None,
        tag: str = "eval",
    ) -> dict[str, Any]:
        improved = (
            (val_score < self.best_val - self.min_delta)
            if self.lower_is_better
            else (val_score > self.best_val + self.min_delta)
        )
        if improved or self.best_step == 0:
            self.best_val = float(val_score)
            self.best_step = int(step)
            self.consecutive_worse = 0
            is_best = True
        else:
            self.consecutive_worse += 1
            is_best = False

        ce_ref = val_score if val_ce_for_gap is None else val_ce_for_gap
        gap = round(float(ce_ref) - float(self.train_ema), 4) if self.train_ema is not None else 0.0
        warn = self.consecutive_worse >= self.warn_patience
        stop = (self.stop_patience > 0) and (self.consecutive_worse >= self.stop_patience)

        entry: dict[str, Any] = {
            "step": int(step),
            "metric_name": self.metric_name,
            "val_score": round(float(val_score), 5),
            "best_val": round(float(self.best_val), 5),
            "best_step": self.best_step,
            "is_best": is_best,
            "consecutive_worse": self.consecutive_worse,
            "train_ema": round(float(self.train_ema), 4) if self.train_ema is not None else None,
            "train_val_gap": gap,
            "overfit_warning": warn,
        }
        if metrics:
            entry.update(metrics)
        self.history.append(entry)

        if self.history_path is not None:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

        if warn:
            self.warnings_emitted += 1
            print(
                f"[{tag}-OVERFIT/PLATEAU-WARN] step={step}: {self.metric_name}={val_score:.4f} worse than "
                f"best={self.best_val:.4f} (step={self.best_step}) for {self.consecutive_worse} consecutive evals! "
                f"train_val_gap={gap:+.4f}. Keep/rollback to *_best.pt!",
                flush=True,
            )
        return {
            "is_best": is_best,
            "overfit_warning": warn,
            "should_stop": stop,
            "train_val_gap": gap,
            "best_val": self.best_val,
            "best_step": self.best_step,
            "consecutive_worse": self.consecutive_worse,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_val": self.best_val,
            "best_step": self.best_step,
            "consecutive_worse": self.consecutive_worse,
            "train_ema": self.train_ema,
            "warnings_emitted": self.warnings_emitted,
            "history": self.history[-200:],
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        if not d:
            return
        self.best_val = float(d.get("best_val", self.best_val))
        self.best_step = int(d.get("best_step", self.best_step))
        self.consecutive_worse = int(d.get("consecutive_worse", 0))
        self.train_ema = d.get("train_ema", self.train_ema)
        self.warnings_emitted = int(d.get("warnings_emitted", 0))
        self.history = list(d.get("history", []))


# ---------------------------------------------------------------------------
# 2. Exact Whisper / Qwen3-ASR 128-bin Log-Mel Frontend (zero-dep fallback)
# ---------------------------------------------------------------------------


def build_whisper_mel_filterbank(
    sr: int = 16000, n_fft: int = 400, n_mels: int = 128
) -> np.ndarray:
    """Exact Slaney-normalized 128-bin Mel filterbank matching librosa.filters.mel(..., htk=False)."""
    try:
        import librosa  # type: ignore

        return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, htk=False).astype(np.float32)
    except Exception:
        pass

    # Pure-NumPy Slaney Mel scale (exact match to librosa htk=False, norm='slaney')
    f_min = 0.0
    f_max = sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(f: float) -> float:
        if f >= min_log_hz:
            return min_log_mel + math.log(f / min_log_hz) / logstep
        return (f - f_min) / f_sp

    def _mel_to_hz(m: np.ndarray) -> np.ndarray:
        hz = f_min + f_sp * m
        mask = m >= min_log_mel
        hz[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
        return hz

    mels = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz(mels)
    fft_freqs = np.linspace(0.0, f_max, 1 + n_fft // 2, dtype=np.float64)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / max(fdiff[i], 1e-12)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / np.maximum(mel_f[2 : n_mels + 2] - mel_f[:n_mels], 1e-12)
    weights *= enorm[:, None]
    return weights.astype(np.float32)


class MelExtractor:
    """Fast GPU/CPU 128-bin 100 Hz log-Mel extractor matching Qwen3-ASR / Causal-AuT exactly."""

    def __init__(self, device: torch.device, n_fft: int = 400, hop_length: int = 160, n_mels: int = 128) -> None:
        self.device = device
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.mel_fb = torch.from_numpy(build_whisper_mel_filterbank(16000, n_fft, n_mels)).to(
            device=device, dtype=torch.float32
        )
        self.hann_win = torch.hann_window(n_fft, device=device, dtype=torch.float32)

    @torch.no_grad()
    def wav_to_mel(self, wav_16k: np.ndarray) -> torch.Tensor:
        """Convert 1D 16 kHz float32 waveform -> [128, T_frames] float32 log-Mel."""
        if len(wav_16k) < self.n_fft:
            wav_16k = np.pad(wav_16k, (0, self.n_fft - len(wav_16k)))
        w = torch.from_numpy(np.ascontiguousarray(wav_16k, dtype=np.float32)).to(self.device)
        stft = torch.stft(
            w, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.hann_win, return_complex=True,
        )
        mag2 = stft[..., :-1].abs().pow(2)
        mel = torch.matmul(self.mel_fb, mag2).clamp(min=1e-10).log10()
        mel = torch.maximum(mel, mel.max() - 8.0)
        return (mel + 4.0) / 4.0

    def post_cnn_len_from_num_samples(self, num_samples: int) -> int:
        """Pure-CPU post-subsampler token count (matches AuTConvSubsampler's 100-frame chunked 3x stride-2)."""
        n_samp = max(int(num_samples), self.n_fft)
        t = n_samp // self.hop_length
        cf = 100
        n_full = t // cf
        rem = t - n_full * cf
        post_rem = 0
        if rem > 0:
            x = (rem - 1) // 2 + 1
            x = (x - 1) // 2 + 1
            post_rem = (x - 1) // 2 + 1
        return max(1, n_full * 13 + post_rem)

    def compute_post_cnn_lens_cpu(self, wavs: Sequence[np.ndarray]) -> list[int]:
        """Compute valid post-CNN audio lengths purely on CPU (zero CUDA syncs)."""
        return [self.post_cnn_len_from_num_samples(len(w)) for w in wavs]

    @torch.no_grad()
    def batch_wavs_to_mels(
        self, wavs: Sequence[np.ndarray], dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized batched log-Mel: single H2D + batched STFT + per-item masked max clamp (< 1e-5 vs wav_to_mel)."""
        B = len(wavs)
        pad = self.n_fft // 2
        prepped: list[np.ndarray] = []
        t_lens_cpu: list[int] = []
        valid_toks_cpu: list[int] = []
        max_len = self.n_fft
        for wav in wavs:
            w = np.ascontiguousarray(wav, dtype=np.float32)
            if len(w) < self.n_fft:
                w = np.pad(w, (0, self.n_fft - len(w)))
            L_i = len(w)
            if L_i > max_len:
                max_len = L_i
            prepped.append(w)
            t_i = L_i // self.hop_length
            t_lens_cpu.append(t_i)
            valid_toks_cpu.append(self.post_cnn_len_from_num_samples(L_i))

        # Reflect-pad each utterance independently before batching so torch.stft(..., center=False)
        # reproduces torch.stft(..., center=True) reflect boundaries bit-equivalently on every item!
        buf_np = np.zeros((B, max_len + 2 * pad), dtype=np.float32)
        for i, w in enumerate(prepped):
            buf_np[i, : len(w) + 2 * pad] = np.pad(w, (pad, pad), mode="reflect")

        w_cpu = torch.from_numpy(buf_np)
        if self.device.type == "cuda":
            w_batch = w_cpu.pin_memory().to(self.device, non_blocking=True)
            t_lens_t = torch.tensor(t_lens_cpu, dtype=torch.long).pin_memory().to(self.device, non_blocking=True)
            valid_toks = torch.tensor(valid_toks_cpu, dtype=torch.long).pin_memory().to(self.device, non_blocking=True)
        else:
            w_batch = w_cpu.to(self.device)
            t_lens_t = torch.tensor(t_lens_cpu, device=self.device, dtype=torch.long)
            valid_toks = torch.tensor(valid_toks_cpu, device=self.device, dtype=torch.long)

        stft = torch.stft(
            w_batch,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.hann_win,
            center=False,
            return_complex=True,
        )
        mag2 = stft[..., :-1].abs().pow(2)  # [B, n_fft//2 + 1, max_t]
        mel = torch.matmul(self.mel_fb, mag2).clamp(min=1e-10).log10()  # [B, n_mels, max_t]
        max_t = mel.size(2)
        frame_mask = torch.arange(max_t, device=self.device)[None, :] < t_lens_t[:, None]  # [B, max_t]
        fm3 = frame_mask.unsqueeze(1)
        per_item_max = mel.masked_fill(~fm3, -1e9).amax(dim=(1, 2), keepdim=True)
        mel = (torch.maximum(mel, per_item_max - 8.0) + 4.0) / 4.0
        # Zero-pad tail frames (matching AuTConvSubsampler's F.pad tail chunk & official Qwen3-ASR pad_sequence)
        padded = mel.masked_fill(~fm3, 0.0).to(dtype=dtype)
        return padded, valid_toks


# ---------------------------------------------------------------------------
# 3. Physical Acoustic Augmentation (MIT/SLR28 RIR + MUSAN + MEMS EQ + WSOLA)
# ---------------------------------------------------------------------------


def _wsola_time_scale(pcm: np.ndarray, speed: float, sr: int = 16000) -> np.ndarray:
    """Fast pure-NumPy pitch-preserving WSOLA time-scale modification (0.6x..2.2x)."""
    n = len(pcm)
    if n < 1200 or abs(speed - 1.0) < 0.02:
        return pcm
    x = np.ascontiguousarray(pcm, dtype=np.float32)
    win_len = int(round(0.024 * sr))
    if win_len % 2 == 1:
        win_len += 1
    hop_s = win_len // 2
    hop_a = hop_s * speed
    search = min(hop_s // 2, 80)
    n_frames = max(2, int((n - win_len) / hop_a) + 1)
    out = np.zeros((n_frames - 1) * hop_s + win_len, dtype=np.float32)
    win = np.hanning(win_len).astype(np.float32)
    out[:win_len] = x[:win_len] * win
    prev_end = hop_s
    for k in range(1, n_frames):
        nom = min(max(0, int(round(k * hop_a))), max(0, n - win_len))
        lo = max(0, nom - search)
        hi = min(n - win_len, nom + search)
        best_pos = nom
        if hi > lo and prev_end + hop_s <= n:
            ref = x[prev_end : prev_end + hop_s]
            offsets = np.arange(lo, hi + 1, 2)
            cands = np.lib.stride_tricks.as_strided(
                x[lo:], shape=(len(offsets), hop_s), strides=(x.strides[0] * 2, x.strides[0])
            )
            best_pos = int(offsets[int(np.argmax(cands @ ref))])
        s_off = k * hop_s
        out[s_off : s_off + win_len] += x[best_pos : best_pos + win_len] * win
        prev_end = best_pos + hop_s
    return out


def _apply_bluetooth_hfp_bandlimit(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate Bluetooth HFP/SCO headset bandwidth limits (8 kHz narrowband or 16 kHz mSBC wideband)."""
    n = len(wav)
    if n < 256:
        return wav
    spec = np.fft.rfft(wav.astype(np.float32))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr).astype(np.float32)
    if rng.random() < 0.65:
        # Classic HFP/SCO 8 kHz narrowband (300..3400 Hz)
        f_lo = float(rng.uniform(250.0, 340.0))
        f_hi = float(rng.uniform(3200.0, 3600.0))
    else:
        # Wideband mSBC Bluetooth mic (100..6600 Hz)
        f_lo = float(rng.uniform(90.0, 160.0))
        f_hi = float(rng.uniform(6200.0, 6900.0))
    hp = (freqs ** 4) / (freqs ** 4 + f_lo ** 4 + 1e-6)
    lp = 1.0 / (1.0 + (freqs / f_hi) ** 8)
    out = np.fft.irfft(spec * hp * lp, n=n).astype(np.float32)
    # Subtle 12-bit/mu-law codec quantization roughness
    q_levels = float(rng.choice([512.0, 1024.0, 2048.0]))
    out = np.round(out * q_levels) / q_levels
    return out.astype(np.float32)


def _apply_ptt_leading_agc_fade(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate push-to-talk mic wake-up / OS AGC onset attenuation over the first 15-45 ms."""
    fade_n = int(float(rng.uniform(0.015, 0.045)) * sr)
    if fade_n < 16 or len(wav) <= fade_n * 2:
        return wav
    out = wav.copy()
    start_gain = float(rng.uniform(0.10, 0.35))
    ramp = np.linspace(start_gain, 1.0, fade_n, dtype=np.float32)
    out[:fade_n] *= ramp
    return out


def _apply_mems_mic_eq(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Frequency-domain mobile MEMS microphone EQ: 80-180 Hz HPF + 3.5-7 kHz resonance boost."""
    n = len(wav)
    if n < 256:
        return wav
    spec = np.fft.rfft(wav.astype(np.float32))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr).astype(np.float32)

    # 2nd-order smooth Butterworth-like high-pass at 80..180 Hz
    fc_hp = float(rng.uniform(80.0, 180.0))
    hp_gain = (freqs * freqs) / (freqs * freqs + fc_hp * fc_hp + 1e-6)

    # MEMS cavity resonance peak in 3.5..7.0 kHz (+2.5..+6.0 dB)
    fc_res = float(rng.uniform(3500.0, 7000.0))
    bw = float(rng.uniform(700.0, 1600.0))
    boost_db = float(rng.uniform(2.5, 6.0))
    boost_lin = 10.0 ** (boost_db / 20.0) - 1.0
    res_gain = 1.0 + boost_lin * np.exp(-0.5 * ((freqs - fc_res) / bw) ** 2)

    out = np.fft.irfft(spec * hp_gain * res_gain, n=n).astype(np.float32)
    return out


def _prepare_causal_rir(rir: np.ndarray) -> np.ndarray | None:
    """Peak-align, truncate to 0.5s (8000 samples), and L2-normalize an RIR once at load time."""
    rir_f = np.asarray(rir, dtype=np.float32)
    if len(rir_f) < 1:
        return None
    peak_idx = int(np.argmax(np.abs(rir_f)))
    rir_causal = np.ascontiguousarray(rir_f[peak_idx : peak_idx + 8000], dtype=np.float32)
    norm = float(np.sqrt(np.sum(rir_causal * rir_causal) + 1e-8))
    if norm < 1e-6:
        return None
    return (rir_causal / norm).astype(np.float32)


def _fft_convolve_rir(
    wav: np.ndarray, rir: np.ndarray, wet_mix: float = 0.85, *, prealigned: bool = False
) -> np.ndarray:
    """Peak-aligned causal FFT room impulse response convolution."""
    if prealigned:
        rir_causal = rir
    else:
        rir_f = rir.astype(np.float32, copy=False)
        peak_idx = int(np.argmax(np.abs(rir_f)))
        rir_causal = rir_f[peak_idx : peak_idx + 8000]
        norm = float(np.sqrt(np.sum(rir_causal * rir_causal) + 1e-8))
        if norm < 1e-6:
            return wav
        rir_causal = rir_causal / norm
    n_out = len(wav) + len(rir_causal) - 1
    n_fft = 1 << (n_out - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * np.fft.rfft(rir_causal, n=n_fft), n=n_fft)[: len(wav)]
    conv = conv.astype(np.float32)
    # Match original RMS before blending wet/dry
    rms_in = float(np.sqrt(np.mean(wav * wav) + 1e-10))
    rms_c = float(np.sqrt(np.mean(conv * conv) + 1e-10))
    if rms_c > 1e-6:
        conv = conv * (rms_in / rms_c)
    return ((1.0 - wet_mix) * wav + wet_mix * conv).astype(np.float32)


def _synth_noise(num_samples: int, sr: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "pink":
        white = rng.standard_normal(num_samples).astype(np.float32)
        freqs = np.fft.rfftfreq(num_samples, d=1.0 / sr)
        pink = np.fft.irfft(np.fft.rfft(white) / np.maximum(freqs, 20.0) ** 0.5, n=num_samples).astype(np.float32)
        return pink / (float(np.std(pink)) + 1e-6)
    if kind == "rumble":
        white = rng.standard_normal(num_samples).astype(np.float32)
        freqs = np.fft.rfftfreq(num_samples, d=1.0 / sr)
        rumb = np.fft.irfft(np.fft.rfft(white) * np.exp(-freqs / 160.0), n=num_samples).astype(np.float32)
        return rumb / (float(np.std(rumb)) + 1e-6)
    if kind == "clicks":
        sig = 0.04 * rng.standard_normal(num_samples).astype(np.float32)
        for _ in range(int(rng.integers(2, 10))):
            pos = int(rng.integers(0, max(1, num_samples - 200)))
            dec = np.exp(-np.arange(160, dtype=np.float32) / 18.0)
            sig[pos : pos + 160] += float(rng.uniform(0.5, 1.4)) * dec * rng.standard_normal(160).astype(np.float32)
        return sig / (float(np.std(sig)) + 1e-6)
    # room tone / gentle hum
    t = np.arange(num_samples, dtype=np.float32) / sr
    base = 50.0 if rng.random() < 0.5 else 60.0
    sig = 0.5 * np.sin(2.0 * math.pi * base * t) + 0.2 * rng.standard_normal(num_samples).astype(np.float32)
    return sig.astype(np.float32) / (float(np.std(sig)) + 1e-6)


class AcousticAugmenter:
    """Physical mobile-IME acoustic augmenter using real MIT/SLR28 RIRs & MUSAN noise/babble."""

    def __init__(
        self,
        acoustic_bank_dir: Path | None = None,
        sr: int = 16000,
        *,
        split: str = "all",
    ) -> None:
        self.sr = sr
        self.split = split
        self.rirs: list[np.ndarray] = []
        self.noises: list[np.ndarray] = []
        if acoustic_bank_dir is not None and acoustic_bank_dir.is_dir():
            rir_p = acoustic_bank_dir / "rirs_16k_fp16.pt"
            mus_p = acoustic_bank_dir / "musan_noises_16k_fp16.pt"
            if rir_p.is_file():
                raw = torch.load(rir_p, map_location="cpu", weights_only=False)
                all_rirs = [np.asarray(x, dtype=np.float32) for x in raw if len(x) >= 64]
                cut = max(1, int(len(all_rirs) * 0.85))
                if split == "train":
                    raw_split = all_rirs[:cut]
                elif split == "eval":
                    raw_split = all_rirs[cut:] if cut < len(all_rirs) else all_rirs[-1:]
                else:
                    raw_split = all_rirs
                # Pre-align and L2-normalize RIRs once at init (avoids repeated argmax/norm per clip).
                self.rirs = [p for p in (_prepare_causal_rir(r) for r in raw_split) if p is not None]
            if mus_p.is_file():
                raw = torch.load(mus_p, map_location="cpu", weights_only=False)
                all_noises = [np.asarray(x, dtype=np.float32) for x in raw if len(x) >= 8000]
                cut = max(1, int(len(all_noises) * 0.85))
                if split == "train":
                    self.noises = all_noises[:cut]
                elif split == "eval":
                    self.noises = all_noises[cut:] if cut < len(all_noises) else all_noises[-1:]
                else:
                    self.noises = all_noises
            print(
                f"[acoustic-bank:{split}] Loaded {len(self.rirs)} real RIRs + {len(self.noises)} MUSAN noise/babble clips",
                flush=True,
            )

    def corrupt_for_eval(
        self,
        wav: np.ndarray,
        *,
        snr_db: float,
        with_rir: bool = True,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Deterministically apply held-out real RIR + additive real MUSAN noise at exact target SNR (dB)."""
        if rng is None:
            rng = np.random.default_rng(20261215)
        x = np.asarray(wav, dtype=np.float32).copy()
        if len(x) < 160:
            return x
        if with_rir and self.rirs:
            rir = self.rirs[int(rng.integers(0, len(self.rirs)))]
            x = _fft_convolve_rir(x, rir, wet_mix=0.75, prealigned=True)
        sig_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
        if sig_rms > 1e-4:
            noise = self._sample_noise_segment(len(x), rng)
            noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
            x = x + noise * noise_rms
        peak = float(np.max(np.abs(x)) + 1e-8)
        if peak > 0.98:
            x = x * (0.98 / peak)
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def _sample_noise_segment(self, length: int, rng: np.random.Generator) -> np.ndarray:
        if self.noises and rng.random() < 0.80:
            clip = self.noises[int(rng.integers(0, len(self.noises)))]
            if len(clip) >= length:
                s0 = int(rng.integers(0, len(clip) - length + 1))
                seg = clip[s0 : s0 + length].copy()
            else:
                reps = (length + len(clip) - 1) // len(clip)
                seg = np.tile(clip, reps)[:length]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-10))
            if rms > 1e-5:
                return (seg / rms).astype(np.float32)
        kind = str(rng.choice(["pink", "rumble", "clicks", "hum"]))
        return _synth_noise(length, self.sr, kind, rng)

    def generate_silence_negative(
        self,
        rng: np.random.Generator,
        *,
        loud_prob: float = 0.50,
    ) -> np.ndarray:
        """Generate realistic 0.8..5.5s silence / quiet room-tone or loud ambient nonspeech (-24..-10 dBFS).

        When `loud_prob == 0.0` (e.g. Clean-First stage), emits only near-digital silence and quiet
        room-tone (-65..-24 dBFS) so short utterances are not crushed into premature `<eos>`.
        """
        dur = float(rng.uniform(0.8, 5.5))
        n = int(dur * self.sr)
        lp = max(0.0, min(1.0, float(loud_prob)))
        if float(rng.random()) >= lp:
            # Quiet branch: 40% digital thermal floor (-65..-45 dBFS), 60% quiet room tone (-45..-24 dBFS)
            if float(rng.random()) < 0.40:
                amp = 10.0 ** (float(rng.uniform(-65.0, -45.0)) / 20.0)
                return rng.standard_normal(n).astype(np.float32) * amp
            seg = self._sample_noise_segment(n, rng)
            amp = 10.0 ** (float(rng.uniform(-45.0, -24.0)) / 20.0)
            return np.clip(seg * amp, -0.95, 0.95).astype(np.float32)
        # Loud nonspeech branch: 60% street/cafe/babble, 20% clicks, 20% rumble
        loud_mode = float(rng.random())
        if loud_mode < 0.60:
            seg = self._sample_noise_segment(n, rng)
            amp = 10.0 ** (float(rng.uniform(-24.0, -10.0)) / 20.0)
            return np.clip(seg * amp, -0.95, 0.95).astype(np.float32)
        if loud_mode < 0.80:
            seg = _synth_noise(n, self.sr, "clicks", rng)
            amp = 10.0 ** (float(rng.uniform(-26.0, -12.0)) / 20.0)
            return np.clip(seg * amp, -0.95, 0.95).astype(np.float32)
        seg = _synth_noise(n, self.sr, "rumble", rng)
        amp = 10.0 ** (float(rng.uniform(-26.0, -12.0)) / 20.0)
        return np.clip(seg * amp, -0.95, 0.95).astype(np.float32)

    def augment_speech(
        self,
        wav: np.ndarray,
        rng: np.random.Generator,
        *,
        aug_strength: float = 0.70,
        max_sec: float = 18.0,
    ) -> np.ndarray:
        """Apply physical mobile-IME augmentation scaled by `aug_strength` (capped <= 3 simultaneous corruptions)."""
        x = np.ascontiguousarray(wav, dtype=np.float32)
        if len(x) < 1600:
            return x
        if rng.random() > aug_strength:
            # Clean speech pass (still clamp length and peak)
            max_n = int(max_sec * self.sr)
            return np.clip(x[:max_n], -1.0, 1.0)

        # Cap simultaneous active corruptions to <= 3 so we never stack 6-7 destructive transforms onto one clip.
        active = 0
        max_active = 3

        # 1. Speed perturbation (pitch-preserving WSOLA; keep short <1.2s clips intelligible & extreme >1.65x rare)
        is_short_real = len(x) < int(1.2 * self.sr)
        r_spd = float(rng.random())
        if active < max_active and r_spd < 0.28:
            if is_short_real:
                # Mirror augment_speech_paired guard: never apply 1.65-2.05x speedup to <1.2s clips.
                speed = float(rng.uniform(0.85, 1.25))
            elif r_spd < 0.16:
                speed = float(rng.uniform(1.10, 1.45))
            elif r_spd < 0.25:
                speed = float(rng.uniform(0.75, 0.92))
            else:
                speed = float(rng.uniform(1.65, 2.05))
            x = _wsola_time_scale(x, speed, sr=self.sr)
            active += 1

        # 2. Real MIT/SLR28 RIR convolution (38% prob when bank available)
        if active < max_active and self.rirs and rng.random() < 0.38:
            rir = self.rirs[int(rng.integers(0, len(self.rirs)))]
            x = _fft_convolve_rir(x, rir, wet_mix=float(rng.uniform(0.40, 0.85)), prealigned=True)
            active += 1

        # 3. Additive MUSAN noise/babble (55% prob: 85% in +5..+22 dB, 15% hard tail -2..+5 dB)
        if active < max_active and rng.random() < 0.55:
            sig_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
            if sig_rms > 1e-5:
                snr_db = float(rng.uniform(5.0, 22.0)) if rng.random() < 0.85 else float(rng.uniform(-2.0, 5.0))
                noise = self._sample_noise_segment(len(x), rng)
                noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                x = x + noise * noise_rms
                active += 1

        # 4. Mobile MEMS mic EQ or Bluetooth HFP band-limiting (mutually exclusive, 40% / 10%)
        if active < max_active:
            r_eq = float(rng.random())
            if r_eq < 0.40:
                x = _apply_mems_mic_eq(x, self.sr, rng)
                active += 1
            elif r_eq < 0.50:
                x = _apply_bluetooth_hfp_bandlimit(x, self.sr, rng)
                active += 1

        # 5. Push-to-talk AGC onset fade (10%) or Whisper weak-volume gain (15%)
        if active < max_active and rng.random() < 0.10:
            x = _apply_ptt_leading_agc_fade(x, self.sr, rng)
            active += 1
        elif active < max_active and rng.random() < 0.15:
            cur_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
            target_db = float(rng.uniform(-52.0, -20.0))
            target_rms = 10.0 ** (target_db / 20.0)
            if cur_rms > 1e-6:
                x = x * (target_rms / cur_rms)
                x = x + rng.standard_normal(len(x)).astype(np.float32) * (target_rms * 0.08)
                active += 1

        if rng.random() < 0.30:
            lead = int(rng.uniform(0.05, 0.40) * self.sr)
            tail = int(rng.uniform(0.05, 0.45) * self.sr)
            floor = 10.0 ** (float(rng.uniform(-60.0, -42.0)) / 20.0)
            x = np.concatenate(
                [
                    rng.standard_normal(lead).astype(np.float32) * floor,
                    x,
                    rng.standard_normal(tail).astype(np.float32) * floor,
                ]
            )

        max_n = int(max_sec * self.sr)
        if len(x) > max_n:
            x = x[:max_n]
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def augment_speech_paired(
        self,
        wav: np.ndarray,
        rng: np.random.Generator,
        *,
        aug_strength: float = 0.70,
        max_sec: float = 18.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Two-stage Geometry -> Acoustic augmentation returning frame-aligned `(clean_aligned, noisy)`.

        Applies WSOLA speed perturbation and lead/tail padding BEFORE branching clean vs noisy so
        clean-feature denoising distillation (`enc_v10(noisy) -> enc_hf(clean_aligned)`) has exact
        sample-for-sample temporal alignment (zero WSOLA / padding frame drift!).
        """
        x = np.ascontiguousarray(wav, dtype=np.float32)
        max_n = int(max_sec * self.sr)
        if len(x) < 1600:
            c = np.clip(x[:max_n], -1.0, 1.0).astype(np.float32)
            return c, c.copy()

        do_aug = float(rng.random()) <= aug_strength
        is_short_real = len(x) < int(1.2 * self.sr)
        active = 0
        max_active = 3

        # Stage 1 (Geometry — shared identically between clean_aligned and noisy!)
        if do_aug:
            r_spd = float(rng.random())
            if r_spd < 0.28:
                if is_short_real:
                    # Keep short (<1.2s) real clips intelligible (no 1.65-2.05x speedups that erase 1-syllable words)
                    speed = float(rng.uniform(0.85, 1.25))
                elif r_spd < 0.16:
                    speed = float(rng.uniform(1.10, 1.45))
                elif r_spd < 0.25:
                    speed = float(rng.uniform(0.75, 0.92))
                else:
                    speed = float(rng.uniform(1.65, 2.05))
                x = _wsola_time_scale(x, speed, sr=self.sr)
                active += 1

        pad_lead = 0
        pad_tail = 0
        if do_aug and rng.random() < 0.30:
            max_pad = 0.15 if is_short_real else 0.40
            pad_lead = int(rng.uniform(0.02 if is_short_real else 0.05, max_pad) * self.sr)
            pad_tail = int(rng.uniform(0.02 if is_short_real else 0.05, 0.15 if is_short_real else 0.45) * self.sr)

        if pad_lead > 0 or pad_tail > 0:
            clean = np.concatenate(
                [
                    np.zeros(pad_lead, dtype=np.float32),
                    x,
                    np.zeros(pad_tail, dtype=np.float32),
                ]
            )
        else:
            clean = x.copy()

        if len(clean) > max_n:
            clean = clean[:max_n]
        clean = np.clip(clean, -1.0, 1.0).astype(np.float32)

        if not do_aug:
            return clean, clean.copy()

        # Stage 2 (Acoustic corruptions on `noisy` ONLY; RIR is already direct-path peak-aligned!)
        noisy = clean.copy()
        if active < max_active and self.rirs and rng.random() < 0.38:
            rir = self.rirs[int(rng.integers(0, len(self.rirs)))]
            noisy = _fft_convolve_rir(noisy, rir, wet_mix=float(rng.uniform(0.40, 0.85)), prealigned=True)
            active += 1

        if active < max_active and rng.random() < 0.55:
            sig_rms = float(np.sqrt(np.mean(noisy * noisy) + 1e-10))
            if sig_rms > 1e-5:
                if is_short_real:
                    snr_db = float(rng.uniform(12.0, 24.0))
                else:
                    snr_db = float(rng.uniform(5.0, 22.0)) if rng.random() < 0.85 else float(rng.uniform(-2.0, 5.0))
                noise = self._sample_noise_segment(len(noisy), rng)
                noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                noisy = noisy + noise * noise_rms
                active += 1

        if active < max_active:
            r_eq = float(rng.random())
            if r_eq < 0.40:
                noisy = _apply_mems_mic_eq(noisy, self.sr, rng)
                active += 1
            elif r_eq < 0.50:
                noisy = _apply_bluetooth_hfp_bandlimit(noisy, self.sr, rng)
                active += 1

        if (not is_short_real) and active < max_active and rng.random() < 0.10:
            noisy = _apply_ptt_leading_agc_fade(noisy, self.sr, rng)
            active += 1
        elif (not is_short_real) and active < max_active and rng.random() < 0.15:
            cur_rms = float(np.sqrt(np.mean(noisy * noisy) + 1e-10))
            target_db = float(rng.uniform(-52.0, -20.0))
            target_rms = 10.0 ** (target_db / 20.0)
            if cur_rms > 1e-6:
                noisy = noisy * (target_rms / cur_rms)
                noisy = noisy + rng.standard_normal(len(noisy)).astype(np.float32) * (target_rms * 0.08)
                active += 1

        if pad_lead > 0 or pad_tail > 0:
            floor = 10.0 ** (float(rng.uniform(-60.0, -42.0)) / 20.0)
            noisy = noisy + rng.standard_normal(len(noisy)).astype(np.float32) * floor

        noisy = np.clip(noisy[: len(clean)], -1.0, 1.0).astype(np.float32)
        return clean, noisy


# ---------------------------------------------------------------------------
# 4. Sharded Speech Corpus (Real + Synth + YT CC-BY) with Disjoint Val & Repeat Caps
# ---------------------------------------------------------------------------

_LATIN_ENTITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.\-+#]{1,24}")
_CJK_PHRASE_RE = re.compile(r"[\u4e00-\u9fff]{2,4}")


def extract_hotwords_from_text(text: str, max_words: int = 3) -> list[str]:
    """Extract salient English technical terms or 2-4 char CJK entities for `<ctx>` hotword conditioning."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _LATIN_ENTITY_RE.findall(text):
        low = m.lower()
        if low in ("the", "and", "for", "that", "this", "with", "you", "are", "was", "have", "from", "not"):
            continue
        if low not in seen:
            seen.add(low)
            out.append(m)
            if len(out) >= max_words:
                return out
    cjk_spans = _CJK_PHRASE_RE.findall(text)
    for sp in cjk_spans:
        if sp not in seen and len(sp) >= 2:
            seen.add(sp)
            out.append(sp)
            if len(out) >= max_words:
                break
    return out


def router_prior_for_lang(lang: str) -> dict[str, float]:
    """Router Prior Bias (RPB) anchoring regional Mandarin -> pack_cmn (0% Yue leak)."""
    if lang == "yue":
        return {"cmn": -0.2, "en": 0.0, "yue": 0.5}
    if lang == "en":
        return {"cmn": -0.2, "en": 0.5, "yue": -0.5}
    return {"cmn": 0.5, "en": 0.0, "yue": -0.5}


class _TarLRUCache:
    def __init__(self, max_open: int = 32) -> None:
        self.max_open = max_open
        self._cache: OrderedDict[str, tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]] = OrderedDict()

    def read_member(self, tar_path: Path, member_name: str) -> bytes | None:
        key = str(tar_path)
        entry = self._cache.get(key)
        if entry is None:
            if not tar_path.is_file():
                return None
            tf = tarfile.open(tar_path, "r")
            idx = {m.name: m for m in tf.getmembers() if m.isfile()}
            entry = (tf, idx)
            self._cache[key] = entry
            if len(self._cache) > self.max_open:
                _, (old_tf, _) = self._cache.popitem(last=False)
                try:
                    old_tf.close()
                except Exception:
                    pass
        else:
            self._cache.move_to_end(key)
        tf, idx = entry
        ti = idx.get(member_name)
        if ti is None:
            return None
        fobj = tf.extractfile(ti)
        return fobj.read() if fobj is not None else None

    def close(self) -> None:
        for _, (tf, _) in self._cache.items():
            try:
                tf.close()
            except Exception:
                pass
        self._cache.clear()


class ShardedSpeechCorpus:
    """Zero-NC, EvalIsolator-guarded, source-capped, disjoint-val sharded speech loader.

    Reads:
      - `data_dir/real_shards/*.jsonl` + matching `.tar`
      - `data_dir/synth_verified_clean.jsonl` (VoxCPM2 2B + Qwen3-TTS-1.7B ASR-filtered)
      - `data_dir/yt_ccby_shards/*.jsonl` + matching `.tar` (if present)
    Applies:
      - `<SpeakerN>: ` tag stripping on all ASR transcripts (MNSC hygiene)
      - OpenCC `t2s` Traditional -> Simplified normalization for `lang == "cmn"` ONLY
        (keeps `lang == "yue"` in authentic Traditional HK Chinese!)
      - Deterministic hash-based disjoint train/val split (`sha256(norm) % 100 == 0` -> val)
      - Hard `zoengjyutgaai <= 3.5%` sampling cap & per-source repeat epoch caps
      - `<ctx>` positive hotword & cross-utterance distractor negative generation
    """

    def __init__(
        self,
        data_dir: Path,
        isolator: EvalIsolator,
        *,
        val_mod: int = 100,
        max_val_samples: int = 160,
        zoengjyutgaai_max_share: float = 0.035,
        synth_max_share: float = 0.15,
        synth_max_mer_cmn: float = 0.15,
        synth_max_mer_yue: float = 0.20,
        small_source_max_epochs: int = 4,
        synth_max_epochs: int = 2,
        large_source_max_epochs: int = 8,
        exclude_sources: Sequence[str] = (),
        exclude_anneal_sources: Sequence[str] = (),
        csw_boost: float = 1.0,
        en_boost: float = 1.0,
        source_weight_mults: dict[str, float] | None = None,
        pool_min_clips: int = 200,
        small_anneal_decay: float = 0.05,
        seed: int = 20261214,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.isolator = isolator
        self.exclude_sources = tuple(s.strip().lower() for s in exclude_sources if s and s.strip())
        self.exclude_anneal_sources = tuple(s.strip().lower() for s in exclude_anneal_sources if s and s.strip())
        self.csw_boost = max(1.0, float(csw_boost))
        self.en_boost = max(1.0, float(en_boost))
        self.source_weight_mults = {
            str(k).strip().lower(): max(0.0, float(v))
            for k, v in (source_weight_mults or {}).items()
            if str(k).strip()
        }
        self.pool_min_clips = max(0, int(pool_min_clips))
        self.small_anneal_decay = max(0.0, float(small_anneal_decay))
        self.zoengjyutgaai_max_share = zoengjyutgaai_max_share
        self.synth_max_share = synth_max_share
        self.synth_max_mer_cmn = synth_max_mer_cmn
        self.synth_max_mer_yue = synth_max_mer_yue
        self.small_source_max_epochs = small_source_max_epochs
        self.synth_max_epochs = synth_max_epochs
        self.large_source_max_epochs = large_source_max_epochs
        self.rng = random.Random(seed)
        self._tar_cache = _TarLRUCache(max_open=32)

        self.train_by_source: dict[str, list[dict[str, Any]]] = {}
        self.source_meta: dict[str, dict[str, Any]] = {}
        self.val_items: list[dict[str, Any]] = []
        self.hotword_bank: list[str] = []
        self.stats: dict[str, int] = {
            "total_indexed": 0,
            "train_total": 0,
            "val_total": 0,
            "dropped_leaked": 0,
            "dropped_empty": 0,
            "dropped_yue_leak": 0,
            "dropped_missing_tar": 0,
            "dropped_excluded": 0,
            "dropped_synth_mer": 0,
            "synth_indexed": 0,
            "synth_dropped_missing_tar": 0,
        }

        train_hashes: set[str] = set()
        val_hashes: set[str] = set()
        val_pool_by_bucket: dict[str, list[dict[str, Any]]] = {}

        def _ingest_row(row: dict[str, Any], tar_path: Path, is_synth: bool = False) -> None:
            if not tar_path.is_file():
                self.stats["dropped_missing_tar"] += 1
                return
            source = str(row.get("source") or row.get("dataset") or tar_path.stem).strip()
            if is_blacklisted_source(source) or uses_qwen_asr_transcript(row):
                self.stats["dropped_leaked"] += 1
                return
            if self.exclude_sources:
                s_low = source.lower()
                if any(ex in s_low for ex in self.exclude_sources):
                    self.stats["dropped_excluded"] += 1
                    return
            lang_raw = str(row.get("lang", "cmn")).strip().lower()
            if lang_raw in ("zh", "zh-cn", "zh-tw", "zh_cn", "zh_tw", "mandarin"):
                lang = "cmn"
            elif lang_raw in ("zh-hk", "cantonese", "yue_hant_hk"):
                lang = "yue"
            elif lang_raw.startswith("en"):
                lang = "en"
            else:
                lang = lang_raw if lang_raw in ("cmn", "yue", "en") else "cmn"

            raw_txt = str(row.get("text") or row.get("transcript") or "").strip()
            txt = normalize_asr_transcript(raw_txt, lang)
            if len(txt) < 1 or len(txt) > 450:
                self.stats["dropped_empty"] += 1
                return
            if not is_clean_cantonese_guard(txt, lang):
                self.stats["dropped_yue_leak"] += 1
                return
            if is_synth:
                asr_mer = row.get("asr_mer")
                if asr_mer is not None:
                    mer_cap = self.synth_max_mer_yue if lang == "yue" else self.synth_max_mer_cmn
                    if float(asr_mer) > mer_cap:
                        self.stats["dropped_synth_mer"] += 1
                        return
            aid = str(row.get("id", row.get("audio_id", "")))
            leaked, _ = isolator.is_leaked(txt, source_tag=source, audio_id=aid)
            if row.get("original_id") in isolator.audio_ids:
                leaked = True
            if leaked:
                self.stats["dropped_leaked"] += 1
                return

            norm_key = normalize_for_isolation(txt)
            h_int = int(hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:8], 16)
            is_val_bucket = (h_int % val_mod == 0)
            if is_val_bucket and is_synth:
                # Never leak held-out validation sentences via synthetic duplicates
                self.stats["dropped_leaked"] += 1
                return
            is_val = is_val_bucket and (not is_synth)

            accent = str(row.get("accent", ""))
            is_csw_flag = bool(row.get("is_csw", False)) or is_wild_csw(txt)
            is_regional = ("regional" in source.lower()) or ("southwestern" in source.lower()) or (accent not in ("", "cmn", "yue", "en"))

            rec = {
                "tar": str(tar_path),
                "member": str(row["member"]),
                "duration": float(row.get("duration") or row.get("dur") or 0),
                "text": txt,
                "lang": lang,
                "source": source,
                "is_csw": is_csw_flag,
                "is_regional": is_regional,
                "is_synth": is_synth,
            }
            self.stats["total_indexed"] += 1
            if is_synth:
                self.stats["synth_indexed"] += 1

            # Collect hotword candidates for cross-utterance distractors
            if not is_val and len(self.hotword_bank) < 8000 and (h_int % 17 == 0):
                self.hotword_bank.extend(extract_hotwords_from_text(txt, max_words=2))

            if is_val:
                val_hashes.add(norm_key)
                bkey = "csw" if is_csw_flag else ("regional_cmn" if (is_regional and lang == "cmn") else lang)
                val_pool_by_bucket.setdefault(bkey, []).append(rec)
            else:
                train_hashes.add(norm_key)
                s_key = self._canonical_source_key(source, lang, is_synth)
                if (not is_synth) and is_csw_flag and ("csw" not in s_key):
                    s_key = f"real:{lang}:pooled_wild_csw"
                self.train_by_source.setdefault(s_key, []).append(rec)
                if s_key not in self.source_meta:
                    s_low = source.lower()
                    k_low = s_key.lower()
                    anneal_excl = bool(
                        self.exclude_anneal_sources
                        and any((ex in s_low or ex in k_low) for ex in self.exclude_anneal_sources)
                    )
                    self.source_meta[s_key] = {
                        "lang": lang,
                        "is_synth": is_synth,
                        "is_zoeng": "zoengjyutgaai" in s_low,
                        "is_regional": bool(is_regional and lang == "cmn"),
                        "is_csw_source": bool("csw" in k_low),
                        "is_anneal_excluded": anneal_excl,
                        "seen": 0,
                        "cursor": 0,
                    }

        # 1. Real shards
        real_dir = self.data_dir / "real_shards"
        if real_dir.is_dir():
            for jp in sorted(real_dir.glob("*.jsonl")):
                tp = jp.with_suffix(".tar")
                if not tp.is_file():
                    continue
                with jp.open("r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            row = json.loads(s)
                        except Exception:
                            continue
                        _ingest_row(row, tp, is_synth=False)

        # 2. ASR-filtered synthetic clips (VoxCPM2 2B + Qwen3-TTS-1.7B)
        synth_clean = self.data_dir / "synth_verified_clean.jsonl"
        if synth_clean.is_file():
            with synth_clean.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except Exception:
                        continue
                    sdir = str(row.get("shard_dir") or "").strip()
                    shard_name = str(row.get("shard") or row.get("tar") or "").strip()
                    sdir_name = Path(sdir).name if sdir else ""
                    cand_tars = [
                        Path(sdir) / shard_name if (sdir and shard_name) else Path(""),
                        self.data_dir / sdir / shard_name if (sdir and shard_name) else Path(""),
                        self.data_dir / sdir_name / shard_name if (sdir_name and shard_name) else Path(""),
                        self.data_dir / "synth_csw_voxcpm2" / shard_name if shard_name else Path(""),
                        self.data_dir / "synth_csw_qwen17b" / shard_name if shard_name else Path(""),
                        self.data_dir / "synth_csw_qwen3tts" / shard_name if shard_name else Path(""),
                    ]
                    tp = next((p for p in cand_tars if str(p) and p.is_file()), Path(""))
                    if str(tp):
                        _ingest_row(row, tp, is_synth=True)
                    else:
                        self.stats["synth_dropped_missing_tar"] += 1

        # 3. YouTube CC-BY & mined v3 real speech shards (if present)
        for extra_sub in ("yt_ccby_shards", "mined_v3_shards"):
            ex_dir = self.data_dir / extra_sub
            if ex_dir.is_dir():
                for jp in sorted(ex_dir.glob("*.jsonl")):
                    tp = jp.with_suffix(".tar")
                    if not tp.is_file():
                        continue
                    with jp.open("r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                row = json.loads(s)
                            except Exception:
                                continue
                            _ingest_row(row, tp, is_synth=False)

        # Strictly verify zero train/val text overlap
        overlap = train_hashes & val_hashes
        assert not overlap, f"Train/val overlap detected ({len(overlap)} texts)!"

        # Round-robin interleave held-out validation across cmn / csw / en / regional_cmn / yue
        # so ANY prefix slice val_items[:K] is strictly stratified across all 5 buckets!
        bucket_keys = sorted(val_pool_by_bucket.keys())
        per_bucket = max(8, max_val_samples // max(len(bucket_keys), 1))
        bucket_slices: list[list[dict[str, Any]]] = []
        for bkey in bucket_keys:
            pool = val_pool_by_bucket[bkey]
            r_val = random.Random(20261214)
            r_val.shuffle(pool)
            picked = []
            for rec in pool[:per_bucket]:
                rec["val_bucket"] = bkey
                picked.append(rec)
            bucket_slices.append(picked)
        max_blen = max((len(s) for s in bucket_slices), default=0)
        for i in range(max_blen):
            for s in bucket_slices:
                if i < len(s):
                    self.val_items.append(s[i])
        self.val_items = self.val_items[:max_val_samples]

        # Pool tiny (< pool_min_clips) fragments into canonical pooled buckets BEFORE weights/sharding
        if self.pool_min_clips > 0:
            merged_sources: dict[str, list[dict[str, Any]]] = {}
            merged_meta: dict[str, dict[str, Any]] = {}
            for s_key in sorted(self.train_by_source.keys()):
                recs = self.train_by_source[s_key]
                meta = self.source_meta[s_key]
                if len(recs) < self.pool_min_clips and not meta["is_zoeng"]:
                    pfx = "synth" if meta["is_synth"] else "real"
                    kind = (
                        "pooled_regional"
                        if meta.get("is_regional")
                        else ("pooled_csw" if meta.get("is_csw_source") else "pooled_small")
                    )
                    ex_sfx = "_noanneal" if meta.get("is_anneal_excluded") else ""
                    dst_key = f"{pfx}:{meta['lang']}:{kind}{ex_sfx}"
                else:
                    dst_key = s_key
                merged_sources.setdefault(dst_key, []).extend(recs)
                if dst_key not in merged_meta:
                    merged_meta[dst_key] = dict(meta)
                    merged_meta[dst_key]["seen"] = 0
                    merged_meta[dst_key]["cursor"] = 0
            self.train_by_source = merged_sources
            self.source_meta = merged_meta

        # Shuffle each training source pool, lock pre-shard `n_full`, and set strict per-source repeat caps
        for s_key, recs in self.train_by_source.items():
            self.rng.shuffle(recs)
            meta = self.source_meta[s_key]
            n = len(recs)
            meta["n_full"] = n
            if meta["is_synth"]:
                max_ep = self.synth_max_epochs
            elif n < 5000:
                max_ep = self.small_source_max_epochs
            else:
                max_ep = self.large_source_max_epochs
            meta["max_draws"] = max(n, n * max_ep)
            self.stats["train_total"] += n
        self.stats["val_total"] = len(self.val_items)

        if not self.hotword_bank:
            self.hotword_bank = ["GitHub", "Docker", "Kubernetes", "PyTorch", "OAuth2", "API", "Cloudflare", "DeepSeek"]

        self._compute_source_weights()
        bkt_sft, bkt_ann = self.compute_bucket_shares()
        print(
            f"[stage3-corpus] Indexed train={self.stats['train_total']:,} (synth={self.stats['synth_indexed']:,}, "
            f"synth_missing_tar={self.stats['synth_dropped_missing_tar']:,}, synth_mer_drop={self.stats['dropped_synth_mer']:,}) "
            f"across {len(self.train_by_source)} sources | disjoint_val={self.stats['val_total']} "
            f"| dropped={self.stats['dropped_leaked']+self.stats['dropped_empty']+self.stats['dropped_yue_leak']}\n"
            f"[stage3-shares] sft={bkt_sft} | anneal={bkt_ann}",
            flush=True,
        )

    @staticmethod
    def _canonical_source_key(source: str, lang: str, is_synth: bool) -> str:
        low = source.lower()
        prefix = "synth:" if is_synth else "real:"
        tag = re.sub(r"[^a-z0-9_]+", "_", low.split("/")[-1])[:36]
        return f"{prefix}{lang}:{tag}"

    def _compute_source_weights(self) -> None:
        self._source_keys = sorted(self.train_by_source.keys())

        def _normalize_weights(raw_w: list[float]) -> list[float]:
            tot = sum(raw_w)
            if tot <= 0.0:
                raw_w = [
                    float(len(self.train_by_source[k])) if len(self.train_by_source[k]) >= 5000 else 0.0
                    for k in self._source_keys
                ]
                tot = sum(raw_w)
                if tot <= 0.0:
                    raw_w = [float(len(self.train_by_source[k])) for k in self._source_keys]
                    tot = sum(raw_w)

            probs = [w / max(tot, 1e-12) for w in raw_w]
            # Hard cap CanCLID/zoengjyutgaai <= 3.5% total sampling probability!
            for i, k in enumerate(self._source_keys):
                if self.source_meta[k]["is_zoeng"] and probs[i] > self.zoengjyutgaai_max_share:
                    excess = probs[i] - self.zoengjyutgaai_max_share
                    probs[i] = self.zoengjyutgaai_max_share
                    other_sum = sum(
                        probs[j]
                        for j in range(len(probs))
                        if j != i and not self.source_meta[self._source_keys[j]]["is_zoeng"]
                    )
                    if other_sum > 0:
                        for j in range(len(probs)):
                            if j != i and not self.source_meta[self._source_keys[j]]["is_zoeng"]:
                                probs[j] += excess * (probs[j] / other_sum)
            # Hard cap total synthetic sampling probability <= synth_max_share (15%) so >=85% is ALWAYS real human speech!
            synth_sum = sum(probs[i] for i, k in enumerate(self._source_keys) if self.source_meta[k]["is_synth"])
            real_sum = sum(probs[i] for i, k in enumerate(self._source_keys) if not self.source_meta[k]["is_synth"])
            if synth_sum > self.synth_max_share and real_sum > 0.0:
                s_scale = self.synth_max_share / synth_sum
                r_scale = (1.0 - self.synth_max_share) / real_sum
                for i, k in enumerate(self._source_keys):
                    probs[i] *= s_scale if self.source_meta[k]["is_synth"] else r_scale
            # Cap combined studio read-speech AISHELL-1 + AISHELL-3 share <= 20% so wild speech / CSW / dialects dominate.
            aishell_idx = [i for i, k in enumerate(self._source_keys) if ("aishell1" in k or "aishell3" in k)]
            aishell_sum = sum(probs[i] for i in aishell_idx)
            aishell_cap = 0.20
            if aishell_idx and aishell_sum > aishell_cap:
                other_idx = [
                    i
                    for i in range(len(probs))
                    if i not in aishell_idx and not self.source_meta[self._source_keys[i]]["is_synth"]
                ]
                other_sum = sum(probs[i] for i in other_idx)
                if other_sum > 0.0:
                    excess = aishell_sum - aishell_cap
                    a_scale = aishell_cap / aishell_sum
                    for i in aishell_idx:
                        probs[i] *= a_scale
                    for i in other_idx:
                        probs[i] += excess * (probs[i] / other_sum)
            return probs

        raw_w: list[float] = []
        raw_w_anneal: list[float] = []
        for k in self._source_keys:
            meta = self.source_meta[k]
            n_eff = max(1, int(meta.get("n_full") or len(self.train_by_source[k])))
            # Pre-shard sub-linear smoothing (n_full ** 0.60) prevents giant corpora from drowning out
            # yue/CSW/regional AND eliminates 4.44x-11.1x <12-clip inflation across forked workers!
            base_w = float(n_eff) ** 0.60
            if meta["is_synth"]:
                base_w *= 0.85
            elif self.csw_boost > 1.0 and ("csw" in k):
                base_w *= self.csw_boost
            elif self.en_boost > 1.0 and meta["lang"] == "en":
                base_w *= self.en_boost
            if self.source_weight_mults:
                k_low = k.lower()
                for sub, mult in self.source_weight_mults.items():
                    if sub in k_low:
                        base_w *= mult

            # Enforce max_draws repeat cap in BOTH normal SFT and clean annealing:
            # synthetic hard-mutes at 0.0; capped real sources decay (0.25x SFT / small_anneal_decay in annealing).
            if meta["seen"] >= meta["max_draws"]:
                raw_w.append(0.0 if meta["is_synth"] else (base_w * 0.25))
            else:
                raw_w.append(base_w)

            if not self._allowed_in_real_only(k):
                raw_w_anneal.append(0.0)
            elif meta["seen"] >= meta["max_draws"]:
                raw_w_anneal.append(base_w * self.small_anneal_decay)
            else:
                raw_w_anneal.append(base_w)

        self._source_weights = _normalize_weights(raw_w)
        self._anneal_source_weights = _normalize_weights(raw_w_anneal) if sum(raw_w_anneal) > 0.0 else list(self._source_weights)

    def compute_bucket_shares(self) -> tuple[dict[str, float], dict[str, float]]:
        """Return effective `(sft_pct, anneal_pct)` sampling shares by `(cmn, csw, regional_cmn, yue, en)`."""
        def _agg(weights: Sequence[float]) -> dict[str, float]:
            tot: dict[str, float] = {}
            for k, w in zip(self._source_keys, weights):
                m = self.source_meta[k]
                if "csw" in k or m.get("is_csw_source"):
                    b = "csw"
                elif m.get("is_regional") and m["lang"] == "cmn":
                    b = "regional_cmn"
                else:
                    b = str(m["lang"])
                tot[b] = tot.get(b, 0.0) + float(w)
            return {bk: round(100.0 * v, 1) for bk, v in sorted(tot.items()) if v > 0.0}

        return _agg(self._source_weights), _agg(self._anneal_source_weights)

    def shard_for_worker(self, wid: int, num_workers: int, *, step_offset: int = 0) -> None:
        """Partition every source pool disjointly for forked worker `wid` and reshuffle independently.

        Eliminates the 12x duplicate-prefix replay bug across forked workers and advances cursor on --resume.
        """
        nw = max(1, int(num_workers))
        w_idx = int(wid) % nw
        self.rng = random.Random(20261214 + w_idx * 9973 + int(step_offset) * 1009)
        for s_key in list(self.train_by_source.keys()):
            full_pool = self.train_by_source[s_key]
            n_full = len(full_pool)
            if n_full >= nw:
                shard = full_pool[w_idx::nw]
            else:
                shard = list(full_pool)
            self.rng.shuffle(shard)
            self.train_by_source[s_key] = shard
            meta = self.source_meta[s_key]
            meta["cursor"] = (int(step_offset) * 3 + w_idx * 17) % max(1, len(shard))
            meta["seen"] = 0
            meta["max_draws"] = max(len(shard), int(math.ceil(meta["max_draws"] / float(nw))))
        self._compute_source_weights()

    def _allowed_in_real_only(self, s_key: str) -> bool:
        meta = self.source_meta[s_key]
        return (not meta["is_synth"]) and (not meta.get("is_anneal_excluded", False))

    def sample_batch_lang(self, *, real_only: bool = False) -> str:
        """Pick a target language for a language-homogeneous micro-batch matching exact source weights."""
        if not self._source_keys:
            return "cmn"
        active_w = self._anneal_source_weights if real_only else self._source_weights
        cand_idxs = [
            i
            for i, k_s in enumerate(self._source_keys)
            if active_w[i] > 0.0 and ((not real_only) or self._allowed_in_real_only(k_s))
        ]
        if not cand_idxs:
            cand_idxs = list(range(len(self._source_keys)))
        w = [active_w[i] for i in cand_idxs]
        pick = self.rng.choices(cand_idxs, weights=w, k=1)[0]
        return str(self.source_meta[self._source_keys[pick]]["lang"])

    def sample_train_record(
        self,
        *,
        real_only: bool = False,
        target_lang: str | None = None,
    ) -> tuple[dict[str, Any], np.ndarray] | None:
        if not self._source_keys:
            return None
        for _ in range(16):
            active_w = self._anneal_source_weights if real_only else self._source_weights
            cand_idxs = [
                i
                for i, k_s in enumerate(self._source_keys)
                if active_w[i] > 0.0
                and ((not real_only) or self._allowed_in_real_only(k_s))
                and (target_lang is None or self.source_meta[k_s]["lang"] == target_lang)
            ]
            if not cand_idxs and target_lang is not None:
                cand_idxs = [
                    i
                    for i, k_s in enumerate(self._source_keys)
                    if active_w[i] > 0.0
                    and ((not real_only) or self._allowed_in_real_only(k_s))
                ]
            if cand_idxs:
                r_keys = [self._source_keys[i] for i in cand_idxs]
                r_w = [active_w[i] for i in cand_idxs]
                k = self.rng.choices(r_keys, weights=r_w, k=1)[0]
            else:
                k = self.rng.choices(self._source_keys, weights=active_w, k=1)[0]
            pool = self.train_by_source[k]
            meta = self.source_meta[k]
            idx = meta["cursor"] % len(pool)
            meta["cursor"] += 1
            meta["seen"] += 1
            if meta["cursor"] % len(pool) == 0:
                self.rng.shuffle(pool)
            if meta["seen"] == meta["max_draws"]:
                action = "muting to prevent overfit" if meta["is_synth"] else "decaying to 0.25x floor (unmuted in clean annealing)"
                print(
                    f"[stage3-cap] Source '{k}' hit repeat cap ({meta['seen']:,} draws over {len(pool):,} clips) -> {action}.",
                    flush=True,
                )
                self._compute_source_weights()
            rec = pool[idx]
            wav = self.load_wav(rec)
            if wav is not None and len(wav) >= 1600:
                return rec, wav
        return None

    def load_wav(self, rec: dict[str, Any]) -> np.ndarray | None:
        raw = self._tar_cache.read_member(Path(rec["tar"]), rec["member"])
        if raw is None:
            return None
        return decode_audio_bytes_16k(raw)

    def make_hotword_ctx(
        self,
        text: str,
        *,
        pos_prob: float = 0.35,
        neg_prob: float = 0.25,
    ) -> str:
        """Build realistic `<ctx>` string (1..12 entities with varied hit ratios 0%/25%/50%/100%)."""
        r = self.rng.random()
        if r < pos_prob:
            pos = extract_hotwords_from_text(text, max_words=6)
            # Vary total list length up to 12 entities so 8-entity contextasr prompts are strictly in-distribution!
            n_dist = self.rng.randint(0, 8)
            dists = [
                w
                for w in self.rng.sample(self.hotword_bank, min(n_dist + 4, len(self.hotword_bank)))
                if w not in text
            ][:n_dist]
            combined = pos + dists
            self.rng.shuffle(combined)
            return ",".join(combined[:12])
        if r < pos_prob + neg_prob:
            n_dist = self.rng.randint(2, 10)
            dists = [
                w
                for w in self.rng.sample(self.hotword_bank, min(n_dist + 4, len(self.hotword_bank)))
                if w not in text
            ][:n_dist]
            return ",".join(dists)
        return ""

    def close(self) -> None:
        self._tar_cache.close()


# ---------------------------------------------------------------------------
# 5. CausalAuTEncoder Loader (v4.3 L Drive auto-detect / Qwen3-ASR 1.7B / 0.6B / Pruned 12L)
# ---------------------------------------------------------------------------

V43_L_DRIVE_CANDIDATES: tuple[str, ...] = (
    "/content/drive/MyDrive/songyan_v10/encoders/v43_l_encoder.pt",
    "/content/drive/MyDrive/songyan_asr/v43_L/best.pt",
    "/content/drive/MyDrive/songyan_asr/v43_l/best.pt",
    "/content/drive/MyDrive/songyan_asr/phase1_L/best.pt",
    "/content/drive/MyDrive/songyan_asr/tier_L/best.pt",
)


def _import_songyan_asr() -> tuple[Any, Any, Any]:
    """Import SongyanASRConfig, TIER_PRESETS, CausalAuTEncoder from bundled src or sibling songyan-asr."""
    try:
        from songyan_asr.config import SongyanASRConfig, TIER_PRESETS
        from songyan_asr.model import CausalAuTEncoder
        return SongyanASRConfig, TIER_PRESETS, CausalAuTEncoder
    except ImportError:
        root = Path(__file__).resolve().parent.parent.parent
        sibling = root.parent / "songyan-asr" / "src"
        if sibling.is_dir() and str(sibling) not in sys.path:
            sys.path.insert(0, str(sibling))
        from songyan_asr.config import SongyanASRConfig, TIER_PRESETS
        from songyan_asr.model import CausalAuTEncoder
        return SongyanASRConfig, TIER_PRESETS, CausalAuTEncoder


def _load_qwen3_audio_tower_sd(repo_id: str) -> dict[str, torch.Tensor]:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    try:
        idx_p = hf_hub_download(repo_id, "model.safetensors.index.json")
        idx = json.loads(Path(idx_p).read_text(encoding="utf-8"))
        shards = sorted({v for k, v in idx["weight_map"].items() if k.startswith("thinker.audio_tower.")})
        src_sd: dict[str, torch.Tensor] = {}
        for sf_name in shards:
            src_sd.update(load_file(hf_hub_download(repo_id, sf_name)))
        return src_sd
    except Exception:
        return load_file(hf_hub_download(repo_id, "model.safetensors"))


def _map_qwen3_tower_to_causal_aut(
    src_sd: dict[str, torch.Tensor],
    enc_sd: dict[str, torch.Tensor],
    layer_indices: Sequence[int],
) -> tuple[dict[str, torch.Tensor], int]:
    """Map Qwen3-ASR `thinker.audio_tower.*` keys to `CausalAuTEncoder` (supports layer pruning via `layer_indices`)."""
    direct_map = {
        "thinker.audio_tower.conv2d1.weight": "subsampler.conv1.weight",
        "thinker.audio_tower.conv2d1.bias": "subsampler.conv1.bias",
        "thinker.audio_tower.conv2d2.weight": "subsampler.conv2.weight",
        "thinker.audio_tower.conv2d2.bias": "subsampler.conv2.bias",
        "thinker.audio_tower.conv2d3.weight": "subsampler.conv3.weight",
        "thinker.audio_tower.conv2d3.bias": "subsampler.conv3.bias",
        "thinker.audio_tower.conv_out.weight": "subsampler.out_proj.weight",
        "thinker.audio_tower.ln_post.weight": "ln_post.weight",
        "thinker.audio_tower.ln_post.bias": "ln_post.bias",
    }
    for dst_i, src_i in enumerate(layer_indices):
        s_pre, d_pre = f"thinker.audio_tower.layers.{src_i}", f"layers.{dst_i}"
        for ss, ds_k in (
            ("self_attn_layer_norm.weight", "ln1.weight"), ("self_attn_layer_norm.bias", "ln1.bias"),
            ("self_attn.q_proj.weight", "q_proj.weight"), ("self_attn.q_proj.bias", "q_proj.bias"),
            ("self_attn.k_proj.weight", "k_proj.weight"), ("self_attn.k_proj.bias", "k_proj.bias"),
            ("self_attn.v_proj.weight", "v_proj.weight"), ("self_attn.v_proj.bias", "v_proj.bias"),
            ("self_attn.out_proj.weight", "o_proj.weight"), ("self_attn.out_proj.bias", "o_proj.bias"),
            ("final_layer_norm.weight", "ln2.weight"), ("final_layer_norm.bias", "ln2.bias"),
            ("fc1.weight", "fc1.weight"), ("fc1.bias", "fc1.bias"),
            ("fc2.weight", "fc2.weight"), ("fc2.bias", "fc2.bias"),
        ):
            direct_map[f"{s_pre}.{ss}"] = f"{d_pre}.{ds_k}"

    out = dict(enc_sd)
    loaded = 0
    for sk, dk in direct_map.items():
        if sk in src_sd and dk in out and src_sd[sk].shape == out[dk].shape:
            out[dk] = src_sd[sk].to(dtype=out[dk].dtype)
            loaded += 1
    return out, loaded


def freeze_unused_encoder_legacy_heads(encoder: nn.Module) -> None:
    """Freeze legacy SongyanASR proj/ctc heads unused when SongyanOmniV10.speech_adapter fuses taps.

    Preserves pretrained `ln_post` trainable when encoder unfreezes because `extract_encoder_taps`
    applies `ln_post` to the top encoder tap (matching Qwen3-ASR's mean-centered final audio feature).
    """
    for attr in ("proj1", "proj2", "ctc_norm", "ctc_proj"):
        mod = getattr(encoder, attr, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad = False


def set_encoder_trainable(encoder: nn.Module, trainable: bool) -> None:
    for p in encoder.parameters():
        p.requires_grad = trainable
    freeze_unused_encoder_legacy_heads(encoder)


def load_causal_aut_encoder(
    tier: str,
    *,
    encoder_ckpt: str = "auto",
    device: torch.device,
    dtype: torch.dtype,
    smoke: bool = False,
    smoke_dim: int = 64,
    smoke_layers: int = 4,
    grad_checkpointing: bool = False,
) -> tuple[nn.Module, str]:
    """Load `CausalAuTEncoder` for tier L (24L x 1024D), M (18L x 896D), S (12L x 896D pruned), or smoke."""
    SongyanASRConfig, TIER_PRESETS, CausalAuTEncoder = _import_songyan_asr()

    if smoke:
        ecfg = SongyanASRConfig(
            tier="S",
            enc_layers=smoke_layers,
            enc_dim=smoke_dim,
            enc_heads=4,
            enc_ffn_dim=smoke_dim * 2,
            dec_dim=smoke_dim,
            dec_layers=1,
            dec_heads=4,
            dec_kv_heads=2,
            dec_head_dim=smoke_dim // 4,
            dec_ffn_dim=smoke_dim * 2,
        )
        enc = CausalAuTEncoder(ecfg).to(device=device, dtype=dtype)
        # Shrink subsampler conv channels in smoke? No, keep tiny inputs fast on CPU (2400-8000 samples)
        freeze_unused_encoder_legacy_heads(enc)
        return enc, f"smoke_causal_aut_{smoke_layers}L_{smoke_dim}D"

    t_up = tier.upper()
    if t_up == "L":
        ecfg = replace(TIER_PRESETS["L"], left_window_tokens=96)  # 24L x 1024D; span <= 106 matches Qwen3-ASR 104-tok window
        src_repo = "Qwen/Qwen3-ASR-1.7B"
        layer_indices = list(range(24))
    elif t_up == "M":
        ecfg = replace(TIER_PRESETS["M"], left_window_tokens=96)  # 18L x 896D
        src_repo = "Qwen/Qwen3-ASR-0.6B"
        layer_indices = list(range(18))
    elif t_up == "S":
        # v10-S: 12L x 896D pruned from Qwen3-ASR-0.6B (preserves layer 0 and top layer 17!)
        ecfg = replace(TIER_PRESETS["M"], tier="S", enc_layers=12, left_window_tokens=96)
        src_repo = "Qwen/Qwen3-ASR-0.6B"
        layer_indices = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 17]
    else:
        raise ValueError(f"Unsupported encoder tier: {tier}")

    enc = CausalAuTEncoder(ecfg)
    enc.grad_checkpointing = bool(grad_checkpointing)

    # 1. Try explicit or auto-detected Drive checkpoint (e.g. v4.3 L 24L x 1024D)
    ckpt_p: Path | None = None
    if encoder_ckpt and encoder_ckpt.lower() != "auto":
        p = Path(encoder_ckpt)
        if p.is_file():
            ckpt_p = p
    elif encoder_ckpt.lower() == "auto" and t_up == "L":
        ckpt_p = resolve_existing_checkpoint(V43_L_DRIVE_CANDIDATES)

    if ckpt_p is not None:
        blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        raw_sd = blob.get("encoder_state_dict") or blob.get("model_state_dict") or blob.get("state_dict") or blob
        enc_sd = enc.state_dict()
        loaded = 0
        for k, v in raw_sd.items():
            dk = k[len("encoder.") :] if k.startswith("encoder.") else k
            if dk in enc_sd and enc_sd[dk].shape == v.shape:
                enc_sd[dk] = v.to(dtype=enc_sd[dk].dtype)
                loaded += 1
        if loaded >= ecfg.enc_layers * 14:
            enc.load_state_dict(enc_sd, strict=True)
            enc = enc.to(device=device, dtype=dtype)
            freeze_unused_encoder_legacy_heads(enc)
            src_desc = f"drive_ckpt:{ckpt_p} ({loaded} tensors)"
            print(f"[encoder] Warm-started {t_up} ({ecfg.enc_layers}L x {ecfg.enc_dim}D) from {src_desc}", flush=True)
            return enc, src_desc
        print(
            f"[encoder] Candidate {ckpt_p} only matched {loaded} tensors -> falling back to {src_repo}",
            flush=True,
        )

    # 2. Clean Apache-2.0 Qwen3-ASR safetensors warm-start
    print(f"[encoder] Loading {src_repo} (`thinker.audio_tower.*`) -> {t_up} ({ecfg.enc_layers}L x {ecfg.enc_dim}D)...", flush=True)
    src_sd = _load_qwen3_audio_tower_sd(src_repo)
    mapped_sd, loaded = _map_qwen3_tower_to_causal_aut(src_sd, enc.state_dict(), layer_indices)
    assert loaded >= ecfg.enc_layers * 14, f"Expected >= {ecfg.enc_layers * 14} loaded tensors from {src_repo}, got {loaded}"
    enc.load_state_dict(mapped_sd, strict=True)
    del src_sd
    enc = enc.to(device=device, dtype=dtype)
    freeze_unused_encoder_legacy_heads(enc)
    src_desc = f"hf:{src_repo} ({loaded} tensors, layers={layer_indices})"
    print(f"[encoder] Loaded {src_desc}", flush=True)
    return enc, src_desc


def apply_mel_spec_augment(
    mel_padded: torch.Tensor,
    valid_audio_lens: torch.Tensor,
    *,
    num_freq_masks: int = 2,
    freq_mask_max: int = 20,
    num_time_masks: int = 2,
    time_mask_max: int = 40,
    time_mask_frac: float = 0.10,
    skip_mask: Sequence[bool] | None = None,
    valid_lens_cpu: Sequence[int] | None = None,
    prob: float = 1.0,
) -> torch.Tensor:
    """Length-capped Mel SpecAugment on `[B, n_mels, T_mel]` (zero-masked, skipped on non-speech/clean draws)."""
    if prob <= 0.0:
        return mel_padded
    out = mel_padded.clone()
    B, n_mels, T_mel = out.shape
    lens_cpu = valid_lens_cpu if valid_lens_cpu is not None else valid_audio_lens.tolist()
    f_hi = min(freq_mask_max, n_mels)
    for b in range(B):
        if skip_mask is not None and bool(skip_mask[b]):
            continue
        if prob < 1.0 and random.random() >= prob:
            continue
        t_valid = min(T_mel, max(1, int(lens_cpu[b]) * 8))
        for _ in range(num_freq_masks):
            f_w = random.randint(0, f_hi)
            if f_w > 0:
                f0 = random.randint(0, n_mels - f_w)
                out[b, f0 : f0 + f_w, :t_valid] = 0.0
        t_cap = min(time_mask_max, max(1, int(t_valid * time_mask_frac)))
        for _ in range(num_time_masks):
            t_w = random.randint(0, t_cap)
            if t_w > 0 and t_valid > t_w:
                t0 = random.randint(0, t_valid - t_w)
                out[b, :, t0 : t0 + t_w] = 0.0
    return out


def extract_encoder_taps(
    encoder: nn.Module,
    mel_padded: torch.Tensor,
    valid_lengths: torch.Tensor,
    tap_layers: Sequence[int],
    *,
    causal: bool = True,
    window_tokens: int = 104,
) -> list[torch.Tensor]:
    """Run CausalAuTEncoder and return 0-indexed tap feature list `[B, T_a, D_a]`.

    When `causal=False`, uses Qwen3-ASR's native chunked-bidirectional block-diagonal mask with
    configurable `window_tokens` (e.g. `26` = 2s, `52` = 4s, `104` = 8s; Step-0 CKA = 1.00).
    """
    if causal or int(window_tokens) == 104:
        out = encoder(mel_padded, causal=causal, return_hidden=True, valid_lengths=valid_lengths)
        hs = out["hidden_states"]
    else:
        w_tok = max(1, int(window_tokens))
        x = encoder.subsampler(mel_padded, pos_emb=encoder.pos_emb)
        t_a = x.shape[1]
        idx = torch.arange(t_a, device=x.device)
        attn_mask = (idx[:, None] // w_tok) == (idx[None, :] // w_tok)
        if valid_lengths is not None:
            key_valid = torch.arange(t_a, device=x.device)[None, :] < valid_lengths.to(x.device)[:, None]
            eye = torch.eye(t_a, dtype=torch.bool, device=x.device)[None, None, :, :]
            attn_mask = (attn_mask[None, None, :, :] & key_valid[:, None, None, :]) | eye
        hs = []
        for layer in encoder.layers:
            if encoder.training and getattr(encoder, "grad_checkpointing", False):
                x = torch.utils.checkpoint.checkpoint(
                    lambda h, _l=layer: _l(h, attn_mask=attn_mask),
                    x,
                    use_reentrant=False,
                )
            else:
                x = layer(x, attn_mask=attn_mask)
            hs.append(x)
    n_l = len(hs)
    taps = []
    ln_post = getattr(encoder, "ln_post", None)
    for li in tap_layers:
        assert 0 <= li < n_l, f"0-indexed tap layer {li} out of range for {n_l}-layer encoder!"
        feat = hs[li]
        # Apply pretrained mean-centering LayerNorm (`ln_post`) to the top encoder layer tap.
        if li == n_l - 1 and ln_post is not None:
            feat = ln_post(feat)
        taps.append(feat)
    return taps
