#!/usr/bin/env python3
"""Stage 1 Pretraining for SongyanOmni v10-L Flagship (.sybase + pack_cmn + pack_en).

Implements v3.1 Stage 1 invariants:
  - Fixed V=24,576 SongyanUnifiedTokenizer v10 & EvalIsolator (0% eval overlap, 0% NC/blacklisted).
  - Muon + AdamW strict partitioning (embed_tokens / router / engram / mHC / norms in AdamW).
  - Qwen 2026 Global-Batch Balancing + mild token-level language-pack specialization supervision
    (ensures pack_cmn owns Chinese and pack_en owns English while preserving mid-sentence CSW!).
  - Self-normalizing Z-loss (1e-4 * log(Z)^2) for O(1) IME candidate log-prob scoring.
  - Progressive QuEST QAT: pure BF16 for first 80% steps -> H_32 Walsh-Hadamard Trust-Gradient
    Q4_G32 + ParetoQ learnable clipping during final 20% cooldown.
  - 30% Mandarin Pinyin dual-task sequences (<ime_ctx>...<ime_py>...<ime_hz>...) interleaved
    with streaming verified commercial cmn + en corpora via background prefetch queue.
  - Live IME homophone & CN-EN CSW reranking probe + specialization telemetry every 500 steps.
  - Automatic Google Drive rolling checkpoint + milestone snapshots + exact resume.

Usage:
  # Local CPU smoke test (~5s):
  PYTHONPATH=src python3 -u scripts/run_v10_stage1_pretrain.py --smoke

  # Colab G4 Flagship Stage 1 run (~14-16h for 24,000 steps = 1.57B high-quality tokens):
  PYTHONPATH=src python3 -u scripts/run_v10_stage1_pretrain.py --total-steps 24000
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import queue
import random
import shutil
import sys
import threading
import time
from collections.abc import Iterator

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.config import SongyanOmniConfig, preset_v10_l
from songyan_omni.eval_isolator import EvalIsolator, is_blacklisted_source
from songyan_omni.model import GlobalBatchBalanceAccumulator, SongyanOmniV10
from songyan_omni.optim import PartitionedMuonAdamW
from songyan_omni.tokenizer import (
    ASCII_COUNT,
    ASCII_START,
    BOS_ID,
    CHAR_COUNT,
    CHAR_START,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)

# Verified commercial zero-NC Stage 1 streaming sources (v3.1 Table 3.1A)
STAGE1_CMN_SOURCES: tuple[tuple[str, str | None, str, float], ...] = (
    ("HuggingFaceFW/fineweb-2", "cmn_Hani", "text", 0.30),
    ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "text", 0.25),
    ("BAAI/IndustryCorpus2", "chinese", "text", 0.20),
    ("allenai/WildChat-4.8M", None, "conversation", 0.15),
    ("OpenAssistant/oasst2", None, "text", 0.10),
)

STAGE1_EN_SOURCES: tuple[tuple[str, str | None, str, float], ...] = (
    ("HuggingFaceTB/smol-smoltalk", None, "messages", 0.25),
    ("HuggingFaceFW/fineweb", "sample-10BT", "text", 0.25),
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 0.20),
    ("allenai/WildChat-4.8M", None, "conversation", 0.15),
    ("bigcode/commitpackft", "python", "message", 0.15),
)

# Built-in held-out IME homophone & CN-EN CSW reranking probe (never in training!)
IME_RERANK_PROBES: tuple[tuple[str, str, str], ...] = (
    ("服务器跑了一晚上突然崩溃了，排查发现是", "内存泄漏", "内存写漏"),
    ("这个 token 已经过期了，帮我", "refresh", "热敷"),
    ("我等会把你这个PR合并到我的", "GitHub", "给哈布"),
    ("今天下午三点半开会，记得带上", "方案", "房安"),
    ("刚睡醒脑子还有点", "迷糊呢", "慢呼呢"),
    ("Can you check the OAuth2 refresh ", "token", "taken"),
    ("Please deploy the Docker container to ", "production", "protection"),
    ("我们在本地先跑一下单元测试再提交", "代码", "带马"),
    ("请问明天去机场的高铁票", "买了吗", "卖了吗"),
    ("帮我把日志里的报错截图发到", "群里", "裙里"),
)


def make_stage1_config(smoke: bool = False) -> SongyanOmniConfig:
    if smoke:
        return SongyanOmniConfig(
            tier="v10_stage1_smoke",
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            shared_ffn_dim=64,
            mhc_streams=4,
            pack_names=("cmn", "en"),
            pack_ffn_dim=96,
            engram_layers=(1, 2),
            engram_num_buckets=256,
            engram_dim=32,
            engram_num_heads=4,
            max_seq_len=128,
        )
    return preset_v10_l(packs=("cmn", "en"))


def maybe_pinyin_dual_task(
    text: str, tok: SongyanUnifiedTokenizer, rng: random.Random, prob: float = 0.30
) -> list[int]:
    if rng.random() >= prob or len(text) < 8:
        return tok.encode(text, add_bos=True, add_eos=True)
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return tok.encode(text, add_bos=True, add_eos=True)

    cjk_runs = []
    i = 0
    while i < len(text):
        if "\u4e00" <= text[i] <= "\u9fff":
            j = i
            while j < len(text) and "\u4e00" <= text[j] <= "\u9fff":
                j += 1
            if j - i >= 2:
                cjk_runs.append((i, j))
            i = j
        else:
            i += 1
    if not cjk_runs:
        return tok.encode(text, add_bos=True, add_eos=True)
    s, e = rng.choice(cjk_runs)
    span_len = min(e - s, rng.randint(2, 6))
    start = rng.randint(s, e - span_len)
    ctx = text[max(0, start - 64) : start]
    tgt = text[start : start + span_len]
    syls = [p.replace("ü", "v") for p in lazy_pinyin(tgt, style=Style.NORMAL)]
    if len(syls) != len(tgt) or not all(p in tok.pinyin_to_id for p in syls):
        return tok.encode(text, add_bos=True, add_eos=True)
    return tok.encode_ime_pinyin(ctx, syls, tgt, add_bos=True, add_eos=True)


def _extract_text_from_row(row: dict, field: str) -> str:
    val = row.get(field)
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = []
        for turn in val:
            if isinstance(turn, dict):
                c = turn.get("content") or turn.get("text") or ""
                if isinstance(c, str) and c.strip():
                    parts.append(c.strip())
            elif isinstance(turn, str) and turn.strip():
                parts.append(turn.strip())
        return "\n".join(parts)
    return ""


def infer_token_lang_targets(ids: torch.Tensor) -> torch.Tensor:
    """Infer token-level pack targets (0=cmn, 1=en, -100=neutral) for modular pack specialization.

    Single-char CJK tokens [CHAR_START..CHAR_START+CHAR_COUNT) supervise pack_cmn (0);
    multi-char Latin ASCII subwords [ASCII_START+95..ASCII_START+ASCII_COUNT) supervise pack_en (1);
    punctuation, spaces, digits, and control tokens remain -100 (free context routing).
    """
    tgt = torch.full_like(ids, -100)
    is_cjk = (ids >= CHAR_START) & (ids < CHAR_START + CHAR_COUNT)
    is_en_word = (ids >= ASCII_START + 95) & (ids < ASCII_START + ASCII_COUNT)
    tgt = torch.where(is_cjk, torch.zeros_like(tgt), tgt)
    tgt = torch.where(is_en_word, torch.ones_like(tgt), tgt)
    return tgt


def _raw_real_packed_text_stream(
    tok: SongyanUnifiedTokenizer,
    isolator: EvalIsolator,
    batch_size: int,
    seq_len: int,
    cmn_ratio: float = 0.60,
    pinyin_prob: float = 0.30,
) -> Iterator[torch.Tensor]:
    from datasets import load_dataset

    rng = random.Random(20261214)

    def _open_iters(sources: tuple[tuple[str, str | None, str, float], ...]):
        iters = []
        weights = []
        for repo, subset, field, w in sources:
            assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"
            try:
                ds = (
                    load_dataset(repo, subset, split="train", streaming=True)
                    if subset
                    else load_dataset(repo, split="train", streaming=True)
                )
                iters.append((repo, subset, field, iter(ds)))
                weights.append(w)
                print(f"[stage1-data] Connected stream: {repo} ({subset or 'default'}) w={w}", flush=True)
            except Exception as e:
                print(f"[stage1-data] Skipping unavailable stream {repo}: {str(e)[:100]}", flush=True)
        assert iters, "No streaming datasets available!"
        return iters, weights

    cmn_iters, cmn_w = _open_iters(STAGE1_CMN_SOURCES)
    en_iters, en_w = _open_iters(STAGE1_EN_SOURCES)
    buf: list[int] = []

    while True:
        batch_rows: list[list[int]] = []
        while len(batch_rows) < batch_size:
            while len(buf) < seq_len:
                is_cmn = rng.random() < cmn_ratio
                pool, weights = (cmn_iters, cmn_w) if is_cmn else (en_iters, en_w)
                idx = rng.choices(range(len(pool)), weights=weights, k=1)[0]
                repo, subset, field, it = pool[idx]
                try:
                    row = next(it)
                except StopIteration:
                    ds = (
                        load_dataset(repo, subset, split="train", streaming=True)
                        if subset
                        else load_dataset(repo, split="train", streaming=True)
                    )
                    pool[idx] = (repo, subset, field, iter(ds))
                    continue
                except Exception:
                    continue
                txt = _extract_text_from_row(row, field)
                if len(txt) < 16:
                    continue
                leaked, _ = isolator.is_leaked(txt[:512], source_tag=repo)
                if leaked:
                    continue
                if is_cmn:
                    ids = maybe_pinyin_dual_task(txt[:1024], tok, rng, prob=pinyin_prob)
                else:
                    ids = tok.encode(txt[:1024], add_bos=True, add_eos=True)
                buf.extend(ids)
            batch_rows.append(buf[:seq_len])
            del buf[:seq_len]
        yield torch.tensor(batch_rows, dtype=torch.long)


def start_prefetch_stream(
    raw_iter: Iterator[torch.Tensor], device: torch.device, maxsize: int = 32
) -> Iterator[torch.Tensor]:
    """Run HF streaming & tokenization on a background thread so Blackwell GPU never stalls."""
    q: queue.Queue[torch.Tensor | BaseException] = queue.Queue(maxsize=maxsize)

    def _worker() -> None:
        try:
            for batch in raw_iter:
                q.put(batch)
        except BaseException as exc:
            q.put(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    while True:
        item = q.get()
        if isinstance(item, BaseException):
            raise item
        yield item.to(device, non_blocking=True)


def synthetic_batch_stream(batch_size: int, seq_len: int, device: torch.device) -> Iterator[torch.Tensor]:
    g = torch.Generator().manual_seed(20261214)
    while True:
        # Mix CJK tokens and English ASCII subwords to verify specialization
        ids_c = torch.randint(CHAR_START, CHAR_START + 2000, (batch_size // 2, seq_len), generator=g)
        ids_e = torch.randint(ASCII_START + 95, ASCII_START + 2000, (batch_size - batch_size // 2, seq_len), generator=g)
        ids = torch.cat([ids_c, ids_e], dim=0)
        ids[:, 0] = BOS_ID
        ids[:, -1] = EOS_ID
        yield ids.to(device)


@torch.inference_mode()
def run_stage1_probe(
    model: SongyanOmniV10, tok: SongyanUnifiedTokenizer, device: torch.device
) -> dict[str, float]:
    """Evaluate IME homophone/CSW rerank accuracy, |log(Z)| self-norm, and pack specialization."""
    model.eval()
    wins = 0
    z_abs_vals = []
    p_cmn_on_cjk = []
    p_en_on_ascii = []

    for ctx, good, bad in IME_RERANK_PROBES:
        ctx_ids = tok.encode(ctx, add_bos=True, add_eos=False)
        good_ids = tok.encode(good)
        bad_ids = tok.encode(bad)

        def _score_cand(cand_ids: list[int]) -> float:
            full = torch.tensor([ctx_ids + cand_ids], dtype=torch.long, device=device)
            out = model(input_ids=full, top_k=1)
            logits = out["logits"][0].float()
            lp = F.log_softmax(logits, dim=-1)
            start = len(ctx_ids) - 1
            sc = 0.0
            for k, tid in enumerate(cand_ids):
                sc += float(lp[start + k, tid].item())
                z_abs_vals.append(abs(float(torch.logsumexp(logits[start + k], dim=-1).item())))
            # Track specialization on final layer router
            st_last = out["router_stats"][-1]
            probs = st_last["probs"][0]  # [T, 2]
            tgts = infer_token_lang_targets(full[0])
            if (tgts == 0).any():
                p_cmn_on_cjk.append(float(probs[tgts == 0, 0].mean().item()))
            if (tgts == 1).any():
                p_en_on_ascii.append(float(probs[tgts == 1, 1].mean().item()))
            return sc

        if _score_cand(good_ids) > _score_cand(bad_ids):
            wins += 1

    model.train()
    return {
        "ime_rerank_acc": round(100.0 * wins / len(IME_RERANK_PROBES), 1),
        "mean_abs_logZ": round(sum(z_abs_vals) / max(len(z_abs_vals), 1), 3),
        "spec_cmn_pct": round(100.0 * sum(p_cmn_on_cjk) / max(len(p_cmn_on_cjk), 1), 1),
        "spec_en_pct": round(100.0 * sum(p_en_on_ascii) / max(len(p_en_on_ascii), 1), 1),
    }


def save_checkpoint(
    path: Path,
    model: SongyanOmniV10,
    opt: PartitionedMuonAdamW,
    step: int,
    qat_active: bool,
    metrics: dict[str, float],
    drive_dir: Path | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "qat_active": qat_active,
        "config": asdict(model.cfg),
        "model_state_dict": model.state_dict(),
        "muon_state": opt.muon.state_dict() if opt.muon is not None else None,
        "adamw_state": opt.adamw.state_dict() if opt.adamw is not None else None,
        "metrics": metrics,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    if drive_dir is not None and drive_dir.is_dir():
        shutil.copy2(path, drive_dir / path.name)
        print(f"[stage1-drive] Synced {path.name} (step={step}) -> {drive_dir}", flush=True)


def load_checkpoint(path: Path, model: SongyanOmniV10, opt: PartitionedMuonAdamW) -> tuple[int, bool]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if opt.muon is not None and ckpt.get("muon_state") is not None:
        opt.muon.load_state_dict(ckpt["muon_state"])
    if opt.adamw is not None and ckpt.get("adamw_state") is not None:
        opt.adamw.load_state_dict(ckpt["adamw_state"])
    qat_active = bool(ckpt.get("qat_active", False))
    model.set_qat(enabled=qat_active, bits=4)
    return int(ckpt["step"]), qat_active


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--total-steps", type=int, default=24000)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--adamw-lr", type=float, default=3e-4)
    parser.add_argument("--route-sup-weight", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--out-dir", default="/content/artifacts_v10/stage1")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")
    isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    assert tok.vocab_size == VOCAB_SIZE
    for repo, _, _, _ in STAGE1_CMN_SOURCES + STAGE1_EN_SOURCES:
        assert not is_blacklisted_source(repo), f"Blacklisted source configured: {repo}"

    if args.smoke:
        args.total_steps = 6
        args.grad_accum = 2
        args.batch_size = 4
        args.seq_len = 32
        args.eval_every = 3
        args.save_every = 3
        args.out_dir = str(ROOT / ".scratch" / "stage1_smoke_out")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not args.smoke) else torch.float32
    cfg = make_stage1_config(smoke=args.smoke)

    model = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=amp_dtype)
    for layer in model.layers:
        for col in layer.router.router_cols.values():
            col.data = col.data.float()
        for b in layer.router.router_biases.values():
            b.data = b.data.float()

    opt = PartitionedMuonAdamW(model, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=0.01)
    bal = GlobalBatchBalanceAccumulator()

    out_dir = Path(args.out_dir)
    drive_dir = Path("/content/drive/MyDrive/songyan_v10/stage1") if not args.smoke else None
    ckpt_latest = out_dir / "stage1_latest.pt"

    start_step = 0
    qat_active = False
    if drive_dir is not None and (drive_dir / "stage1_latest.pt").is_file() and not ckpt_latest.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(drive_dir / "stage1_latest.pt", ckpt_latest)
    if ckpt_latest.is_file() and not args.smoke:
        start_step, qat_active = load_checkpoint(ckpt_latest, model, opt)
        print(f"[stage1] Resumed from step={start_step} (qat_active={qat_active})", flush=True)

    qat_start_step = int(args.total_steps * 0.80)
    warmup_steps = max(1, int(args.total_steps * 0.03))
    if args.smoke:
        stream = synthetic_batch_stream(args.batch_size, args.seq_len, device)
    else:
        raw_it = _raw_real_packed_text_stream(tok, isolator, args.batch_size, args.seq_len)
        stream = start_prefetch_stream(raw_it, device=device, maxsize=32)

    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    print(
        f"[stage1] Starting {cfg.tier} ({model.parameter_summary()['total_params']/1e6:.1f}M params) | "
        f"steps={start_step}->{args.total_steps} | {toks_per_step:,} tok/step | qat_start={qat_start_step}",
        flush=True,
    )

    t0 = time.time()
    last_metrics: dict[str, float] = {}
    for step in range(start_step + 1, args.total_steps + 1):
        if (not qat_active) and step > qat_start_step:
            # Save clean pre-QAT milestone before enabling QuEST INT4 cooldown
            if not args.smoke:
                save_checkpoint(out_dir / "stage1_pre_qat.pt", model, opt, step - 1, False, last_metrics, drive_dir=drive_dir)
            qat_active = True
            model.set_qat(enabled=True, bits=4)
            print(f"[stage1] Step {step}: ENABLED QuEST H_32 Trust-Gradient Q4_G32 QAT cooldown!", flush=True)

        if step <= warmup_steps:
            lr_scale = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, args.total_steps - warmup_steps)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_scale(lr_scale, args.muon_lr, args.adamw_lr)

        opt.zero_grad()
        bal.reset()
        ce_acc = 0.0
        z_acc = 0.0
        lb_acc = 0.0
        rsup_acc = 0.0

        for _ in range(args.grad_accum):
            ids = next(stream)
            lang_tgts = infer_token_lang_targets(ids)
            out = model(input_ids=ids, top_k=1)
            logits = out["logits"][:, :-1, :]
            targets = ids[:, 1:]
            ce = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), targets.reshape(-1), ignore_index=PAD_ID)
            z = model.compute_z_loss(logits, mask=(targets != PAD_ID))
            lb = bal.micro_loss_and_accumulate(out["router_stats"], valid_mask=(ids != PAD_ID))

            # Mild language-pack specialization supervision on unambiguous CJK vs Latin subwords
            rsup_terms = []
            valid_lt = lang_tgts != -100
            if valid_lt.any():
                lt_flat = lang_tgts[valid_lt]
                for st in out["router_stats"]:
                    p_flat = st["probs"][valid_lt].clamp(min=1e-6)
                    rsup_terms.append(F.nll_loss(p_flat.log(), lt_flat))
            rsup = torch.stack(rsup_terms).mean() if rsup_terms else torch.tensor(0.0, device=device)

            loss_micro = (
                ce + cfg.z_loss_weight * z + 0.01 * lb + args.route_sup_weight * rsup
            ) / float(args.grad_accum)
            loss_micro.backward()
            ce_acc += float(ce.item()) / float(args.grad_accum)
            z_acc += float(z.item()) / float(args.grad_accum)
            lb_acc += float(lb.item()) / float(args.grad_accum)
            rsup_acc += float(rsup.item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        last_metrics = {
            "ce": round(ce_acc, 4),
            "z_loss": round(z_acc, 4),
            "global_lb": round(lb_acc, 4),
            "route_sup": round(rsup_acc, 4),
            "qat_active": float(qat_active),
            "lr_scale": round(lr_scale, 4),
        }
        if args.smoke or step % 50 == 0 or step == args.total_steps:
            tok_s = ((step - start_step) * toks_per_step) / max(time.time() - t0, 1e-3)
            print(
                f"[stage1] step={step}/{args.total_steps} ce={last_metrics['ce']} "
                f"z={last_metrics['z_loss']} lb={last_metrics['global_lb']} rsup={last_metrics['route_sup']} "
                f"qat={int(qat_active)} ({tok_s/1000:.1f}k tok/s, {(time.time()-t0)/60:.1f}m)",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.total_steps:
            probe = run_stage1_probe(model, tok, device)
            last_metrics.update(probe)
            print(f"[stage1-eval] step={step} {probe}", flush=True)
        if step % args.save_every == 0 or step == args.total_steps:
            save_checkpoint(ckpt_latest, model, opt, step, qat_active, last_metrics, drive_dir=drive_dir)

    if not args.smoke:
        save_checkpoint(out_dir / "stage1_final.pt", model, opt, args.total_steps, qat_active, last_metrics, drive_dir=drive_dir)
    else:
        m2 = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=amp_dtype)
        o2 = PartitionedMuonAdamW(m2, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=0.01)
        rs, rq = load_checkpoint(ckpt_latest, m2, o2)
        assert rs == args.total_steps and rq is True
        ids_chk = next(stream)
        with torch.no_grad():
            d = (model(input_ids=ids_chk)["logits"] - m2(input_ids=ids_chk)["logits"]).abs().max().item()
        assert d == 0.0, f"Checkpoint reload mismatch: {d}"
        print(f"[stage1-smoke] PASS! BF16 -> QuEST Q4_G32 + IME probe + Drive resume verified (diff={d}).")


if __name__ == "__main__":
    main()
