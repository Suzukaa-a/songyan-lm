#!/usr/bin/env python3
"""Stage 4 Cross-Stream Lockstep B-Distill: Flagship v10-L -> Mobile v10-M & Ultra-Lite v10-S.

Strict v3.4 two-phase zero-drift pipeline:
  - `--phase 4a` (Text/IME Lockstep B-Distill -> Freeze):
      1. Cross-stream mHC(4->2) lockstep distillation from frozen Flagship v10-L teacher to
         v10-M (14L x 512D, mHC=2) or v10-S (12L x 384D, mHC=2) across cmn + en + yue +
         Pinyin/Jyutping dual-task + CSW streams (zero-NC, EvalIsolator-guarded, repeat-capped).
      2. Objective: Temperature-scaled Logit KL (T=2.0) + Hard CE + Lockstep Per-Layer Router KL
         + Global-Batch Balancing + Self-Normalizing Z-loss (with `lm_head_bias = -ln(24576)`).
      3. Progressive final-20% QuEST H_32 Q4_G32 / Q3_G32 QAT + elevated Z-loss cooldown.
      4. Disjoint held-out validation (`val_ce`, `val_kl`, `train_val_gap`, `ime_rerank_acc`,
         `mean_abs_logZ`, `spec_cmn/en/yue`) + atomic Drive best/latest/final checkpointing +
         3-eval overfit/plateau warnings.
  - `--phase 4b` (Frozen Student Text -> Speech Distillation + 25Hz Aux-CTC + GRPO):
      1. Loads frozen Stage 4A student checkpoint and 100% FREEZES `.sybase + pack_cmn/en/yue`
         -> hard-asserts `typing_drift == 0.000000` before & after BOTH 4B distill and 4B GRPO!
      2. Attaches student CausalAuTEncoder:
           - v10-M: 18L x 896D Qwen3-ASR-0.6B, 0-indexed taps `(3, 8, 13, 17)`
           - v10-S: 12L x 896D pruned Qwen3-ASR-0.6B, 0-indexed taps `(2, 5, 8, 11)`
         plus student `speech_adapter` + `pack_speech`.
      3. Distills speech decoder logits + 25Hz Aux-CTC logits from frozen Flagship v10-L Stage 3
         teacher over sharded real+synth+CC-BY speech with physical acoustic augmentation
         (>=10% silence negatives, `<ctx>` hotword pos/neg, RPB, final 15% clean annealing).
      4. Runs Critic-Free Verifiable-MER GRPO with frozen student reference KL anchor (`beta_kl=0.04`).
      5. Disjoint held-out speech validation (`val_ce`, `val_ctc`, `val_mer`, `val_sil_halluc_pct`,
         `val_yue_leak_pct`) + atomic Drive best/latest/final checkpointing + plateau guard.

Usage:
  # Local CPU smoke tests:
  PYTHONPATH=src .venv/bin/python -u scripts/run_v10_stage4_bdistill.py --smoke --phase 4a --target-tier s
  PYTHONPATH=src .venv/bin/python -u scripts/run_v10_stage4_bdistill.py --smoke --phase 4b --target-tier s

  # Colab G4 Stage 4A (Text/IME distillation -> freeze):
  PYTHONPATH=src python3 -u scripts/run_v10_stage4_bdistill.py \
      --phase 4a --target-tier m \
      --teacher-ckpt /content/drive/MyDrive/songyan_v10/stage1b/stage1b_best.pt \
      --teacher-pack-yue-ckpt /content/drive/MyDrive/songyan_v10/stage2_yue/pack_yue.pt

  # Colab G4 Stage 4B (Frozen text -> Speech distillation + GRPO):
  PYTHONPATH=src python3 -u scripts/run_v10_stage4_bdistill.py \
      --phase 4b --target-tier m \
      --student-4a-ckpt /content/drive/MyDrive/songyan_v10/stage4a_m/stage4a_m_best.pt \
      --teacher-stage3-ckpt /content/drive/MyDrive/songyan_v10/stage3_speech/stage3_final.pt \
      --data-dir /content/stage3_data
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_v10_stage1_pretrain import IME_RERANK_PROBES, infer_token_lang_targets, start_prefetch_stream
from run_v10_stage1b_colloquial_ime import (
    EXTRA_STAGE1B_IME_PROBES,
    STAGE1B_HELD_OUT_VAL,
    _raw_stage1b_stream,
    build_stage1b_val_blocker,
)
from run_v10_stage2_yue_pack import (
    STAGE2_YUE_HF_SOURCES,
    is_authentic_cantonese_text,
    maybe_jyutping_dual_task,
)
from run_v10_stage3_speech_align import (
    FrozenSpeechReference,
    _assert_zero_typing_drift,
    _check_and_trim_loop,
    _safe_sample_top_p,
    assemble_multimodal_sft_batch,
    build_speech_prefix_ids,
    evaluate_speech_validation,
    iter_flattened_speech_items,
    make_smoke_speech_val_items,
    preload_disjoint_speech_val,
    run_speech_grpo_step,
    start_speech_batch_prefetcher,
)
from songyan_omni.config import SongyanOmniConfig, preset_v10_m, preset_v10_s
from songyan_omni.data_utils import (
    VerifiedPhoneticViterbi,
    clean_hk_yue_text,
    normalize_asr_transcript,
    resolve_lexicon_path,
)
from songyan_omni.eval_isolator import EvalIsolator, is_blacklisted_source, normalize_for_isolation
from songyan_omni.model import GlobalBatchBalanceAccumulator, SongyanOmniV10
from songyan_omni.optim import PartitionedMuonAdamW
from songyan_omni.tokenizer import (
    ASCII_START,
    AUDIO_END_ID,
    BOS_ID,
    CHAR_START,
    CTC_BLANK_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)
from songyan_omni.train_utils import (
    AcousticAugmenter,
    MelExtractor,
    OverfitGuardTracker,
    ShardedSpeechCorpus,
    apply_mel_spec_augment,
    atomic_save_checkpoint,
    cosine_warmup_lr_scale,
    ensure_fp32_critical_params,
    eval_eager_context,
    extract_encoder_taps,
    flush_async_saves,
    load_causal_aut_encoder,
    load_omni_checkpoint,
    resolve_existing_checkpoint,
    router_prior_for_lang,
    set_encoder_trainable,
)

# Additional Cantonese held-out validation sentences for Stage 4A (strictly disjoint from training!)
STAGE4A_HELD_OUT_YUE: tuple[tuple[str, str], ...] = (
    ("yue", "聽日下晝三點要同客戶開會，唔該幫我準備好份報告同埋最新嘅數據。"),
    ("yue", "佢喺屋企寫緊新功能嘅代碼，話陣間食完晚飯就會推上 GitHub 等你睇。"),
    ("yue", "呢間茶餐廳嘅凍檸茶同埋菠蘿油都幾好食，不過中午返工時間真係好多人排隊。"),
    ("yue", "唔好意思我遲咗少少，因為地鐵啱啱有信號故障喺金鐘站停咗成十分鐘。"),
    ("yue", "你幫我睇下個伺服器係咪又爆咗記憶體，我頭先登入唔到個管理後台。"),
    ("yue", "偷雞唔到蝕渣米，早知我就唔慳嗰少少錢，直接買原廠配件算數啦。"),
)


def build_layer_alignment_map(n_teacher: int, n_student: int) -> list[int]:
    """Map each student layer index i -> corresponding teacher layer index in [0..n_teacher-1]."""
    return [min(n_teacher - 1, round((i + 1) * n_teacher / float(n_student)) - 1) for i in range(n_student)]


def _bdistill_chunk_fn(
    hs: torch.Tensor,
    ht: torch.Tensor,
    tg: torch.Tensor,
    s_w: torch.Tensor,
    s_b: torch.Tensor,
    t_w: torch.Tensor,
    t_b: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sl = F.linear(hs, s_w.to(hs.dtype)).float() + s_b.float()
    with torch.no_grad():
        tl = F.linear(ht, t_w.to(ht.dtype)).float() + t_b.float()
        t_p = F.softmax(tl / temperature, dim=-1)
        t_lp = F.log_softmax(tl / temperature, dim=-1)

    s_lse = torch.logsumexp(sl, dim=-1)
    s_lp_1 = sl - s_lse.unsqueeze(-1)
    ce_c = F.nll_loss(s_lp_1, tg, reduction="sum")
    z_c = (s_lse * s_lse).sum()

    s_lp_t = F.log_softmax(sl / temperature, dim=-1)
    kl_c = (t_p * (t_lp - s_lp_t)).sum()
    return ce_c, z_c, kl_c


def b_distill_loss(
    student: SongyanOmniV10,
    teacher: SongyanOmniV10,
    student_out: dict[str, Any],
    teacher_out: dict[str, Any],
    targets: torch.Tensor,
    layer_map: list[int],
    *,
    temperature: float = 2.0,
    alpha_kl: float = 0.7,
    alpha_router: float = 0.2,
    z_weight: float = 1e-4,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Memory-checkpointed Stage 4A B-Distill objective: Logit KL + Hard CE + Per-Token Lockstep Router KL + Z-loss.

    Computes LM-head projections in checkpointed `chunk_size`-token slices (`return_logits=False`) to save >10 GB VRAM,
    and normalizes lockstep router KL per valid token (avoiding PyTorch `batchmean`'s T-times inflation!).
    """
    from torch.utils.checkpoint import checkpoint as _ckpt

    valid = (targets != PAD_ID) & (targets != -100)
    s_h = student_out["hidden"][:, :-1, :].reshape(-1, student.cfg.d_model)
    t_h = teacher_out["hidden"][:, :-1, :].detach().reshape(-1, teacher.cfg.d_model)
    t_flat = targets.reshape(-1)
    v_flat = valid.reshape(-1)
    n_valid = v_flat.sum().clamp(min=1)

    s_w, s_b = student.embed_tokens.weight, student.lm_head_bias
    t_w, t_b = teacher.embed_tokens.weight, teacher.lm_head_bias
    zero_anchor = (s_h.sum() * 0.0).float()
    ce_sum = zero_anchor
    kl_sum = zero_anchor
    z_sum = zero_anchor
    use_ckpt = student.training and torch.is_grad_enabled()

    for i in range(0, s_h.size(0), chunk_size):
        vm = v_flat[i : i + chunk_size]
        if not bool(vm.any()):
            continue
        hs = s_h[i : i + chunk_size][vm]
        ht = t_h[i : i + chunk_size][vm]
        tg = t_flat[i : i + chunk_size][vm]

        if use_ckpt:
            ce_c, z_c, kl_c = _ckpt(
                _bdistill_chunk_fn, hs, ht, tg, s_w, s_b, t_w, t_b, float(temperature), use_reentrant=False
            )
        else:
            ce_c, z_c, kl_c = _bdistill_chunk_fn(hs, ht, tg, s_w, s_b, t_w, t_b, float(temperature))

        ce_sum = ce_sum + ce_c
        z_sum = z_sum + z_c
        kl_sum = kl_sum + kl_c

    denom = n_valid.float()
    ce = ce_sum / denom
    kl = (kl_sum / denom) * (temperature ** 2)
    z_loss = z_sum / denom

    # Lockstep per-layer router probability alignment (exact per-token mean KL, NOT batchmean!)
    s_rstats = student_out["router_stats"]
    t_rstats = teacher_out["router_stats"]
    r_valid = F.pad(valid, (1, 0), value=True).float()  # [B, T]
    r_denom = r_valid.sum().clamp(min=1.0)
    r_kls = []
    for si, ti in enumerate(layer_map):
        sp = s_rstats[si]["probs"].float().clamp(min=1e-6)
        tp = t_rstats[ti]["probs"].detach().float().clamp(min=1e-6)
        if sp.size(-1) == tp.size(-1):
            tok_rkl = (tp * (tp.log() - sp.log())).sum(dim=-1)  # [B, T]
            r_kls.append((tok_rkl * r_valid).sum() / r_denom)
    router_kl = torch.stack(r_kls).mean() if r_kls else s_h.new_zeros((), dtype=torch.float32)

    total = alpha_kl * kl + (1.0 - alpha_kl) * ce + alpha_router * router_kl + z_weight * z_loss
    return total, {
        "total": round(float(total.item()), 4),
        "kl": round(float(kl.item()), 4),
        "ce": round(float(ce.item()), 4),
        "router_kl": round(float(router_kl.item()), 4),
        "z_loss": round(float(z_loss.item()), 4),
    }


def _raw_stage4a_multilingual_stream(
    tok: SongyanUnifiedTokenizer,
    isolator: EvalIsolator,
    py_vit: VerifiedPhoneticViterbi | None,
    jp_vit: VerifiedPhoneticViterbi | None,
    val_blocker: set[str],
    batch_size: int,
    seq_len: int,
    *,
    yue_ratio: float = 0.18,
    everyday_csw_jsonl: Path | None = None,
    github_csw_jsonl: Path | None = None,
    hk_open_yue_jsonl: Path | None = None,
) -> Iterator[torch.Tensor]:
    """Mix Stage 1B (cmn + en + Pinyin + everyday/dev CSW) with modern Cantonese (+ Jyutping) with repeat caps."""
    from datasets import load_dataset

    base_it = _raw_stage1b_stream(
        tok,
        isolator,
        py_vit,
        val_blocker,
        batch_size=batch_size,
        seq_len=seq_len,
        everyday_csw_jsonl=everyday_csw_jsonl,
        github_csw_jsonl=github_csw_jsonl,
    )
    rng = random.Random(20261216)

    def _extract_yue_field(row: object, field: str) -> str:
        if isinstance(row, str):
            return row.strip()
        if not isinstance(row, dict):
            return ""
        val: object = row
        for part in field.split("."):
            val = val.get(part) if isinstance(val, dict) else None
            if val is None:
                break
        if val is None:
            val = row.get("text", "")
        if isinstance(val, list):
            return "，".join(str(x).strip() for x in val if str(x).strip())
        return str(val or "").strip()

    yue_pools: list[list[Any]] = []
    for s_idx, (repo, subset, split, field, w) in enumerate(STAGE2_YUE_HF_SOURCES):
        assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"
        try:
            def _mk(r=repo, s=subset, sp=split, sd=20261216 + s_idx * 97):
                ds = load_dataset(r, s, split=sp, streaming=True) if s else load_dataset(r, split=sp, streaming=True)
                return iter(ds.shuffle(seed=sd, buffer_size=64))
            yue_pools.append([repo, field, _mk, _mk(), w, 0, 3])
        except Exception:
            continue

    if hk_open_yue_jsonl is not None and hk_open_yue_jsonl.is_file():
        hk_lines = []
        for l in hk_open_yue_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not l.strip():
                continue
            try:
                c = clean_hk_yue_text(str(json.loads(l).get("text", "")))
            except Exception:
                continue
            if len(c) >= 8:
                hk_lines.append(c)
        if hk_lines:
            def _mk_hk(pool=hk_lines):
                sh = list(pool)
                random.Random(20261216).shuffle(sh)
                for t in sh:
                    yield {"text": t}
            yue_pools.append(["hk_open_yue", "text", _mk_hk, _mk_hk(), 0.08, 0, 3])

    yue_buf: list[int] = []
    while True:
        if yue_pools and rng.random() < yue_ratio:
            rows: list[list[int]] = []
            while len(rows) < batch_size:
                while len(yue_buf) < seq_len:
                    ws = [p[4] for p in yue_pools]
                    if sum(ws) <= 0.0:
                        break
                    idx = rng.choices(range(len(yue_pools)), weights=ws, k=1)[0]
                    ent = yue_pools[idx]
                    try:
                        row = next(ent[3])
                    except StopIteration:
                        ent[5] += 1
                        if ent[5] >= ent[6]:
                            ent[4] = 0.0
                        else:
                            ent[3] = ent[2]()
                        continue
                    except Exception:
                        continue
                    txt = _extract_yue_field(row, ent[1])
                    if len(txt) < 8:
                        continue
                    if ent[0] in ("HuggingFaceFW/fineweb-2", "HuggingFaceFW/finepdfs", "cis-lmu/GlotCC-V1"):
                        if not is_authentic_cantonese_text(txt, strict=True):
                            continue
                    if normalize_for_isolation(txt[:512]) in val_blocker:
                        continue
                    leaked, _ = isolator.is_leaked(txt[:512], source_tag=ent[0])
                    if leaked:
                        continue
                    ids = maybe_jyutping_dual_task(txt[:1024], tok, jp_vit, rng, prob=0.30)
                    yue_buf.extend(ids)
                if len(yue_buf) < seq_len:
                    break
                rows.append(yue_buf[:seq_len])
                del yue_buf[:seq_len]
            if len(rows) == batch_size:
                yield torch.tensor(rows, dtype=torch.long)
                continue
        yield next(base_it)


@torch.inference_mode()
def run_stage4a_validation(
    student: SongyanOmniV10,
    teacher: SongyanOmniV10,
    tok: SongyanUnifiedTokenizer,
    device: torch.device,
    *,
    amp_dtype: torch.dtype = torch.bfloat16,
    temperature: float = 2.0,
    max_seq_len: int = 256,
) -> dict[str, float]:
    """Disjoint held-out Stage 4A eval: val_ce, val_kl, ime_rerank_acc, mean_abs_logZ, spec_cmn/en/yue."""
    student.eval()
    teacher.eval()
    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
    all_val = list(STAGE1B_HELD_OUT_VAL) + (list(STAGE4A_HELD_OUT_YUE) if "yue" in student.cfg.pack_names else [])
    nll_sum = 0.0
    kl_sum = 0.0
    tok_cnt = 0
    z_abs_vals: list[float] = []
    spec_hits: dict[str, list[float]] = {"cmn": [], "en": [], "yue": []}

    with eval_eager_context():
        for cat, txt in all_val:
            ids = tok.encode(txt, add_bos=True, add_eos=True)[:max_seq_len]
            if len(ids) < 3:
                continue
            t = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                s_out = student(input_ids=t, top_k=1)
                t_out = teacher(input_ids=t, top_k=1)
            s_l = s_out["logits"][:, :-1, :].float()
            t_l = t_out["logits"][:, :-1, :].float()
            tgt = t[:, 1:]
            n = int(tgt.numel())
            nll_sum += float(F.cross_entropy(s_l.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="sum").item())
            s_lp = F.log_softmax(s_l / temperature, dim=-1)
            t_p = F.softmax(t_l / temperature, dim=-1)
            kl_sum += float(F.kl_div(s_lp, t_p, reduction="sum").item()) * (temperature ** 2)
            tok_cnt += n
            z_abs_vals.append(float(torch.logsumexp(s_l, dim=-1).abs().mean().item()))

            st_last = s_out["router_stats"][-1]
            probs = st_last["probs"][0]
            anames = st_last["active_names"]
            if cat == "yue" and "yue" in anames:
                spec_hits["yue"].append(float(probs[:, anames.index("yue")].mean().item()))
            else:
                tgts = infer_token_lang_targets(t[0])
                if (tgts == 0).any() and "cmn" in anames:
                    spec_hits["cmn"].append(float(probs[tgts == 0, anames.index("cmn")].mean().item()))
                if (tgts == 1).any() and "en" in anames:
                    spec_hits["en"].append(float(probs[tgts == 1, anames.index("en")].mean().item()))

        all_probes = IME_RERANK_PROBES + EXTRA_STAGE1B_IME_PROBES
        wins = 0
        for ctx, good, bad in all_probes:
            ctx_ids = tok.encode(ctx, add_bos=True, add_eos=False)
            good_ids = tok.encode(good)
            bad_ids = tok.encode(bad)

            def _sc(cand_ids: list[int]) -> float:
                full = torch.tensor([(ctx_ids + cand_ids)[:max_seq_len]], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = student(input_ids=full, top_k=1)["logits"][0].float()
                lp = F.log_softmax(logits, dim=-1)
                start = len(ctx_ids) - 1
                sc = 0.0
                for k, tid in enumerate(cand_ids):
                    if start + k < logits.size(0):
                        sc += float(lp[start + k, tid].item())
                return sc

            if _sc(good_ids) > _sc(bad_ids):
                wins += 1

    student.train()
    return {
        "val_ce": round(nll_sum / max(tok_cnt, 1), 4),
        "val_kl": round(kl_sum / max(tok_cnt, 1), 4),
        "ime_rerank_acc": round(100.0 * wins / len(all_probes), 1),
        "mean_abs_logZ": round(sum(z_abs_vals) / max(len(z_abs_vals), 1), 4),
        "spec_cmn_pct": round(100.0 * sum(spec_hits["cmn"]) / max(len(spec_hits["cmn"]), 1), 1),
        "spec_en_pct": round(100.0 * sum(spec_hits["en"]) / max(len(spec_hits["en"]), 1), 1),
        "spec_yue_pct": round(100.0 * sum(spec_hits["yue"]) / max(len(spec_hits["yue"]), 1), 1),
    }


def run_phase_4a(args: argparse.Namespace, tok: SongyanUnifiedTokenizer, isolator: EvalIsolator) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not args.smoke) else torch.float32
    tier = args.target_tier

    out_dir = Path(args.out_dir or (ROOT / ".scratch" / f"stage4a_{tier}_smoke" if args.smoke else f"/content/artifacts_v10/stage4a_{tier}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = (
        None
        if (args.smoke or str(args.drive_dir).strip().lower() == "none")
        else Path(args.drive_dir or f"/content/drive/MyDrive/songyan_v10/stage4a_{tier}")
    )

    if args.smoke:
        args.total_steps = 6
        args.warmup_steps = 2
        args.grad_accum = 1
        args.batch_size = 4
        args.seq_len = 32
        args.eval_every = 3
        args.save_every = 3
        t_cfg = SongyanOmniConfig(
            tier="teacher_smoke", d_model=64, n_layers=6, n_heads=4, n_kv_heads=2, head_dim=16,
            shared_ffn_dim=64, mhc_streams=4, pack_names=("cmn", "en", "yue"), pack_ffn_dim=96,
            engram_layers=(1, 3), engram_num_buckets=256, engram_dim=32, engram_num_heads=4,
            max_seq_len=128,
        )
        s_cfg = SongyanOmniConfig(
            tier=f"v10_{tier}_smoke", d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, head_dim=16,
            shared_ffn_dim=64, mhc_streams=2, pack_names=("cmn", "en", "yue"), pack_ffn_dim=64,
            engram_layers=(1, 2), engram_num_buckets=128, engram_dim=32, engram_num_heads=4,
            qat_bits=args.qat_bits, max_seq_len=128,
            audio_encoder_dim=64, audio_fusion_layers=(0, 1, 2, 3),
            audio_projector_ffn_dim=64, speech_pack_ffn_dim=64,
        )
        teacher = SongyanOmniV10(t_cfg, with_speech_adapter=False).to(device=device, dtype=amp_dtype).eval()
        student = SongyanOmniV10(s_cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
    else:
        t_path = resolve_existing_checkpoint(
            [
                args.teacher_ckpt,
                "/content/drive/MyDrive/songyan_v10/stage1b/stage1b_final.pt",
                "/content/drive/MyDrive/songyan_v10/stage1b/stage1b_best.pt",
            ]
        )
        assert t_path is not None, f"Teacher checkpoint not found (checked {args.teacher_ckpt})"
        teacher, _ = load_omni_checkpoint(
            t_path, device=device, amp_dtype=amp_dtype, master_dtype=amp_dtype, with_speech_adapter=False, pack_yue_ckpt=args.teacher_pack_yue_ckpt
        )
        teacher.eval()
        t_cfg = teacher.cfg
        preset_fn = preset_v10_m if tier == "m" else preset_v10_s
        s_cfg = replace(preset_fn(packs=t_cfg.pack_names), qat_bits=args.qat_bits)
        student = SongyanOmniV10(s_cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            for layer in student.layers:
                for ep in layer.engram_packs.values():
                    ep.engram_alpha.data.fill_(0.05)

    for p in teacher.parameters():
        p.requires_grad = False
    ensure_fp32_critical_params(student)

    opt = PartitionedMuonAdamW(student, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay)
    if (not args.smoke) and (not args.no_compile) and device.type == "cuda":
        s_ok = student.compile_blocks(mode="default")
        t_ok = teacher.compile_blocks(mode="default")
        print(f"[stage4a:{tier}] torch.compile enabled (student={s_ok}, teacher={t_ok})", flush=True)
    bal = GlobalBatchBalanceAccumulator()
    lmap = build_layer_alignment_map(t_cfg.n_layers, s_cfg.n_layers)

    tracker = OverfitGuardTracker(
        metric_name="val_ce",
        lower_is_better=True,
        min_delta=1e-3,
        warn_patience=3,
        stop_patience=args.early_stop_patience,
        history_path=out_dir / f"stage4a_{tier}_eval_history.jsonl",
    )

    start_step = 0
    qat_active = False
    if args.resume and not args.smoke:
        res_p = resolve_existing_checkpoint(
            [out_dir / f"stage4a_{tier}_latest.pt", (drive_dir / f"stage4a_{tier}_latest.pt") if drive_dir else ""]
        )
        if res_p is not None:
            blob = torch.load(res_p, map_location="cpu", weights_only=False)
            student.load_state_dict(blob["model_state_dict"], strict=True)
            start_step = int(blob.get("step", 0))
            qat_active = bool(blob.get("qat_active", False))
            if opt.muon is not None and blob.get("muon_state") is not None:
                opt.muon.load_state_dict(blob["muon_state"])
            if opt.adamw is not None and blob.get("adamw_state") is not None:
                opt.adamw.load_state_dict(blob["adamw_state"])
            tracker.load_state_dict(blob.get("overfit_tracker", {}))
            student.set_qat(enabled=qat_active, bits=args.qat_bits)
            ensure_fp32_critical_params(student)
            print(f"[stage4a:{tier}] Resumed from {res_p} at step={start_step}", flush=True)

    val_blocker = build_stage1b_val_blocker()
    for _, txt in STAGE4A_HELD_OUT_YUE:
        val_blocker.add(normalize_for_isolation(txt))

    if args.smoke:
        g = torch.Generator().manual_seed(20261216)

        def _smoke_stream():
            while True:
                ids_c = torch.randint(CHAR_START, CHAR_START + 1200, (args.batch_size // 2, args.seq_len), generator=g)
                ids_e = torch.randint(ASCII_START + 95, ASCII_START + 1200, (args.batch_size - args.batch_size // 2, args.seq_len), generator=g)
                ids = torch.cat([ids_c, ids_e], dim=0)
                ids[:, 0] = BOS_ID
                ids[:, -1] = EOS_ID
                yield ids.to(device)

        stream = _smoke_stream()
    else:
        py_tsv = resolve_lexicon_path(args.word_py_tsv, "v9_word_py.tsv.gz")
        jp_tsv = resolve_lexicon_path(args.jyutping_tsv, "jyutping_lexicon.tsv.gz")
        py_vit = VerifiedPhoneticViterbi.from_tsv(py_tsv, frozenset(tok.pinyin_to_id.keys())) if py_tsv is not None else None
        jp_vit = VerifiedPhoneticViterbi.from_tsv(jp_tsv, frozenset(tok.jyutping_to_id.keys())) if jp_tsv is not None else None
        raw_it = _raw_stage4a_multilingual_stream(
            tok,
            isolator,
            py_vit,
            jp_vit,
            val_blocker,
            args.batch_size,
            args.seq_len,
            everyday_csw_jsonl=Path(args.everyday_csw_jsonl) if args.everyday_csw_jsonl else None,
            github_csw_jsonl=Path(args.github_csw_jsonl) if args.github_csw_jsonl else None,
            hk_open_yue_jsonl=Path(args.hk_open_yue_jsonl) if args.hk_open_yue_jsonl else None,
        )
        stream = start_prefetch_stream(raw_it, device=device, maxsize=32)

    qat_start = int(args.total_steps * 0.80)
    t0 = time.time()
    last_metrics: dict[str, Any] = {}

    def _payload(st_step: int) -> dict[str, Any]:
        return {
            "stage": f"stage4a_{tier}",
            "target_tier": tier,
            "step": st_step,
            "qat_active": qat_active,
            "config": asdict(student.cfg),
            "layer_map": lmap,
            "model_state_dict": student.state_dict(),
            "muon_state": opt.muon.state_dict() if opt.muon is not None else None,
            "adamw_state": opt.adamw.state_dict() if opt.adamw is not None else None,
            "metrics": last_metrics,
            "overfit_tracker": tracker.state_dict(),
        }

    for step in range(start_step + 1, args.total_steps + 1):
        if (not qat_active) and step > qat_start:
            # Snapshot pre-QAT BF16 checkpoint and reset tracker so QAT cooldown is NEVER rolled back to BF16!
            if not args.smoke:
                atomic_save_checkpoint(
                    out_dir / f"stage4a_{tier}_pre_qat.pt",
                    _payload(step - 1),
                    drive_dir=drive_dir,
                    tag=f"stage4a-{tier}-preqat",
                    async_save=True,
                )
            tracker.best_val = float("inf")
            tracker.best_step = 0
            tracker.consecutive_worse = 0
            qat_active = True
            student.set_qat(enabled=True, bits=args.qat_bits)
            print(
                f"[stage4a:{tier}] Step {step}: ENABLED QuEST H_32 Q{args.qat_bits}_G32 QAT + z_weight={args.z_weight_cooldown} "
                f"(reset best-val tracker for QAT phase)!",
                flush=True,
            )

        lr_scale = cosine_warmup_lr_scale(step, args.total_steps, warmup_steps=args.warmup_steps, min_scale=0.08)
        opt.set_lr_scale(lr_scale, args.muon_lr, args.adamw_lr)
        z_w = args.z_weight_cooldown if qat_active else args.z_weight_bf16

        opt.zero_grad()
        bal.reset()
        ce_acc = kl_acc = rkl_acc = tot_acc = 0.0
        use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
        for _ in range(args.grad_accum):
            ids = next(stream)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    t_out = teacher(input_ids=ids, top_k=1, return_logits=False)
                s_out = student(input_ids=ids, top_k=1, return_logits=False)
                loss_b, info = b_distill_loss(
                    student, teacher, s_out, t_out, ids[:, 1:], lmap,
                    temperature=args.distill_temp,
                    alpha_kl=args.alpha_kl,
                    alpha_router=args.alpha_router,
                    z_weight=z_w,
                )
                lb = bal.micro_loss_and_accumulate(s_out["router_stats"], valid_mask=(ids != PAD_ID))
                loss_micro = (loss_b + 0.01 * lb) / float(args.grad_accum)
            loss_micro.backward()
            ce_acc += info["ce"] / float(args.grad_accum)
            kl_acc += info["kl"] / float(args.grad_accum)
            rkl_acc += info["router_kl"] / float(args.grad_accum)
            tot_acc += info["total"] / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        train_ema = tracker.update_train_loss(ce_acc)

        last_metrics = {
            "total": round(tot_acc, 4),
            "ce": round(ce_acc, 4),
            "kl": round(kl_acc, 4),
            "router_kl": round(rkl_acc, 4),
            "train_ce_ema": round(train_ema, 4),
            "qat_active": float(qat_active),
        }
        if args.smoke or step % 50 == 0 or step == args.total_steps:
            print(
                f"[stage4a:{tier}] step={step}/{args.total_steps} tot={tot_acc:.4f} ce={ce_acc:.4f} "
                f"kl={kl_acc:.4f} rkl={rkl_acc:.4f} qat={int(qat_active)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.total_steps:
            ev = run_stage4a_validation(
                student, teacher, tok, device, amp_dtype=amp_dtype, temperature=args.distill_temp, max_seq_len=min(256, student.cfg.max_seq_len)
            )
            st = tracker.record_eval(step, ev["val_ce"], val_ce_for_gap=ev["val_ce"], metrics=ev, tag=f"stage4a-{tier}")
            last_metrics.update(ev)
            last_metrics["train_val_gap"] = st["train_val_gap"]
            print(
                f"[stage4a:{tier}-eval] step={step} val_ce={ev['val_ce']:.4f} (best={st['best_val']:.4f}@{st['best_step']}) "
                f"val_kl={ev['val_kl']:.4f} gap={st['train_val_gap']:+.4f} ime_acc={ev['ime_rerank_acc']}% "
                f"|logZ|={ev['mean_abs_logZ']:.4f} spec=({ev['spec_cmn_pct']}/{ev['spec_en_pct']}/{ev['spec_yue_pct']}%)",
                flush=True,
            )
            if st["is_best"]:
                atomic_save_checkpoint(
                    out_dir / f"stage4a_{tier}_best.pt", _payload(step), drive_dir=drive_dir, tag=f"stage4a-{tier}-best", async_save=True
                )
            if st["should_stop"]:
                print(f"[stage4a:{tier}] Early-stopping at step={step} -> rolling back to stage4a_{tier}_best.pt.", flush=True)
                break

        if step % args.save_every == 0 or step == args.total_steps:
            atomic_save_checkpoint(
                out_dir / f"stage4a_{tier}_latest.pt", _payload(step), drive_dir=drive_dir, tag=f"stage4a-{tier}", async_save=True
            )

    flush_async_saves()
    final_step = step if "step" in locals() else start_step
    best_4a_path = resolve_existing_checkpoint(
        [out_dir / f"stage4a_{tier}_best.pt", (drive_dir / f"stage4a_{tier}_best.pt") if drive_dir else ""]
    )
    if best_4a_path is not None:
        best_b = torch.load(best_4a_path, map_location="cpu", weights_only=False)
        student.load_state_dict(best_b["model_state_dict"], strict=True)
        qat_active = bool(best_b.get("qat_active", qat_active))
        final_step = int(best_b.get("step", final_step))
        last_metrics = dict(best_b.get("metrics", last_metrics))
        student.set_qat(enabled=qat_active, bits=args.qat_bits)
        ensure_fp32_critical_params(student)

    atomic_save_checkpoint(
        out_dir / f"stage4a_{tier}_final.pt", _payload(final_step), drive_dir=drive_dir, tag=f"stage4a-{tier}-final"
    )
    assert len(lmap) == s_cfg.n_layers
    assert all(torch.isfinite(p).all() for p in student.parameters())
    if args.smoke:
        assert (out_dir / f"stage4a_{tier}_best.pt").is_file()
        assert (out_dir / f"stage4a_{tier}_final.pt").is_file()
        print(
            f"[stage4a-smoke:{tier}] PASS! Cross-stream mHC(4->2) lockstep B-Distill + Q{args.qat_bits}_G32 + "
            f"disjoint val + best/final ckpt verified (layer_map={lmap}, val_ce={last_metrics.get('val_ce')})."
        )


@torch.inference_mode()
def sample_rollouts_opd_batch(
    model: SongyanOmniV10,
    audio_embeds_list: list[torch.Tensor],
    prefix_ids_list: list[list[int]],
    *,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_p: float = 0.95,
    router_prior_bias: dict[str, float] | None = None,
    loop_guard: bool = True,
) -> list[tuple[list[int], bool]]:
    """Left-padded batched KV-cached on-policy rollout sampler (pure T-sampling, no greedy override).

    Returns `[(tokens_without_eos, reached_eos), ...]` matching `audio_embeds_list`.
    """
    B = len(audio_embeds_list)
    if B == 0:
        return []
    device = audio_embeds_list[0].device
    amp_dtype = audio_embeds_list[0].dtype
    D = model.cfg.d_model
    end_t = torch.tensor([[AUDIO_END_ID]], dtype=torch.long, device=device)
    end_emb = model.embed_tokens_for_asr(end_t).to(amp_dtype)[0]  # [1, D]

    prompt_embs: list[torch.Tensor] = []
    prompt_amasks: list[torch.Tensor] = []
    prompt_eids: list[torch.Tensor] = []
    prompt_rmasks: list[torch.Tensor] = []
    eff_max_new_list: list[int] = []

    for i in range(B):
        ae = audio_embeds_list[i]
        if ae.ndim == 3:
            ae = ae[0]
        pref = prefix_ids_list[i]
        P_len = len(pref)
        max_aud = max(1, model.cfg.max_seq_len - P_len - 2)
        if ae.size(0) > max_aud:
            ae = ae[:max_aud]
        T_a = ae.size(0)
        eff_max_new_list.append(min(int(max_new_tokens), max(1, model.cfg.max_seq_len - P_len - T_a - 2)))
        pref_t = torch.tensor([pref], dtype=torch.long, device=device)
        p_emb = model.embed_tokens_for_asr(pref_t).to(amp_dtype)[0]

        seq_emb = torch.cat([p_emb, ae, end_emb], dim=0)
        seq_am = torch.cat(
            [
                torch.zeros(P_len, dtype=torch.bool, device=device),
                torch.ones(T_a, dtype=torch.bool, device=device),
                torch.zeros(1, dtype=torch.bool, device=device),
            ],
            dim=0,
        )
        seq_eid = torch.cat([pref_t[0], torch.zeros(T_a, dtype=torch.long, device=device), end_t[0]], dim=0)
        seq_rm = torch.zeros(P_len + T_a + 1, dtype=torch.bool, device=device)
        seq_rm[0] = True
        seq_rm[P_len - 1] = True
        seq_rm[P_len + T_a] = True

        prompt_embs.append(seq_emb)
        prompt_amasks.append(seq_am)
        prompt_eids.append(seq_eid)
        prompt_rmasks.append(seq_rm)

    L_max = max(e.size(0) for e in prompt_embs)
    full_in = torch.zeros((B, L_max, D), dtype=amp_dtype, device=device)
    amask = torch.zeros((B, L_max), dtype=torch.bool, device=device)
    eids = torch.zeros((B, L_max), dtype=torch.long, device=device)
    rmask = torch.zeros((B, L_max), dtype=torch.bool, device=device)
    kpm = torch.zeros((B, L_max), dtype=torch.bool, device=device)
    pos_ids = torch.zeros((B, L_max), dtype=torch.long, device=device)
    real_lens = torch.zeros(B, dtype=torch.long, device=device)

    for i in range(B):
        Li = prompt_embs[i].size(0)
        pad = L_max - Li
        full_in[i, pad:] = prompt_embs[i]
        amask[i, pad:] = prompt_amasks[i]
        eids[i, pad:] = prompt_eids[i]
        rmask[i, pad:] = prompt_rmasks[i]
        kpm[i, pad:] = True
        pos_ids[i, pad:] = torch.arange(Li, device=device, dtype=torch.long)
        real_lens[i] = Li

    out = model(
        inputs_embeds=full_in,
        token_ids_for_engram=eids,
        boundary_reset_mask=rmask,
        audio_frame_mask=amask,
        router_prior_bias=router_prior_bias,
        asr_mode=True,
        position_ids=pos_ids,
        key_padding_mask=kpm,
    )
    kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
    next_toks = _safe_sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p).squeeze(-1)
    gens: list[list[int]] = [[] for _ in range(B)]
    reached_eos = [False] * B
    finished = [eff_max_new_list[i] <= 0 for i in range(B)]
    max_steps = max(eff_max_new_list) if eff_max_new_list else 0
    cur_pos = real_lens.clone()

    for step_idx in range(max_steps):
        nxt_cpu = next_toks.tolist()
        all_done = True
        for i in range(B):
            if finished[i]:
                continue
            tid = int(nxt_cpu[i])
            if tid == EOS_ID:
                reached_eos[i] = True
                finished[i] = True
                continue
            gens[i].append(tid)
            if loop_guard and _check_and_trim_loop(gens[i]):
                finished[i] = True
                continue
            if step_idx + 1 >= eff_max_new_list[i]:
                finished[i] = True
            else:
                all_done = False
        if all_done:
            break

        kpm = torch.cat([kpm, torch.ones((B, 1), dtype=torch.bool, device=device)], dim=1)
        step_in = next_toks.unsqueeze(1)
        step_pos = cur_pos.unsqueeze(1)
        out = model(
            input_ids=step_in,
            kv_caches=kvs,
            conv_states=convs,
            engram_prev_ids=eng_prev,
            router_prior_bias=router_prior_bias,
            asr_mode=True,
            position_ids=step_pos,
            key_padding_mask=kpm,
        )
        kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
        next_toks = _safe_sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p).squeeze(-1)
        cur_pos = cur_pos + 1

    return [(gens[i], reached_eos[i]) for i in range(B)]


def run_phase_4b(args: argparse.Namespace, tok: SongyanUnifiedTokenizer, isolator: EvalIsolator) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not args.smoke) else torch.float32
    tier = args.target_tier

    # Verify live spot-check ASR hygiene guards in Stage 4B too
    assert normalize_asr_transcript("<Speaker1>: Hello world", "en") == "Hello world"
    assert normalize_asr_transcript("可以分為簡單版及完整版，無助的他們馬上趕過去", "cmn") == "可以分为简单版及完整版，无助的他们马上赶过去"
    assert args.silence_prob >= 0.10, f"v3.4 hard guardrail requires silence_prob >= 0.10, got {args.silence_prob}"

    out_dir = Path(args.out_dir or (ROOT / ".scratch" / f"stage4b_{tier}_smoke" if args.smoke else f"/content/artifacts_v10/stage4b_{tier}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = (
        None
        if (args.smoke or str(args.drive_dir).strip().lower() == "none")
        else Path(args.drive_dir or f"/content/drive/MyDrive/songyan_v10/stage4b_{tier}")
    )

    if args.smoke:
        args.sft_steps = 4
        args.grpo_steps = 3
        args.batch_size = 2
        args.grad_accum = 1
        args.warmup_steps = 2
        args.encoder_warmup_freeze_steps = 2
        args.sft_eval_every = 2
        args.opd_eval_every = 2
        args.grpo_eval_every = 2
        args.save_every = 2
        args.opd_max_new_tokens = 10
        args.grpo_batch_items = 2
        args.grpo_max_new_tokens = 8

        # Smoke teacher: if --teacher-stage3-ckpt points to an existing smoke checkpoint (e.g. Stage 3 v4 with
        # speech_text_ffn_dim > 0 + merged encoder_state_dict), load it strictly to verify end-to-end Stage 3->4B handoff!
        smoke_t3 = Path(args.teacher_stage3_ckpt) if args.teacher_stage3_ckpt else None
        if smoke_t3 is not None and smoke_t3.is_file():
            teacher, t3_blob = load_omni_checkpoint(
                smoke_t3, device=device, amp_dtype=amp_dtype, master_dtype=amp_dtype, with_speech_adapter=True
            )
            teacher.eval()
            t_enc_dim = int(teacher.cfg.audio_encoder_dim)
            t_enc_layers = len(teacher.cfg.audio_fusion_layers)
            t_encoder, _ = load_causal_aut_encoder(
                "L", device=device, dtype=amp_dtype, smoke=True, smoke_dim=t_enc_dim, smoke_layers=t_enc_layers
            )
            if "encoder_state_dict" in t3_blob:
                t_encoder.load_state_dict(t3_blob["encoder_state_dict"], strict=True)
            t_encoder.eval()
            t_enc_causal = str(t3_blob.get("encoder_window_mode", args.encoder_window_mode)) == "causal"
            print(
                f"[stage4b-smoke] Loaded Stage 3 teacher ckpt {smoke_t3} "
                f"(speech_text_ffn_dim={teacher.cfg.speech_text_ffn_dim}, enc_dim={t_enc_dim}, "
                f"t_enc_causal={t_enc_causal})",
                flush=True,
            )
        else:
            # Default smoke teacher (Flagship L proxy: 6L x 64D, mHC=4, 4L x 96D encoder to exercise 64->96 denoise proj!)
            t_cfg = SongyanOmniConfig(
                tier="teacher_l_smoke", d_model=64, n_layers=6, n_heads=4, n_kv_heads=2, head_dim=16,
                shared_ffn_dim=64, mhc_streams=4, pack_names=("cmn", "en", "yue"), pack_ffn_dim=96,
                engram_layers=(1, 3), engram_num_buckets=256, engram_dim=32, engram_num_heads=4,
                audio_encoder_dim=96, audio_fusion_layers=(0, 1, 2, 3),
                audio_projector_ffn_dim=64, speech_pack_ffn_dim=64,
            )
            teacher = SongyanOmniV10(t_cfg, with_speech_adapter=True).to(device=device, dtype=amp_dtype).eval()
            t_encoder, _ = load_causal_aut_encoder("L", device=device, dtype=amp_dtype, smoke=True, smoke_dim=96, smoke_layers=4)
            t_encoder.eval()
            t_enc_causal = args.encoder_window_mode == "causal"

        # Smoke student (strictly speech_text_ffn_dim=0 for mobile Tier M/S!)
        s_cfg = SongyanOmniConfig(
            tier=f"v10_{tier}_smoke", d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, head_dim=16,
            shared_ffn_dim=64, mhc_streams=2, pack_names=("cmn", "en", "yue"), pack_ffn_dim=64,
            engram_layers=(1, 2), engram_num_buckets=128, engram_dim=32, engram_num_heads=4,
            qat_bits=args.qat_bits,
            audio_encoder_dim=64, audio_fusion_layers=(0, 1, 2, 3),
            audio_projector_ffn_dim=64, speech_pack_ffn_dim=64, speech_text_ffn_dim=0,
        )
        student = SongyanOmniV10(s_cfg, with_speech_adapter=False).to(device=device, dtype=amp_dtype)
        s_encoder, s_enc_src = load_causal_aut_encoder(
            tier.upper(), device=device, dtype=amp_dtype, smoke=True, smoke_dim=64, smoke_layers=4
        )
    else:
        # 1. Load frozen Flagship v10-L Stage 3 teacher (+ 24L x 1024D teacher encoder)
        t3_path = resolve_existing_checkpoint(
            [
                args.teacher_stage3_ckpt,
                "/content/drive/MyDrive/songyan_v10/stage3_speech/stage3_final.pt",
                "/content/drive/MyDrive/songyan_v10/stage3_speech/stage3_grpo_best.pt",
                "/content/drive/MyDrive/songyan_v10/stage3_speech/stage3_sft_best.pt",
            ]
        )
        assert t3_path is not None, f"Stage 3 Flagship teacher checkpoint not found (checked {args.teacher_stage3_ckpt})"
        teacher, t3_blob = load_omni_checkpoint(t3_path, device=device, amp_dtype=amp_dtype, master_dtype=amp_dtype, with_speech_adapter=True)
        teacher.eval()
        t_encoder, _ = load_causal_aut_encoder(
            "L", encoder_ckpt=str(t3_path), device=device, dtype=amp_dtype, smoke=False, grad_checkpointing=False
        )
        if "encoder_state_dict" in t3_blob:
            t_encoder.load_state_dict(t3_blob["encoder_state_dict"], strict=True)
        t_encoder.eval()
        t_enc_causal = str(t3_blob.get("encoder_window_mode", args.encoder_window_mode)) == "causal"

        # 2. Load frozen Stage 4A student checkpoint in FP32 master precision (with BF16 autocast)
        s4a_path = resolve_existing_checkpoint(
            [
                args.student_4a_ckpt,
                f"/content/drive/MyDrive/songyan_v10/stage4a_{tier}/stage4a_{tier}_best.pt",
                f"/content/drive/MyDrive/songyan_v10/stage4a_{tier}/stage4a_{tier}_final.pt",
            ]
        )
        assert s4a_path is not None, f"Stage 4A student checkpoint not found (checked {args.student_4a_ckpt})"
        student, _ = load_omni_checkpoint(s4a_path, device=device, amp_dtype=amp_dtype, master_dtype=torch.float32, with_speech_adapter=False)

        # Enforce exact v3.4 0-indexed student encoder tap layers (M: 18L taps (3,8,13,17); S: 12L taps (2,5,8,11))
        student.cfg.audio_encoder_dim = 896
        student.cfg.audio_fusion_layers = (3, 8, 13, 17) if tier == "m" else (2, 5, 8, 11)
        # Skip encoder gradient checkpointing on high-VRAM GPUs (>=40 GB) for ~30% faster Stage 4B throughput.
        use_enc_gc = (
            device.type == "cuda"
            and (torch.cuda.get_device_properties(device).total_memory < 40 * (1024 ** 3))
        )
        s_encoder, s_enc_src = load_causal_aut_encoder(
            tier.upper(),
            encoder_ckpt=args.student_encoder_ckpt,
            device=device,
            dtype=torch.float32,
            smoke=False,
            grad_checkpointing=use_enc_gc,
        )

    for p in teacher.parameters():
        p.requires_grad = False
    teacher.invalidate_qat_caches()
    for p in t_encoder.parameters():
        p.requires_grad = False

    # Snapshot student typing logits BEFORE attaching speech adapter -> hard 0.000000% drift anchor!
    probe_typing = torch.randint(288, 900, (2, 16), device=device)
    probe_typing[:, 0] = BOS_ID
    student.eval()
    with torch.no_grad():
        ref_typing_cmn_en = student(input_ids=probe_typing, allowed_packs=("cmn", "en"))["logits"].clone()
        ref_typing_all = (
            student(input_ids=probe_typing, allowed_packs=("cmn", "en", "yue"))["logits"].clone()
            if "yue" in student.cfg.pack_names
            else None
        )
    student.train()

    # Attach speech_adapter + pack_speech (+ optional ASR-only Attention/FFN LoRA) and 100% FREEZE student text base & packs!
    student.enable_speech_adapter(
        attn_lora_rank=args.attn_lora_rank,
        attn_lora_alpha=args.attn_lora_alpha,
        ffn_lora_rank=args.ffn_lora_rank,
        ffn_lora_alpha=args.ffn_lora_alpha,
    )
    student.to(device=device, dtype=torch.float32)
    ensure_fp32_critical_params(student)
    student.freeze_base_and_packs(trainable_packs=(), train_speech=True)
    for name, p in student.named_parameters():
        if p.requires_grad:
            assert (
                ("speech_adapter" in name)
                or ("speech_ffn" in name)
                or ("speech_lora" in name)
                or ("speech_ffn_lora" in name)
            ), (
                f"Non-speech student param unfrozen: {name}"
            )

    _assert_zero_typing_drift(student, probe_typing, ref_typing_cmn_en, ref_typing_all, f"before_stage4b_{tier}")

    joint_enc = not args.freeze_encoder
    set_encoder_trainable(s_encoder, trainable=joint_enc)
    opt_adapter = PartitionedMuonAdamW(student, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay)
    assert not any(
        "speech_lora" in n or "speech_ffn_lora" in n or "asr_ctrl_embeds" in n
        for n in opt_adapter.muon_names
    ), "LoRA / ASR control embeddings must route strictly to AdamW, never Muon!"
    opt_encoder = (
        PartitionedMuonAdamW(
            s_encoder,
            muon_lr=args.muon_lr * args.encoder_lr_mult,
            adamw_lr=args.adamw_lr * args.encoder_lr_mult,
            weight_decay=args.weight_decay,
        )
        if joint_enc
        else None
    )
    if joint_enc and args.encoder_warmup_freeze_steps > 0:
        set_encoder_trainable(s_encoder, trainable=False)

    # Trainable linear projections for Teacher Encoder Clean-Feature Denoising Distillation
    # (kept completely outside `student`/`s_encoder` so they are automatically discarded at export!).
    n_denoise_taps = min(len(student.cfg.audio_fusion_layers), len(teacher.cfg.audio_fusion_layers))
    denoise_tap_weights = (
        (0.0, 0.15, 0.30, 0.55) if n_denoise_taps == 4 else tuple(1.0 / max(1, n_denoise_taps) for _ in range(n_denoise_taps))
    )
    denoise_projs: nn.ModuleDict | None = None
    opt_denoise: torch.optim.AdamW | None = None
    if joint_enc and args.denoise_weight > 0.0:
        denoise_projs = nn.ModuleDict(
            {
                str(ti): nn.Linear(int(student.cfg.audio_encoder_dim), int(teacher.cfg.audio_encoder_dim), bias=False)
                for ti, tw in enumerate(denoise_tap_weights)
                if tw > 0.0
            }
        ).to(device=device, dtype=torch.float32)
        opt_denoise = torch.optim.AdamW(denoise_projs.parameters(), lr=args.adamw_lr, weight_decay=args.weight_decay)

    sft_tracker = OverfitGuardTracker(
        metric_name="val_ce",
        lower_is_better=True,
        min_delta=1e-3,
        warn_patience=3,
        stop_patience=args.early_stop_patience,
        history_path=out_dir / f"stage4b_{tier}_sft_eval_history.jsonl",
    )
    opd_tracker = OverfitGuardTracker(
        metric_name="val_guard_score",
        lower_is_better=True,
        min_delta=0.05,
        warn_patience=3,
        stop_patience=args.early_stop_patience,
        history_path=out_dir / f"stage4b_{tier}_opd_eval_history.jsonl",
    )
    grpo_tracker = OverfitGuardTracker(
        metric_name="val_guard_score",
        lower_is_better=True,
        min_delta=0.05,
        warn_patience=3,
        stop_patience=args.early_stop_patience,
        history_path=out_dir / f"stage4b_{tier}_grpo_eval_history.jsonl",
    )

    sft_start_step = 0
    opd_start_step = 0
    grpo_start_step = 0
    enc_unfrozen = False
    resumed_opd_blob: dict[str, Any] | None = None
    resumed_grpo_blob: dict[str, Any] | None = None
    if args.resume and not args.smoke:
        grpo_res = resolve_existing_checkpoint(
            [out_dir / f"stage4b_{tier}_grpo_latest.pt", (drive_dir / f"stage4b_{tier}_grpo_latest.pt") if drive_dir else ""]
        )
        opd_res = resolve_existing_checkpoint(
            [out_dir / f"stage4b_{tier}_opd_latest.pt", (drive_dir / f"stage4b_{tier}_opd_latest.pt") if drive_dir else ""]
        )
        sft_res = resolve_existing_checkpoint(
            [out_dir / f"stage4b_{tier}_latest.pt", (drive_dir / f"stage4b_{tier}_latest.pt") if drive_dir else ""]
        )
        if grpo_res is not None:
            blob = torch.load(grpo_res, map_location="cpu", weights_only=False)
            student.load_state_dict(blob["model_state_dict"], strict=True)
            s_encoder.load_state_dict(blob["encoder_state_dict"], strict=True)
            sft_start_step = args.sft_steps
            opd_start_step = args.opd_steps
            grpo_start_step = int(blob.get("step", 0))
            grpo_tracker.load_state_dict(blob.get("overfit_tracker", {}))
            resumed_grpo_blob = blob
            print(f"[stage4b:{tier}] Resumed Phase 4B GRPO from {grpo_res} at step={grpo_start_step}", flush=True)
        elif opd_res is not None and args.opd_steps > 0:
            blob = torch.load(opd_res, map_location="cpu", weights_only=False)
            student.load_state_dict(blob["model_state_dict"], strict=True)
            s_encoder.load_state_dict(blob["encoder_state_dict"], strict=True)
            sft_start_step = args.sft_steps
            opd_start_step = int(blob.get("step", 0))
            opd_tracker.load_state_dict(blob.get("overfit_tracker", {}))
            resumed_opd_blob = blob
            print(f"[stage4b:{tier}] Resumed Phase 4B-2 OPD from {opd_res} at step={opd_start_step}", flush=True)
        elif sft_res is not None:
            blob = torch.load(sft_res, map_location="cpu", weights_only=False)
            student.load_state_dict(blob["model_state_dict"], strict=True)
            s_encoder.load_state_dict(blob["encoder_state_dict"], strict=True)
            sft_start_step = int(blob.get("step", 0))
            sft_tracker.load_state_dict(blob.get("overfit_tracker", {}))
            enc_unfrozen = bool(blob.get("enc_unfrozen", joint_enc and sft_start_step > args.encoder_warmup_freeze_steps))
            if enc_unfrozen and joint_enc:
                set_encoder_trainable(s_encoder, trainable=True)
            if opt_adapter.muon is not None and blob.get("opt_adapter_muon") is not None:
                opt_adapter.muon.load_state_dict(blob["opt_adapter_muon"])
            if opt_adapter.adamw is not None and blob.get("opt_adapter_adamw") is not None:
                opt_adapter.adamw.load_state_dict(blob["opt_adapter_adamw"])
            if opt_encoder is not None:
                if opt_encoder.muon is not None and blob.get("opt_encoder_muon") is not None:
                    opt_encoder.muon.load_state_dict(blob["opt_encoder_muon"])
                if opt_encoder.adamw is not None and blob.get("opt_encoder_adamw") is not None:
                    opt_encoder.adamw.load_state_dict(blob["opt_encoder_adamw"])
            if denoise_projs is not None and blob.get("denoise_projs_state_dict") is not None:
                denoise_projs.load_state_dict(blob["denoise_projs_state_dict"], strict=True)
            if opt_denoise is not None and blob.get("opt_denoise") is not None:
                opt_denoise.load_state_dict(blob["opt_denoise"])
            print(f"[stage4b:{tier}] Resumed Phase 4B distill from {sft_res} at step={sft_start_step} (enc_unfrozen={enc_unfrozen})", flush=True)
        ensure_fp32_critical_params(student)
        student.freeze_base_and_packs(trainable_packs=(), train_speech=True)

    mel_ext = MelExtractor(device=device)
    data_dir = Path(args.data_dir)
    augmenter = AcousticAugmenter(None if args.smoke else (data_dir / "acoustic_bank"), split="train")
    eval_augmenter = AcousticAugmenter(None if args.smoke else (data_dir / "acoustic_bank"), split="eval")
    aug_strength_ref = [float(args.aug_strength)]
    real_only_ref = [False]

    need_clean_wav = (denoise_projs is not None)
    corpus: ShardedSpeechCorpus | None = None
    if args.smoke:
        smoke_rng = np.random.default_rng(20261216)
        val_items = make_smoke_speech_val_items(augmenter, smoke_rng)

        def _smoke_batch_stream() -> Iterator[list[dict[str, Any]]]:
            sr = 16000
            t1 = np.arange(int(1.1 * sr), dtype=np.float32) / sr
            samples = [
                ("我把PR合并到GitHub", "cmn", "GitHub,PR"),
                ("佢喺屋企寫緊代碼", "yue", "Docker,API"),
                ("Deploy Docker container", "en", "Docker,Redis"),
            ]
            idx = 0
            while True:
                batch = []
                for _ in range(args.batch_size):
                    idx += 1
                    if idx % 4 == 0:
                        w = augmenter.generate_silence_negative(smoke_rng)[: int(0.9 * sr)]
                        rec_s: dict[str, Any] = {"wav": w, "text": "", "ids": [], "lang": "cmn", "is_silence": True, "ctx": "Redis"}
                        if need_clean_wav:
                            rec_s["clean_wav"] = np.zeros_like(w)
                        batch.append(rec_s)
                    else:
                        txt, lang, ctx = samples[idx % len(samples)]
                        raw_w = (0.14 * np.sin(2 * math.pi * (240 + 35 * (idx % 3)) * t1)).astype(np.float32)
                        if need_clean_wav:
                            cw, w = augmenter.augment_speech_paired(raw_w, smoke_rng, aug_strength=aug_strength_ref[0], max_sec=2.0)
                            batch.append({"wav": w, "clean_wav": cw, "text": txt, "ids": tok.encode(txt), "lang": lang, "is_silence": False, "ctx": ctx})
                        else:
                            w = augmenter.augment_speech(raw_w, smoke_rng, aug_strength=aug_strength_ref[0], max_sec=2.0)
                            batch.append({"wav": w, "text": txt, "ids": tok.encode(txt), "lang": lang, "is_silence": False, "ctx": ctx})
                yield batch

        batch_stream = _smoke_batch_stream()
    else:
        excl = [s.strip() for s in str(args.exclude_sources or "").split(",") if s.strip()]
        corpus = ShardedSpeechCorpus(data_dir, isolator, exclude_sources=excl, csw_boost=args.csw_boost)
        if excl:
            print(
                f"[stage4b:{tier}] Excluded sources={excl} (dropped_excluded={corpus.stats.get('dropped_excluded', 0)})",
                flush=True,
            )
        assert corpus.stats["train_total"] > 0, f"No training audio found under {data_dir}!"
        val_items = preload_disjoint_speech_val(corpus, eval_augmenter, n_silence_probes=24, n_noisy_probes=50)
        batch_stream = start_speech_batch_prefetcher(
            corpus,
            augmenter,
            tok,
            batch_size=args.batch_size,
            silence_prob=args.silence_prob,
            hotword_pos_prob=args.hotword_pos_prob,
            hotword_neg_prob=args.hotword_neg_prob,
            max_audio_sec=args.max_audio_sec,
            long_concat_prob=args.long_concat_prob,
            aug_strength_ref=aug_strength_ref,
            real_only_ref=real_only_ref,
            step_offset=sft_start_step,
            return_clean_wav=need_clean_wav,
        )

    def _ckpt_payload(
        phase_tag: str,
        step: int,
        metrics: dict[str, Any],
        trk: OverfitGuardTracker,
        *,
        include_sft_opt: bool = False,
        opt_opd_ref: PartitionedMuonAdamW | None = None,
        opt_grpo_ref: PartitionedMuonAdamW | None = None,
    ) -> dict[str, Any]:
        d: dict[str, Any] = {
            "stage": f"stage4b_{tier}_{phase_tag}",
            "target_tier": tier,
            "step": step,
            "qat_active": True,
            "base_qat_active": True,
            "speech_qat_active": False,
            "enc_unfrozen": bool(enc_unfrozen),
            "encoder_window_mode": str(args.encoder_window_mode),
            "config": asdict(student.cfg),
            "encoder_source": s_enc_src,
            "model_state_dict": student.state_dict(),
            "encoder_state_dict": s_encoder.state_dict(),
            "metrics": metrics,
            "overfit_tracker": trk.state_dict(),
        }
        if include_sft_opt:
            d["opt_adapter_muon"] = opt_adapter.muon.state_dict() if opt_adapter.muon is not None else None
            d["opt_adapter_adamw"] = opt_adapter.adamw.state_dict() if opt_adapter.adamw is not None else None
            if opt_encoder is not None:
                d["opt_encoder_muon"] = opt_encoder.muon.state_dict() if opt_encoder.muon is not None else None
                d["opt_encoder_adamw"] = opt_encoder.adamw.state_dict() if opt_encoder.adamw is not None else None
            if denoise_projs is not None:
                d["denoise_projs_state_dict"] = denoise_projs.state_dict()
            if opt_denoise is not None:
                d["opt_denoise"] = opt_denoise.state_dict()
        if opt_opd_ref is not None:
            d["opt_opd_muon"] = opt_opd_ref.muon.state_dict() if opt_opd_ref.muon is not None else None
            d["opt_opd_adamw"] = opt_opd_ref.adamw.state_dict() if opt_opd_ref.adamw is not None else None
        if opt_grpo_ref is not None:
            d["opt_grpo_muon"] = opt_grpo_ref.muon.state_dict() if opt_grpo_ref.muon is not None else None
            d["opt_grpo_adamw"] = opt_grpo_ref.adamw.state_dict() if opt_grpo_ref.adamw is not None else None
        return d

    # =========================================================================
    # PHASE 4B-1: Speech Logit + 25Hz Aux-CTC + Clean-Feature Denoising Distill
    # =========================================================================
    anneal_start = int(args.sft_steps * (1.0 - args.clean_anneal_frac))
    enc_unfreeze_warmup = min(300, max(1, (args.sft_steps - args.encoder_warmup_freeze_steps) // 10))
    t0 = time.time()
    last_sft_metrics: dict[str, Any] = {}
    T_dist = args.distill_temp
    enc_causal = args.encoder_window_mode == "causal"

    for step in range(sft_start_step + 1, args.sft_steps + 1):
        if joint_enc and (not enc_unfrozen) and step > args.encoder_warmup_freeze_steps:
            set_encoder_trainable(s_encoder, trainable=True)
            enc_unfrozen = True
            print(
                f"[stage4b:{tier}:distill] Step {step}: UNFROZE student {tier.upper()} CausalAuTEncoder "
                f"(lr_mult={args.encoder_lr_mult}x, mini_warmup={enc_unfreeze_warmup} steps)!",
                flush=True,
            )

        if step > anneal_start:
            frac = (step - anneal_start) / float(max(1, args.sft_steps - anneal_start))
            aug_strength_ref[0] = max(0.15, float(args.aug_strength) - (float(args.aug_strength) - 0.15) * frac)
            real_only_ref[0] = True
        else:
            aug_strength_ref[0] = float(args.aug_strength)
            real_only_ref[0] = False

        lr_scale = cosine_warmup_lr_scale(step, args.sft_steps, warmup_steps=args.warmup_steps, min_scale=0.08)
        opt_adapter.set_lr_scale(lr_scale, args.muon_lr, args.adamw_lr)
        if opt_encoder is not None and enc_unfrozen:
            enc_ramp = min(1.0, max(1e-3, (step - args.encoder_warmup_freeze_steps) / float(enc_unfreeze_warmup)))
            opt_encoder.set_lr_scale(
                lr_scale * enc_ramp, args.muon_lr * args.encoder_lr_mult, args.adamw_lr * args.encoder_lr_mult
            )
        if opt_denoise is not None:
            for g in opt_denoise.param_groups:
                g["lr"] = args.adamw_lr * lr_scale

        opt_adapter.zero_grad()
        if opt_encoder is not None:
            opt_encoder.zero_grad()
        if opt_denoise is not None:
            opt_denoise.zero_grad(set_to_none=True)

        ce_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        kl_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        ctc_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        denoise_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(args.grad_accum):
            batch = next(batch_stream)
            wavs = [b["wav"] for b in batch]
            prefs = [build_speech_prefix_ids(tok, hotwords_ctx=b["ctx"]) for b in batch]
            tgts = [b["ids"] for b in batch]
            langs = [b["lang"] for b in batch]
            sil_flags = [b["is_silence"] for b in batch]
            dom_rpb = router_prior_for_lang(max(set(langs), key=langs.count))

            v_lens_cpu = mel_ext.compute_post_cnn_lens_cpu(wavs)
            mel_p, v_lens = mel_ext.batch_wavs_to_mels(wavs, dtype=amp_dtype)
            s_mel_p = (
                apply_mel_spec_augment(mel_p, v_lens, skip_mask=sil_flags, valid_lens_cpu=v_lens_cpu)
                if args.spec_augment
                else mel_p
            )
            if enc_causal:
                w_tok = 104
            else:
                r_w = random.random()
                w_tok = 104 if r_w < 0.50 else (52 if r_w < 0.70 else 26)
            use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)

            speech_idx = [i for i, sf in enumerate(sil_flags) if (not sf) and ("clean_wav" in batch[i])]
            s_idx_t = torch.tensor(speech_idx, dtype=torch.long, device=device) if speech_idx else None

            # Frozen Flagship v10-L Teacher forward (return_logits=False: only project active target tokens!)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_clean_taps: list[torch.Tensor] | None = None
                clean_vlens: torch.Tensor | None = None
                with torch.no_grad():
                    if denoise_projs is not None and speech_idx and (not t_enc_causal):
                        # Single clean-aligned W=104 pass serves BOTH teacher logits/CTC AND denoising target!
                        t_wavs = [
                            batch[i]["clean_wav"] if ((not sil_flags[i]) and ("clean_wav" in batch[i])) else wavs[i]
                            for i in range(len(batch))
                        ]
                        t_vlens_cpu = mel_ext.compute_post_cnn_lens_cpu(t_wavs)
                        t_mel_p, t_vlens = mel_ext.batch_wavs_to_mels(t_wavs, dtype=amp_dtype)
                        t_taps = extract_encoder_taps(
                            t_encoder, t_mel_p, t_vlens, teacher.cfg.audio_fusion_layers, causal=False, window_tokens=104
                        )
                        assert s_idx_t is not None
                        t_clean_taps = [t.index_select(0, s_idx_t) for t in t_taps]
                        clean_vlens = t_vlens.index_select(0, s_idx_t)
                    else:
                        t_vlens = v_lens
                        t_vlens_cpu = v_lens_cpu
                        t_taps = extract_encoder_taps(
                            t_encoder, mel_p, v_lens, teacher.cfg.audio_fusion_layers, causal=t_enc_causal, window_tokens=104
                        )
                        if denoise_projs is not None and speech_idx:
                            clean_wavs = [batch[i]["clean_wav"] for i in speech_idx]
                            clean_mel, clean_vlens = mel_ext.batch_wavs_to_mels(clean_wavs, dtype=amp_dtype)
                            t_clean_taps = extract_encoder_taps(
                                t_encoder, clean_mel, clean_vlens, teacher.cfg.audio_fusion_layers, causal=False, window_tokens=104
                            )

                    t_aud, t_ctc = teacher.speech_adapter(t_taps, teacher.embed_tokens.weight, compute_aux_ctc=True)
                    t_emb, t_amask, t_eids, t_rmask, t_ce_tgt = assemble_multimodal_sft_batch(
                        teacher, t_aud, t_vlens, prefs, tgts, device=device, amp_dtype=amp_dtype, valid_lens_cpu=t_vlens_cpu
                    )
                    t_out = teacher(
                        inputs_embeds=t_emb,
                        token_ids_for_engram=t_eids,
                        boundary_reset_mask=t_rmask,
                        audio_frame_mask=t_amask,
                        router_prior_bias=dom_rpb,
                        return_logits=False,
                        asr_mode=True,
                    )
                    t_hidden = t_out["hidden"].detach()

                # Student forward on noisy + SpecAugment mel with dynamic chunked-bidir window W
                if enc_unfrozen:
                    s_encoder.train()
                    s_taps = extract_encoder_taps(
                        s_encoder, s_mel_p, v_lens, student.cfg.audio_fusion_layers, causal=enc_causal, window_tokens=w_tok
                    )
                else:
                    s_encoder.eval()
                    with torch.no_grad():
                        s_taps = extract_encoder_taps(
                            s_encoder, s_mel_p, v_lens, student.cfg.audio_fusion_layers, causal=enc_causal, window_tokens=w_tok
                        )

                # Direct Teacher Encoder Clean-Feature Denoising Distillation (24L x 1024D -> 18L/12L x 896D,
                # via trainable linear projection discarded at export, masked off on is_silence, weighted 0.15/0.30/0.55)
                denoise_loss = torch.zeros((), device=device, dtype=torch.float32)
                if denoise_projs is not None and t_clean_taps is not None and clean_vlens is not None and s_idx_t is not None:
                    win_scale = 1.0 if w_tok >= 104 else (0.75 if w_tok >= 52 else 0.50)
                    d_acc = torch.zeros((), device=device, dtype=torch.float32)
                    for ti, tw in enumerate(denoise_tap_weights):
                        if tw <= 0.0:
                            continue
                        hs = s_taps[ti].index_select(0, s_idx_t)  # [B_s, T_s, D_s]
                        ht = t_clean_taps[ti].detach()  # [B_s, T_t, D_t]
                        t_min = min(hs.size(1), ht.size(1))
                        hs_proj = denoise_projs[str(ti)](hs[:, :t_min, :].float())
                        ht_f = ht[:, :t_min, :].float()
                        vl = torch.minimum(v_lens.index_select(0, s_idx_t), clean_vlens).clamp(max=t_min)
                        fmask = (torch.arange(t_min, device=device)[None, :] < vl[:, None]).float()
                        denom = fmask.sum().clamp(min=1.0)
                        cos_dist = 1.0 - F.cosine_similarity(hs_proj, ht_f, dim=-1)
                        hs_n = hs_proj * torch.rsqrt(hs_proj.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        ht_n = ht_f * torch.rsqrt(ht_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        l1_dist = F.smooth_l1_loss(hs_n, ht_n, reduction="none").mean(dim=-1)
                        d_acc = d_acc + tw * (((cos_dist + 0.25 * l1_dist) * fmask).sum() / denom)
                    denoise_loss = win_scale * d_acc

                s_aud, s_ctc = student.speech_adapter(s_taps, student.embed_tokens.weight, compute_aux_ctc=True)
                s_emb, s_amask, s_eids, s_rmask, s_ce_tgt = assemble_multimodal_sft_batch(
                    student, s_aud, v_lens, prefs, tgts, device=device, amp_dtype=amp_dtype, valid_lens_cpu=v_lens_cpu
                )
                s_out = student(
                    inputs_embeds=s_emb,
                    token_ids_for_engram=s_eids,
                    boundary_reset_mask=s_rmask,
                    audio_frame_mask=s_amask,
                    router_prior_bias=dom_rpb,
                    return_logits=False,
                    asr_mode=True,
                )
                s_hidden = s_out["hidden"]

            # 1. Sparse target-only Hard CE + Speech Decoder Logit KL (only projects valid text target positions!)
            min_t = min(s_hidden.size(1), t_hidden.size(1))
            v_pos = s_ce_tgt[:, :min_t] != -100
            if bool(v_pos.any()):
                s_h_v = s_hidden[:, :min_t][v_pos]
                t_h_v = t_hidden[:, :min_t][v_pos]
                tg_v = s_ce_tgt[:, :min_t][v_pos]
                s_logits_v = F.linear(s_h_v, student.embed_tokens.weight.to(s_h_v.dtype)).float() + student.lm_head_bias.float()
                with torch.no_grad():
                    t_logits_v = F.linear(t_h_v, teacher.embed_tokens.weight.to(t_h_v.dtype)).float() + teacher.lm_head_bias.float()
                    t_p_v = F.softmax(t_logits_v / T_dist, dim=-1)
                    t_lp_v = F.log_softmax(t_logits_v / T_dist, dim=-1)
                ce = F.cross_entropy(s_logits_v, tg_v)
                s_lp_v = F.log_softmax(s_logits_v / T_dist, dim=-1)
                speech_kl = (t_p_v * (t_lp_v - s_lp_v)).sum(dim=-1).mean() * (T_dist ** 2)
            else:
                zero_a = (s_hidden.sum() * 0.0).float()
                ce = zero_a
                speech_kl = zero_a

            # 2. 25Hz Aux-CTC hard loss + chunked frame-masked Teacher-Student 25Hz CTC KL + silence blank NLL
            ctc_total = torch.zeros((), device=device, dtype=torch.float32)
            if s_ctc is not None and t_ctc is not None:
                valid_ctc_idx = [
                    i for i in range(len(batch))
                    if (not sil_flags[i]) and len(tgts[i]) > 0 and (int(v_lens_cpu[i]) * 2 >= len(tgts[i]))
                ]
                sil_ctc_idx = [i for i in range(len(batch)) if sil_flags[i] and int(v_lens_cpu[i]) > 0]
                ctc_parts: list[torch.Tensor] = []
                if valid_ctc_idx:
                    s_ctc_sel_raw = s_ctc[valid_ctc_idx]
                    t_ctc_sel_raw = t_ctc[valid_ctc_idx].detach()
                    in_l = (v_lens[valid_ctc_idx] * 2).to(device)
                    tg_l = torch.tensor([len(tgts[i]) for i in valid_ctc_idx], dtype=torch.long, device=device)
                    flat_tg = torch.tensor(
                        [tid for i in valid_ctc_idx for tid in tgts[i]], dtype=torch.long, device=device
                    )
                    hard_ctc = F.ctc_loss(
                        F.log_softmax(s_ctc_sel_raw.float(), dim=-1).transpose(0, 1),
                        flat_tg, in_l, tg_l, blank=CTC_BLANK_ID, zero_infinity=True,
                    )
                    # Mask valid frames in BF16 first before FP32 chunked KL (avoids ~736 MB FP32 [B,T,V] copy).
                    T_c = min(s_ctc_sel_raw.size(1), t_ctc_sel_raw.size(1))
                    f_mask_b = torch.arange(T_c, device=device)[None, :] < in_l[:, None]
                    s_ctc_v = s_ctc_sel_raw[:, :T_c][f_mask_b]
                    t_ctc_v = t_ctc_sel_raw[:, :T_c][f_mask_b]
                    n_f = max(1, s_ctc_v.size(0))
                    ctc_kl_sum = s_ctc_v.new_zeros((), dtype=torch.float32)
                    for fi in range(0, s_ctc_v.size(0), 1024):
                        sc = s_ctc_v[fi : fi + 1024].float()
                        tc = t_ctc_v[fi : fi + 1024].float()
                        with torch.no_grad():
                            tp = F.softmax(tc / T_dist, dim=-1)
                            tlp = F.log_softmax(tc / T_dist, dim=-1)
                        slp = F.log_softmax(sc / T_dist, dim=-1)
                        ctc_kl_sum = ctc_kl_sum + (tp * (tlp - slp)).sum()
                    ctc_kl = (ctc_kl_sum / float(n_f)) * (T_dist ** 2)
                    ctc_parts.append(0.5 * hard_ctc + 0.5 * ctc_kl)
                if sil_ctc_idx:
                    sil_nll_list = []
                    for si in sil_ctc_idx:
                        l2 = int(v_lens_cpu[si]) * 2
                        lp_s = F.log_softmax(s_ctc[si, :l2, :].float(), dim=-1)
                        sil_nll_list.append(-lp_s[:, CTC_BLANK_ID].mean())
                    ctc_parts.append(torch.stack(sil_nll_list).mean())
                if ctc_parts:
                    ctc_total = sum(ctc_parts) / float(len(ctc_parts))

            loss_micro = (
                args.alpha_kl * speech_kl
                + (1.0 - args.alpha_kl) * ce
                + args.ctc_weight * ctc_total
                + args.denoise_weight * denoise_loss
            ) / float(args.grad_accum)
            loss_micro.backward()
            ce_acc_t.add_(ce.detach().float())
            kl_acc_t.add_(speech_kl.detach().float())
            ctc_acc_t.add_(ctc_total.detach().float())
            denoise_acc_t.add_(denoise_loss.detach().float())

        t_params = [p for p in student.parameters() if p.requires_grad]
        if enc_unfrozen:
            t_params += [p for p in s_encoder.parameters() if p.requires_grad]
        if denoise_projs is not None:
            t_params += list(denoise_projs.parameters())
        torch.nn.utils.clip_grad_norm_(t_params, 1.0)
        opt_adapter.step()
        if opt_encoder is not None and enc_unfrozen:
            opt_encoder.step()
        if opt_denoise is not None:
            opt_denoise.step()

        inv_ga = 1.0 / float(args.grad_accum)
        ce_acc = float(ce_acc_t.item()) * inv_ga
        kl_acc = float(kl_acc_t.item()) * inv_ga
        ctc_acc = float(ctc_acc_t.item()) * inv_ga
        denoise_acc = float(denoise_acc_t.item()) * inv_ga

        train_ema = sft_tracker.update_train_loss(ce_acc)
        last_sft_metrics = {
            "ce": round(ce_acc, 4),
            "speech_kl": round(kl_acc, 4),
            "ctc_distill": round(ctc_acc, 4),
            "denoise": round(denoise_acc, 4),
            "train_ce_ema": round(train_ema, 4),
            "enc_unfrozen": float(enc_unfrozen),
        }
        if args.smoke or step % 50 == 0 or step == args.sft_steps:
            print(
                f"[stage4b:{tier}:distill] step={step}/{args.sft_steps} ce={ce_acc:.4f} kl={kl_acc:.4f} "
                f"ctc={ctc_acc:.4f} denoise={denoise_acc:.4f} enc_ft={int(enc_unfrozen)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.sft_eval_every == 0 or step == args.sft_steps:
            ev = evaluate_speech_validation(
                student, s_encoder, mel_ext, tok, val_items, device=device, amp_dtype=amp_dtype,
                max_ar_decode=4 if args.smoke else 200,
                max_new_tokens=10 if args.smoke else 128,
                encoder_causal=enc_causal,
            )
            st = sft_tracker.record_eval(step, ev["val_ce"], val_ce_for_gap=ev["val_ce"], metrics=ev, tag=f"stage4b-{tier}-sft")
            last_sft_metrics.update(ev)
            last_sft_metrics["train_val_gap"] = st["train_val_gap"]
            print(
                f"[stage4b:{tier}-eval] step={step} val_ce={ev['val_ce']:.4f} (best={st['best_val']:.4f}@{st['best_step']}) "
                f"val_ctc={ev['val_ctc']:.4f} val_mer={ev['val_mer']:.2f}% val_mer_5db={ev['val_mer_noisy_5db']:.2f}% "
                f"sil_halluc={ev['val_sil_halluc_pct']:.2f}% yue_leak={ev['val_yue_leak_pct']:.2f}% "
                f"gap={st['train_val_gap']:+.4f} buckets={ev.get('val_mer_buckets', {})}",
                flush=True,
            )
            if st["is_best"]:
                atomic_save_checkpoint(
                    out_dir / f"stage4b_{tier}_sft_best.pt",
                    _ckpt_payload("sft", step, last_sft_metrics, sft_tracker),
                    drive_dir=drive_dir,
                    tag=f"stage4b-{tier}-best",
                    async_save=True,
                )
            if st["should_stop"]:
                break

        if step % args.save_every == 0 or step == args.sft_steps:
            atomic_save_checkpoint(
                out_dir / f"stage4b_{tier}_latest.pt",
                _ckpt_payload("sft", step, last_sft_metrics, sft_tracker, include_sft_opt=True),
                drive_dir=drive_dir,
                tag=f"stage4b-{tier}",
                async_save=True,
            )

    # Discard temporary encoder denoising projections (never exported into .syasr!)
    denoise_projs = None
    opt_denoise = None
    flush_async_saves()

    best_sft_4b = resolve_existing_checkpoint(
        [out_dir / f"stage4b_{tier}_sft_best.pt", (drive_dir / f"stage4b_{tier}_sft_best.pt") if drive_dir else ""]
    )
    sft_best_metrics: dict[str, Any] = dict(last_sft_metrics)
    if best_sft_4b is not None:
        b_sft = torch.load(best_sft_4b, map_location="cpu", weights_only=False)
        if b_sft.get("metrics"):
            sft_best_metrics = dict(b_sft["metrics"])
        if opd_start_step == 0 and grpo_start_step == 0:
            student.load_state_dict(b_sft["model_state_dict"], strict=True)
            s_encoder.load_state_dict(b_sft["encoder_state_dict"], strict=True)
            ensure_fp32_critical_params(student)
            student.freeze_base_and_packs(trainable_packs=(), train_speech=True)
        del b_sft

    drift_mid = _assert_zero_typing_drift(student, probe_typing, ref_typing_cmn_en, ref_typing_all, f"after_stage4b_{tier}_distill")

    # =========================================================================
    # PHASE 4B-2: Hybrid On-Policy Distillation (50% On-Policy T=0.7 + 50% GT,
    #             0.5*RevKL + 0.5*FwdKL against frozen Flagship v10-L Teacher)
    # =========================================================================
    last_opd_metrics: dict[str, Any] = dict(sft_best_metrics)
    drift_after_opd = drift_mid
    best_opd_4b: Path | None = None
    opd_accepted = False
    if args.opd_steps > 0:
        set_encoder_trainable(s_encoder, trainable=False)
        s_encoder.eval()
        opt_opd = PartitionedMuonAdamW(
            student,
            muon_lr=args.muon_lr * args.opd_lr_scale,
            adamw_lr=args.adamw_lr * args.opd_lr_scale,
            weight_decay=args.weight_decay,
        )
        if resumed_opd_blob is not None:
            if opt_opd.muon is not None and resumed_opd_blob.get("opt_opd_muon") is not None:
                opt_opd.muon.load_state_dict(resumed_opd_blob["opt_opd_muon"])
            if opt_opd.adamw is not None and resumed_opd_blob.get("opt_opd_adamw") is not None:
                opt_opd.adamw.load_state_dict(resumed_opd_blob["opt_opd_adamw"])

        aug_strength_ref[0] = 0.50
        real_only_ref[0] = True
        sft_base_guard = (
            float(sft_best_metrics.get("val_mer", 100.0))
            + 5.0 * float(sft_best_metrics.get("val_sil_halluc_pct", 0.0))
            + 5.0 * float(sft_best_metrics.get("val_yue_leak_pct", 0.0))
        )
        opd_improved_over_sft = bool(opd_tracker.best_step > 0 and opd_tracker.best_val < sft_base_guard)
        T_opd = float(args.opd_kl_temp)
        t_opd0 = time.time()

        for step in range(opd_start_step + 1, args.opd_steps + 1):
            lr_scale = cosine_warmup_lr_scale(
                step, args.opd_steps, warmup_steps=max(1, args.opd_steps // 20), min_scale=0.10
            )
            opt_opd.set_lr_scale(lr_scale, args.muon_lr * args.opd_lr_scale, args.adamw_lr * args.opd_lr_scale)
            opt_opd.zero_grad()

            hkl_acc_t = torch.zeros((), device=device, dtype=torch.float32)
            fkl_acc_t = torch.zeros((), device=device, dtype=torch.float32)
            rkl_acc_t = torch.zeros((), device=device, dtype=torch.float32)
            on_cnt = off_cnt = 0
            use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)

            for _ in range(args.grad_accum):
                batch = next(batch_stream)
                wavs = [b["wav"] for b in batch]
                prefs = [build_speech_prefix_ids(tok, hotwords_ctx=b["ctx"]) for b in batch]
                tgts = [b["ids"] for b in batch]
                langs = [b["lang"] for b in batch]
                sil_flags = [b["is_silence"] for b in batch]
                dom_rpb = router_prior_for_lang(max(set(langs), key=langs.count))

                v_lens_cpu = mel_ext.compute_post_cnn_lens_cpu(wavs)
                mel_p, v_lens = mel_ext.batch_wavs_to_mels(wavs, dtype=amp_dtype)
                if enc_causal:
                    w_tok_opd = 104
                else:
                    r_w = random.random()
                    w_tok_opd = 104 if r_w < 0.50 else (52 if r_w < 0.70 else 26)

                # 1) Frozen encoders + no-grad 50% student on-policy rollouts (T=0.7)
                student.eval()
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    with torch.no_grad():
                        s_taps = extract_encoder_taps(
                            s_encoder, mel_p, v_lens, student.cfg.audio_fusion_layers, causal=enc_causal, window_tokens=w_tok_opd
                        )
                        s_taps = [t.detach() for t in s_taps]
                        if (not t_enc_causal) and any((not sf) and ("clean_wav" in b) for sf, b in zip(sil_flags, batch)):
                            t_wavs = [
                                b["clean_wav"] if ((not sf) and ("clean_wav" in b)) else w
                                for sf, b, w in zip(sil_flags, batch, wavs)
                            ]
                            t_vlens_cpu = mel_ext.compute_post_cnn_lens_cpu(t_wavs)
                            t_mel_p, t_vlens = mel_ext.batch_wavs_to_mels(t_wavs, dtype=amp_dtype)
                        else:
                            t_mel_p, t_vlens, t_vlens_cpu = mel_p, v_lens, v_lens_cpu
                        t_taps = extract_encoder_taps(
                            t_encoder, t_mel_p, t_vlens, teacher.cfg.audio_fusion_layers, causal=t_enc_causal, window_tokens=104
                        )
                        t_aud, _ = teacher.speech_adapter(t_taps, teacher.embed_tokens.weight, compute_aux_ctc=False)

                        # 50% on-policy student rollouts / 50% off-policy GT
                        on_indices = [i for i in range(len(batch)) if (i + step) % 2 == 0]
                        on_set = set(on_indices)
                        on_cnt += len(on_indices)
                        off_cnt += len(batch) - len(on_indices)

                        rollout_map: dict[int, tuple[list[int], bool]] = {}
                        if on_indices:
                            s_aud_ng, _ = student.speech_adapter(s_taps, student.embed_tokens.weight, compute_aux_ctc=False)
                            ae_on = [s_aud_ng[i, : int(v_lens_cpu[i]), :] for i in on_indices]
                            pref_on = [prefs[i] for i in on_indices]
                            rollouts = sample_rollouts_opd_batch(
                                student,
                                ae_on,
                                pref_on,
                                max_new_tokens=args.opd_max_new_tokens,
                                temperature=args.opd_temp,
                                top_p=0.95,
                                router_prior_bias=dom_rpb,
                            )
                            for idx_b, ro in zip(on_indices, rollouts):
                                rollout_map[idx_b] = ro

                student.train()
                opd_tgts: list[list[int]] = []
                mask_trailing_eos: list[bool] = []
                for i in range(len(batch)):
                    if i in on_set:
                        ro_toks, reached_eos = rollout_map[i]
                        opd_tgts.append(ro_toks)
                        mask_trailing_eos.append((not reached_eos) and (len(ro_toks) > 0))
                    else:
                        opd_tgts.append(tgts[i])
                        mask_trailing_eos.append(False)

                # 2) Differentiable student forward vs frozen v10-L teacher forward on identical sequences
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    with torch.no_grad():
                        t_emb, t_amask, t_eids, t_rmask, _ = assemble_multimodal_sft_batch(
                            teacher, t_aud, t_vlens, prefs, opd_tgts, device=device, amp_dtype=amp_dtype, valid_lens_cpu=t_vlens_cpu
                        )
                        t_out = teacher(
                            inputs_embeds=t_emb,
                            token_ids_for_engram=t_eids,
                            boundary_reset_mask=t_rmask,
                            audio_frame_mask=t_amask,
                            router_prior_bias=dom_rpb,
                            return_logits=False,
                            asr_mode=True,
                        )
                        t_hidden = t_out["hidden"].detach()

                    s_aud, _ = student.speech_adapter(s_taps, student.embed_tokens.weight, compute_aux_ctc=False)
                    s_emb, s_amask, s_eids, s_rmask, s_ce_tgt = assemble_multimodal_sft_batch(
                        student, s_aud, v_lens, prefs, opd_tgts, device=device, amp_dtype=amp_dtype, valid_lens_cpu=v_lens_cpu
                    )
                    max_seq_s = student.cfg.max_seq_len
                    max_aud_s = s_aud.size(1)
                    for i, should_mask in enumerate(mask_trailing_eos):
                        if should_mask:
                            p_len = len(prefs[i])
                            t_a_i = min(int(v_lens_cpu[i]), max_aud_s, max(1, max_seq_s - p_len - 2))
                            max_tgt_i = max(0, max_seq_s - p_len - t_a_i - 2)
                            tgt_eff = min(len(opd_tgts[i]), max_tgt_i)
                            if tgt_eff > 0:
                                s_ce_tgt[i, p_len + t_a_i + tgt_eff] = -100

                    s_out = student(
                        inputs_embeds=s_emb,
                        token_ids_for_engram=s_eids,
                        boundary_reset_mask=s_rmask,
                        audio_frame_mask=s_amask,
                        router_prior_bias=dom_rpb,
                        return_logits=False,
                        asr_mode=True,
                    )
                    s_hidden = s_out["hidden"]

                # 3) Chunked Hybrid KL: 0.5 * RevKL(p_S || p_T) + 0.5 * FwdKL(p_T || p_S)
                min_t = min(s_hidden.size(1), t_hidden.size(1))
                v_pos = s_ce_tgt[:, :min_t] != -100
                if bool(v_pos.any()):
                    s_h_v = s_hidden[:, :min_t][v_pos]
                    t_h_v = t_hidden[:, :min_t][v_pos]
                    n_valid = s_h_v.size(0)
                    fwd_sum = s_h_v.new_zeros((), dtype=torch.float32)
                    rev_sum = s_h_v.new_zeros((), dtype=torch.float32)
                    for c0 in range(0, n_valid, 512):
                        sh_c = s_h_v[c0 : c0 + 512]
                        th_c = t_h_v[c0 : c0 + 512]
                        s_log_c = F.linear(sh_c, student.embed_tokens.weight.to(sh_c.dtype)).float() + student.lm_head_bias.float()
                        with torch.no_grad():
                            t_log_c = F.linear(th_c, teacher.embed_tokens.weight.to(th_c.dtype)).float() + teacher.lm_head_bias.float()
                            t_lp_c = F.log_softmax(t_log_c / T_opd, dim=-1)
                            t_p_c = t_lp_c.exp()
                        s_lp_c = F.log_softmax(s_log_c / T_opd, dim=-1)
                        s_p_c = s_lp_c.exp()
                        fwd_sum = fwd_sum + (t_p_c * (t_lp_c - s_lp_c)).sum()
                        rev_sum = rev_sum + (s_p_c * (s_lp_c - t_lp_c)).sum()
                    fwd_kl = (fwd_sum / float(n_valid)) * (T_opd ** 2)
                    rev_kl = (rev_sum / float(n_valid)) * (T_opd ** 2)
                    hybrid_kl = 0.5 * rev_kl + 0.5 * fwd_kl
                else:
                    zero_a = (s_hidden.sum() * 0.0).float()
                    fwd_kl = zero_a
                    rev_kl = zero_a
                    hybrid_kl = zero_a

                (hybrid_kl / float(args.grad_accum)).backward()
                hkl_acc_t.add_(hybrid_kl.detach().float())
                fkl_acc_t.add_(fwd_kl.detach().float())
                rkl_acc_t.add_(rev_kl.detach().float())

            torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
            opt_opd.step()

            inv_ga = 1.0 / float(args.grad_accum)
            hkl_acc = float(hkl_acc_t.item()) * inv_ga
            fkl_acc = float(fkl_acc_t.item()) * inv_ga
            rkl_acc = float(rkl_acc_t.item()) * inv_ga

            last_opd_metrics = {
                "opd_hybrid_kl": round(hkl_acc, 4),
                "opd_fwd_kl": round(fkl_acc, 4),
                "opd_rev_kl": round(rkl_acc, 4),
                "opd_on_items": on_cnt,
                "opd_off_items": off_cnt,
            }
            if args.smoke or step % 25 == 0 or step == args.opd_steps:
                print(
                    f"[stage4b:{tier}:opd] step={step}/{args.opd_steps} hkl={hkl_acc:.4f} "
                    f"(fwd={fkl_acc:.4f}, rev={rkl_acc:.4f}) on/off={on_cnt}/{off_cnt} ({time.time()-t_opd0:.1f}s)",
                    flush=True,
                )

            if step % args.opd_eval_every == 0 or step == args.opd_steps:
                ev = evaluate_speech_validation(
                    student, s_encoder, mel_ext, tok, val_items, device=device, amp_dtype=amp_dtype,
                    max_ar_decode=4 if args.smoke else 200,
                    max_new_tokens=10 if args.smoke else 128,
                    encoder_causal=enc_causal,
                )
                guard = ev["val_mer"] + 5.0 * ev["val_sil_halluc_pct"] + 5.0 * ev["val_yue_leak_pct"]
                st = opd_tracker.record_eval(step, guard, val_ce_for_gap=ev["val_ce"], metrics=ev, tag=f"stage4b-{tier}-opd")
                last_opd_metrics.update(ev)
                last_opd_metrics["val_guard_score"] = round(guard, 3)
                if guard < sft_base_guard:
                    opd_improved_over_sft = True
                print(
                    f"[stage4b:{tier}:opd-eval] step={step} val_ce={ev['val_ce']:.4f} val_mer={ev['val_mer']:.2f}% "
                    f"val_mer_5db={ev['val_mer_noisy_5db']:.2f}% sil_halluc={ev['val_sil_halluc_pct']:.2f}% "
                    f"yue_leak={ev['val_yue_leak_pct']:.2f}% guard={guard:.2f} (sft_base={sft_base_guard:.2f}, best={st['best_val']:.2f}@{st['best_step']})",
                    flush=True,
                )
                if st["is_best"]:
                    atomic_save_checkpoint(
                        out_dir / f"stage4b_{tier}_opd_best.pt",
                        _ckpt_payload("opd", step, last_opd_metrics, opd_tracker),
                        drive_dir=drive_dir,
                        tag=f"stage4b-{tier}-opd-best",
                        async_save=True,
                    )
                if st["should_stop"]:
                    break

            if step % max(1, args.opd_eval_every * 2) == 0 or step == args.opd_steps:
                atomic_save_checkpoint(
                    out_dir / f"stage4b_{tier}_opd_latest.pt",
                    _ckpt_payload("opd", step, last_opd_metrics, opd_tracker, opt_opd_ref=opt_opd),
                    drive_dir=drive_dir,
                    tag=f"stage4b-{tier}-opd",
                    async_save=True,
                )

        flush_async_saves()
        best_opd_4b = resolve_existing_checkpoint(
            [out_dir / f"stage4b_{tier}_opd_best.pt", (drive_dir / f"stage4b_{tier}_opd_best.pt") if drive_dir else ""]
        )
        if grpo_start_step > 0 and best_opd_4b is not None:
            # When resuming mid-GRPO, determine whether OPD beat SFT from persisted OPD best checkpoint.
            b_opd_meta = torch.load(best_opd_4b, map_location="cpu", weights_only=False)
            opd_best_g = float((b_opd_meta.get("metrics") or {}).get("val_guard_score", float("inf")))
            opd_accepted = opd_best_g < sft_base_guard
            del b_opd_meta
        elif (opd_improved_over_sft or args.smoke) and best_opd_4b is not None:
            opd_accepted = True
            b_opd = torch.load(best_opd_4b, map_location="cpu", weights_only=False)
            student.load_state_dict(b_opd["model_state_dict"], strict=True)
            s_encoder.load_state_dict(b_opd["encoder_state_dict"], strict=True)
            if b_opd.get("metrics"):
                last_opd_metrics = dict(b_opd["metrics"])
            ensure_fp32_critical_params(student)
            student.freeze_base_and_packs(trainable_packs=(), train_speech=True)
            del b_opd
        elif grpo_start_step == 0:
            # OPD did not beat SFT baseline -> roll back student/encoder & metrics to SFT best!
            if best_sft_4b is not None:
                b_sft = torch.load(best_sft_4b, map_location="cpu", weights_only=False)
                student.load_state_dict(b_sft["model_state_dict"], strict=True)
                s_encoder.load_state_dict(b_sft["encoder_state_dict"], strict=True)
                ensure_fp32_critical_params(student)
                student.freeze_base_and_packs(trainable_packs=(), train_speech=True)
                del b_sft
            last_opd_metrics = dict(sft_best_metrics)
            print(
                f"[stage4b:{tier}:opd] OPD did not beat SFT baseline (best={opd_tracker.best_val:.2f} vs "
                f"sft_base={sft_base_guard:.2f}) -> rolled back to SFT best!",
                flush=True,
            )

        drift_after_opd = _assert_zero_typing_drift(
            student, probe_typing, ref_typing_cmn_en, ref_typing_all, f"after_stage4b_{tier}_opd"
        )
    else:
        print(f"[stage4b:{tier}] Skipping Phase 4B-2 Hybrid OPD (--opd-steps=0).", flush=True)

    # Free frozen teacher weights before optional Phase 4B-3 GRPO
    del teacher, t_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    last_grpo_metrics: dict[str, Any] = dict(last_opd_metrics)
    if args.grpo_steps > 0:
        # =====================================================================
        # PHASE 4B-3: Verifiable-MER Dr. GRPO + GSPO + DAPO + Frozen-Ref k3 KL
        # =====================================================================
        set_encoder_trainable(s_encoder, trainable=False)
        s_encoder.eval()
        ref_anchor_path = best_opd_4b if (opd_accepted and best_opd_4b is not None) else best_sft_4b
        if grpo_start_step > 0 and ref_anchor_path is not None:
            cur_grpo_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            b_sft_ref = torch.load(ref_anchor_path, map_location="cpu", weights_only=False)
            student.load_state_dict(b_sft_ref["model_state_dict"], strict=True)
            ref_speech = FrozenSpeechReference(student)
            student.load_state_dict(cur_grpo_sd, strict=True)
            ensure_fp32_critical_params(student)
            student.freeze_base_and_packs(trainable_packs=(), train_speech=True)
            del cur_grpo_sd, b_sft_ref
            print(f"[stage4b:{tier}:grpo] Anchored FrozenSpeechReference to original {ref_anchor_path.name} on resume!", flush=True)
        else:
            ref_speech = FrozenSpeechReference(student)
        opt_grpo = PartitionedMuonAdamW(
            student,
            muon_lr=args.muon_lr * args.grpo_lr_scale,
            adamw_lr=args.adamw_lr * args.grpo_lr_scale,
            weight_decay=args.weight_decay,
        )
        if resumed_grpo_blob is not None:
            if opt_grpo.muon is not None and resumed_grpo_blob.get("opt_grpo_muon") is not None:
                opt_grpo.muon.load_state_dict(resumed_grpo_blob["opt_grpo_muon"])
            if opt_grpo.adamw is not None and resumed_grpo_blob.get("opt_grpo_adamw") is not None:
                opt_grpo.adamw.load_state_dict(resumed_grpo_blob["opt_grpo_adamw"])

        aug_strength_ref[0] = 0.50
        real_only_ref[0] = True  # Always 100% real human speech in Phase 4B-3 GRPO (even on --resume)
        grpo_item_iter = iter_flattened_speech_items(batch_stream)
        for step in range(grpo_start_step + 1, args.grpo_steps + 1):
            lr_scale = cosine_warmup_lr_scale(step, args.grpo_steps, warmup_steps=max(1, args.grpo_steps // 20), min_scale=0.1)
            opt_grpo.set_lr_scale(lr_scale, args.muon_lr * args.grpo_lr_scale, args.adamw_lr * args.grpo_lr_scale)
            opt_grpo.zero_grad()

            forced_sil = None
            if args.smoke and step == args.grpo_steps:
                forced_sil = {
                    "wav": augmenter.generate_silence_negative(np.random.default_rng(step))[:12000],
                    "text": "",
                    "lang": "cmn",
                    "is_silence": True,
                    "ctx": "Redis,Docker",
                }

            step_stats = run_speech_grpo_step(
                student,
                s_encoder,
                ref_speech,
                mel_ext,
                tok,
                grpo_item_iter,
                device=device,
                amp_dtype=amp_dtype,
                num_groups=args.grpo_num_groups,
                max_new_tokens=args.grpo_max_new_tokens,
                batch_items=args.grpo_batch_items,
                beta_kl=args.beta_kl,
                temperature=0.85,
                encoder_causal=enc_causal,
                forced_first_item=forced_sil,
            )
            if args.smoke and step == 1:
                assert float(step_stats["kl_pen"]) < 1e-4, f"Step-1 initial k3 KL vs frozen ref must be ~0, got {step_stats['kl_pen']}"
            torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
            opt_grpo.step()

            last_grpo_metrics = dict(step_stats)
            if args.smoke or step % 20 == 0 or step == args.grpo_steps:
                print(
                    f"[stage4b:{tier}:grpo] step={step}/{args.grpo_steps} grp={step_stats['active_groups']}/{args.grpo_batch_items} "
                    f"(skip0={step_stats['skipped_zero_var']}, sil={step_stats['sil']}) "
                    f"mean_R={step_stats['mean_reward']:.3f} std_R={step_stats['reward_std']:.3f} "
                    f"kl_k3={step_stats['kl_pen']:.5f}",
                    flush=True,
                )

            if step % args.grpo_eval_every == 0 or step == args.grpo_steps:
                ev = evaluate_speech_validation(
                    student, s_encoder, mel_ext, tok, val_items, device=device, amp_dtype=amp_dtype,
                    max_ar_decode=4 if args.smoke else 32,
                    max_new_tokens=10 if args.smoke else 48,
                    encoder_causal=enc_causal,
                )
                guard = ev["val_mer"] + 5.0 * ev["val_sil_halluc_pct"] + 5.0 * ev["val_yue_leak_pct"]
                st = grpo_tracker.record_eval(step, guard, val_ce_for_gap=ev["val_ce"], metrics=ev, tag=f"stage4b-{tier}-grpo")
                last_grpo_metrics.update(ev)
                last_grpo_metrics["val_guard_score"] = round(guard, 3)
                print(
                    f"[stage4b:{tier}:grpo-eval] step={step} val_ce={ev['val_ce']:.4f} val_mer={ev['val_mer']:.2f}% "
                    f"val_mer_5db={ev['val_mer_noisy_5db']:.2f}% sil_halluc={ev['val_sil_halluc_pct']:.2f}% "
                    f"yue_leak={ev['val_yue_leak_pct']:.2f}% guard={guard:.2f} (best={st['best_val']:.2f}@{st['best_step']})",
                    flush=True,
                )
                if st["is_best"]:
                    atomic_save_checkpoint(
                        out_dir / f"stage4b_{tier}_best.pt",
                        _ckpt_payload("grpo", step, last_grpo_metrics, grpo_tracker),
                        drive_dir=drive_dir,
                        tag=f"stage4b-{tier}-best",
                        async_save=True,
                    )
                if st["should_stop"]:
                    break

            if step % max(1, args.grpo_eval_every * 2) == 0 or step == args.grpo_steps:
                atomic_save_checkpoint(
                    out_dir / f"stage4b_{tier}_grpo_latest.pt",
                    _ckpt_payload("grpo", step, last_grpo_metrics, grpo_tracker, opt_grpo_ref=opt_grpo),
                    drive_dir=drive_dir,
                    tag=f"stage4b-{tier}-grpo",
                    async_save=True,
                )

        flush_async_saves()
        best_4b_g = resolve_existing_checkpoint(
            [out_dir / f"stage4b_{tier}_best.pt", (drive_dir / f"stage4b_{tier}_best.pt") if drive_dir else ""]
        )
        if best_4b_g is not None:
            b_g = torch.load(best_4b_g, map_location="cpu", weights_only=False)
            student.load_state_dict(b_g["model_state_dict"], strict=True)
            s_encoder.load_state_dict(b_g["encoder_state_dict"], strict=True)
    else:
        print(f"[stage4b:{tier}] Skipping Phase 4B-3 GRPO (--grpo-steps=0); using best OPD/SFT distillation checkpoint.", flush=True)

    flush_async_saves()
    drift_final = _assert_zero_typing_drift(student, probe_typing, ref_typing_cmn_en, ref_typing_all, f"after_stage4b_{tier}_grpo")
    final_step = args.grpo_steps if args.grpo_steps > 0 else (args.opd_steps if opd_accepted else args.sft_steps)
    final_trk = grpo_tracker if args.grpo_steps > 0 else (opd_tracker if opd_accepted else sft_tracker)
    atomic_save_checkpoint(
        out_dir / f"stage4b_{tier}_final.pt",
        _ckpt_payload("final", final_step, last_grpo_metrics, final_trk),
        drive_dir=drive_dir,
        tag=f"stage4b-{tier}-final",
    )
    if corpus is not None:
        corpus.close()

    if args.smoke:
        assert drift_mid == 0.0 and drift_after_opd == 0.0 and drift_final == 0.0
        assert (out_dir / f"stage4b_{tier}_sft_best.pt").is_file()
        if args.opd_steps > 0:
            assert (out_dir / f"stage4b_{tier}_opd_best.pt").is_file()
        assert (out_dir / f"stage4b_{tier}_best.pt").is_file()
        assert (out_dir / f"stage4b_{tier}_final.pt").is_file()
        print(
            f"[stage4b-smoke:{tier}] PASS! Frozen 4A text + {tier.upper()} CausalAuTEncoder ({args.encoder_window_mode}) + "
            f"Attn/FFN LoRA ({args.attn_lora_rank}/{args.ffn_lora_rank}) + Denoising Distill (w={args.denoise_weight}) + "
            f"Hybrid OPD (steps={args.opd_steps}) + Frozen-Ref KL GRPO verified | typing_drift={drift_final:.6f}!"
        )
    else:
        print(
            f"[stage4b:{tier}] COMPLETE! typing_drift={drift_final:.6f} | saved -> {out_dir / f'stage4b_{tier}_final.pt'}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--phase", choices=("4a", "4b"), default="4a")
    parser.add_argument("--target-tier", choices=("m", "s"), default="s")
    parser.add_argument("--qat-bits", type=int, default=4, choices=(3, 4))
    # Phase 4A paths & knobs
    parser.add_argument("--teacher-ckpt", default="/content/drive/MyDrive/songyan_v10/stage1b/stage1b_final.pt")
    parser.add_argument("--teacher-pack-yue-ckpt", default="/content/drive/MyDrive/songyan_v10/stage2_yue/pack_yue.pt")
    parser.add_argument("--word-py-tsv", default=str(ROOT / "artifacts" / "v10" / "v9_word_py.tsv.gz"))
    parser.add_argument("--jyutping-tsv", default=str(ROOT / "artifacts" / "v10" / "jyutping_lexicon.tsv.gz"))
    parser.add_argument("--everyday-csw-jsonl", default="/content/drive/MyDrive/songyan_v10/stage1b_data/everyday_csw_text.jsonl")
    parser.add_argument("--github-csw-jsonl", default="/content/drive/MyDrive/songyan_v10/stage1b_data/github_csw_text.jsonl")
    parser.add_argument("--hk-open-yue-jsonl", default="/content/drive/MyDrive/songyan_v10/stage2_data/hk_open_yue_text.jsonl")
    parser.add_argument("--total-steps", type=int, default=10000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--distill-temp", type=float, default=2.0)
    parser.add_argument("--alpha-kl", type=float, default=0.7)
    parser.add_argument("--alpha-router", type=float, default=0.2)
    parser.add_argument("--z-weight-bf16", type=float, default=1e-4)
    parser.add_argument("--z-weight-cooldown", type=float, default=5e-4)
    # Phase 4B paths & knobs
    parser.add_argument("--student-4a-ckpt", default="")
    parser.add_argument("--teacher-stage3-ckpt", default="/content/drive/MyDrive/songyan_v10/stage3_speech/stage3_final.pt")
    parser.add_argument("--student-encoder-ckpt", default="auto")
    parser.add_argument("--data-dir", default="/content/stage3_data")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--encoder-warmup-freeze-steps", type=int, default=300)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.08)
    parser.add_argument("--attn-lora-rank", type=int, default=16, help="ASR-only Decoder Attention LoRA rank (0=off, 16=Arm B)")
    parser.add_argument("--attn-lora-alpha", type=float, default=32.0, help="Attn LoRA alpha (defaults to 2*rank when 0)")
    parser.add_argument("--ffn-lora-rank", type=int, default=0, help="ASR-only text-position shared_ffn LoRA rank (0=off, 16=Diag-6B)")
    parser.add_argument("--ffn-lora-alpha", type=float, default=0.0, help="FFN LoRA alpha (defaults to 2*rank when 0)")
    parser.add_argument("--encoder-window-mode", choices=("causal", "dynamic"), default="causal", help="'causal' or 'dynamic' chunked-bidir W in {26,52,104} (eval W=104)")
    parser.add_argument("--spec-augment", action="store_true", help="Apply length-capped Mel SpecAugment on student speech batches (skipped on silence)")
    parser.add_argument("--exclude-sources", type=str, default="", help="Comma-separated case-insensitive source substrings to exclude")
    parser.add_argument("--csw-boost", type=float, default=1.0, help="Sampling multiplier for real CSW sources (e.g. 2.5)")
    parser.add_argument("--denoise-weight", type=float, default=0.25, help="Teacher Encoder Clean-Feature Denoising Distillation weight (0=off, upper layers 0.15/0.30/0.55)")
    parser.add_argument("--aug-strength", type=float, default=0.70, help="Base speech augmentation probability")
    parser.add_argument("--sft-steps", type=int, default=8000)
    parser.add_argument("--opd-steps", type=int, default=0, help="Phase 4B-2 Hybrid On-Policy Distillation steps (0=off, 50%% T=0.7 rollouts + 50%% GT, 0.5*RevKL+0.5*FwdKL)")
    parser.add_argument("--opd-temp", type=float, default=0.7, help="On-policy student rollout sampling temperature")
    parser.add_argument("--opd-kl-temp", type=float, default=1.0, help="Hybrid KL temperature for Phase 4B-2 OPD")
    parser.add_argument("--opd-lr-scale", type=float, default=0.25, help="LR multiplier for Phase 4B-2 OPD")
    parser.add_argument("--opd-max-new-tokens", type=int, default=48)
    parser.add_argument("--opd-eval-every", type=int, default=200)
    parser.add_argument("--grpo-steps", type=int, default=0)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--silence-prob", type=float, default=0.12)
    parser.add_argument("--hotword-pos-prob", type=float, default=0.18)
    parser.add_argument("--hotword-neg-prob", type=float, default=0.17)
    parser.add_argument("--clean-anneal-frac", type=float, default=0.15)
    parser.add_argument("--max-audio-sec", type=float, default=28.0)
    parser.add_argument("--long-concat-prob", type=float, default=0.20)
    parser.add_argument("--grpo-lr-scale", type=float, default=0.15)
    parser.add_argument("--grpo-num-groups", type=int, default=4)
    parser.add_argument("--grpo-batch-items", type=int, default=4, help="Informative utterances accumulated per GRPO optimizer step")
    parser.add_argument("--grpo-max-new-tokens", type=int, default=48)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--sft-eval-every", type=int, default=500)
    parser.add_argument("--grpo-eval-every", type=int, default=100)
    # Shared knobs
    parser.add_argument("--batch-size", type=int, default=None, help="Defaults to 16 for Phase 4A, 8 for Phase 4B speech")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--muon-lr", type=float, default=1e-3)
    parser.add_argument("--adamw-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--drive-dir", default="")
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 16 if args.phase == "4a" else 8

    if torch.cuda.is_available() and not args.smoke:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")
    isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    assert tok.vocab_size == VOCAB_SIZE

    if args.phase == "4a":
        run_phase_4a(args, tok, isolator)
    else:
        run_phase_4b(args, tok, isolator)


if __name__ == "__main__":
    main()
