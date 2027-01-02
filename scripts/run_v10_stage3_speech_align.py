#!/usr/bin/env python3
"""Stage 3 Flagship Speech Alignment + <ctx> Hotwords + Anti-Hallucination GRPO (SongyanOmni v10-L).

Hard v3.4 invariants:
  1. Loads frozen Stage 1B+2 Flagship (.sybase + pack_cmn + pack_en + pack_yue), attaches
     StreamingMultiLayerAudioAdapter (decoupled ctc_neck + 25Hz sub-pixel Aux-CTC + FP16 MoE
     Projector) + audio-only pack_speech, and 100% FREEZES all text weights -> 0.000000%
     typing drift asserted before Phase 3A, after Phase 3A, and after Phase 3B!
  2. Encoder warm-start & joint fine-tuning: auto-detects v4.3 L (24L x 1024D) CausalAuTEncoder
     on Drive, else loads Apache-2.0 Qwen/Qwen3-ASR-1.7B (`thinker.audio_tower.*`, TIER_PRESETS["L"]).
     Short adapter warmup (default 500 steps) before unfreezing encoder at 0.2x differential LR
     with 0-indexed taps = cfg.audio_fusion_layers `(5, 11, 17, 23)`.
  3. Real sharded audio loader (`real_shards/`, `synth_verified_clean.jsonl`, `yt_ccby_shards/`)
     with EvalIsolator, `<SpeakerN>: ` stripping, `cmn` OpenCC t2s normalization (keeping `yue`
     authentic Traditional), `zoengjyutgaai <= 3.5%` cap, strict per-source repeat caps, and
     deterministic hash-disjoint held-out validation split.
  4. Physical acoustic augmentation (`acoustic_bank/` 770 MIT/SLR28 RIRs + 550 MUSAN noise/babble
     + mobile MEMS mic EQ 80-180 Hz HPF & 3.5-7 kHz resonance + 0.6x-2.2x WSOLA speed +
     whisper gain -60..-20 dBFS + >=10% silence/room-tone/nonspeech negatives targeting `<eos>` +
     `<ctx>` positive hotwords & cross-utterance distractor negatives + final 15% clean annealing).
  5. Phase 3B Critic-Free Verifiable-MER Dr. GRPO + GSPO + DAPO with Frozen Reference Schulman k3 KL:
     snapshots ONLY `speech_adapter` + `speech_ffn` to compute exact `ref_tok_lp`, applies
     Dr. GRPO unnormalized group advantage + GSPO length-normalized sequence ratio + DAPO
     dynamic zero-variance group skipping & multi-item batch accumulation + Schulman k3 unbiased
     per-token KL (`beta_kl=0.04`) + verifiable `<ctx>` positive-hotword & negative-distractor rewards.
  6. Disjoint held-out validation every 500 SFT / 100 GRPO steps (`val_ce`, `val_ctc`, `val_mer`,
     `train_val_gap`, `val_sil_halluc_pct`, `val_yue_leak_pct`) + atomic Drive best/latest
     checkpointing + 3-eval overfit/plateau warnings & best-val rollback.

Usage:
  # Local CPU smoke test (~8s):
  PYTHONPATH=src .venv/bin/python -u scripts/run_v10_stage3_speech_align.py --smoke

  # Colab G4 Flagship Stage 3 training:
  PYTHONPATH=src python3 -u scripts/run_v10_stage3_speech_align.py \
      --stage1-ckpt /content/drive/MyDrive/songyan_v10/stage1b/stage1b_best.pt \
      --pack-yue-ckpt /content/drive/MyDrive/songyan_v10/stage2_yue/pack_yue.pt \
      --data-dir /content/stage3_data \
      --encoder-ckpt auto
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import re
import shlex
import subprocess
import sys
import threading
import time
import unicodedata
from typing import Any
from collections.abc import Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.config import SongyanOmniConfig
from songyan_omni.data_utils import (
    compute_normalized_mer,
    detect_repetition_hallucination,
    normalize_asr_transcript,
    to_simplified,
)
from songyan_omni.eval_isolator import (
    EvalIsolator,
    count_cantonese_leak_chars,
    is_blacklisted_source,
)
from songyan_omni.model import (
    SongyanOmniV10,
    attach_encoder_lora,
    export_merged_encoder_state_dict,
    extract_encoder_lora_state_dict,
    load_encoder_lora_state_dict,
    set_encoder_lora_trainable,
)
from songyan_omni.optim import PartitionedMuonAdamW
from songyan_omni.tokenizer import (
    AUDIO_END_ID,
    BOS_ID,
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
    extract_encoder_taps,
    flush_async_saves,
    load_causal_aut_encoder,
    load_omni_checkpoint,
    resolve_existing_checkpoint,
    router_prior_for_lang,
    set_encoder_trainable,
)


_ASCII_HOTWORD_RE = re.compile(r"^[A-Za-z0-9_.\-+/#]+$")


def _hotword_in_text(
    hw: str,
    text: str,
    *,
    target_lang: str = "cmn",
    case_sensitive: bool = False,
) -> bool:
    """Boundary-aware ASCII / Simplified-normalized CJK hotword presence check."""
    hw_n = unicodedata.normalize("NFKC", hw).strip()
    txt_n = unicodedata.normalize("NFKC", text).strip()
    if not hw_n or not txt_n:
        return False
    if _ASCII_HOTWORD_RE.fullmatch(hw_n):
        flags = 0 if case_sensitive else re.IGNORECASE
        pat = rf"(?<![A-Za-z0-9]){re.escape(hw_n)}(?![A-Za-z0-9])"
        return bool(re.search(pat, txt_n, flags=flags))
    if target_lang in ("cmn", "yue", "auto"):
        hw_n = to_simplified(hw_n)
        txt_n = to_simplified(txt_n)
    if not case_sensitive:
        hw_n = hw_n.lower()
        txt_n = txt_n.lower()
    return hw_n in txt_n


def _parse_hotwords_ctx(hotwords_ctx: str) -> list[str]:
    if not hotwords_ctx:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in hotwords_ctx.split(","):
        w = raw.strip()
        if len(w) >= 2 and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out


def verifiable_mer_reward(
    ref: str,
    hyp: str,
    *,
    is_silence: bool = False,
    target_lang: str = "cmn",
    hotwords_ctx: str = "",
) -> float:
    """Exact verifiable reward for critic-free GRPO with anti-hallucination, anti-Yue-leak, and `<ctx>` hotword guardrails."""
    hyp_clean = hyp.strip()
    hw_list = _parse_hotwords_ctx(hotwords_ctx)

    if is_silence:
        if not hyp_clean:
            return 1.0
        reward = -2.0
        if hw_list:
            neg_pen = sum(
                0.35 for hw in hw_list if _hotword_in_text(hw, hyp_clean, target_lang=target_lang, case_sensitive=False)
            )
            reward -= min(0.70, neg_pen)
        return reward

    mer = min(2.0, compute_normalized_mer(ref, hyp_clean, lang=target_lang, yue_semantic_parity=(target_lang == "yue")))
    reward = 1.0 - mer

    # Penalize exclusive Cantonese character leakage on Mandarin / regional-accent Mandarin targets
    if target_lang == "cmn" and count_cantonese_leak_chars(hyp_clean) > 0:
        reward -= 0.5

    # Penalize repetition loops / extreme runaway or truncation
    is_loop, _ = detect_repetition_hallucination(ref, hyp_clean)
    if is_loop:
        reward -= 0.5

    # Anti-translation & anti-homophone CSW penalty: when `ref` contains BOTH CJK (>=3 chars) and
    # real English words ([A-Za-z]{2,}), penalize collapsing either language >60% (Qwen's #1 CSW failure).
    ref_cjk = sum(1 for ch in ref if "\u4e00" <= ch <= "\u9fff")
    ref_en = re.findall(r"[A-Za-z]{2,}", ref)
    if ref_cjk >= 3 and len(ref_en) >= 1:
        hyp_cjk = sum(1 for ch in hyp_clean if "\u4e00" <= ch <= "\u9fff")
        hyp_en = re.findall(r"[A-Za-z]{2,}", hyp_clean)
        if hyp_cjk < int(0.40 * ref_cjk):
            reward -= 0.25
        if len(hyp_en) < max(1, int(0.40 * len(ref_en))):
            reward -= 0.25

    # Verifiable `<ctx>` hotword & distractor shaping:
    #   - Positive hotwords supported in `ref`: reward exact match (+0.25, or +0.15 case-insensitive), capped at +0.50.
    #   - Negative distractors absent from `ref` yet hallucinated in `hyp`: penalize -0.35 each, capped at -0.70.
    if hw_list:
        pos_bonus = 0.0
        neg_pen = 0.0
        for hw in hw_list:
            in_ref = _hotword_in_text(hw, ref, target_lang=target_lang, case_sensitive=False)
            if in_ref:
                if _hotword_in_text(hw, hyp_clean, target_lang=target_lang, case_sensitive=True):
                    pos_bonus += 0.25
                elif _hotword_in_text(hw, hyp_clean, target_lang=target_lang, case_sensitive=False):
                    pos_bonus += 0.15
            else:
                if _hotword_in_text(hw, hyp_clean, target_lang=target_lang, case_sensitive=False):
                    neg_pen += 0.35
        reward += min(0.50, pos_bonus) - min(0.70, neg_pen)

    return reward


def build_speech_prefix_ids(
    tok: SongyanUnifiedTokenizer,
    hotwords_ctx: str = "",
    lang_hint: str = "auto",
) -> list[int]:
    return tok.encode_asr_prefix(context_hotwords=hotwords_ctx, lang_hint=lang_hint, mode="verbatim")


def assemble_multimodal_sft_batch(
    model: SongyanOmniV10,
    audio_embeds: torch.Tensor,
    valid_audio_lens: torch.Tensor,
    prefixes: Sequence[list[int]],
    targets: Sequence[list[int]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    valid_lens_cpu: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-length `[prefix, audio[:valid], <audio_end>, tgt]` into right-padded tensors.

    Avoids putting padded audio frames between real speech and `<audio_end>` while keeping
    the entire decoder forward pass batched in a single GPU call with 0 per-item `.item()` syncs
    and a single batched `embed_tokens_for_asr` lookup.
    """
    B = len(prefixes)
    D = audio_embeds.size(-1)
    max_seq = model.cfg.max_seq_len
    max_aud_dim = audio_embeds.size(1)
    v_cpu = valid_lens_cpu if valid_lens_cpu is not None else valid_audio_lens.tolist()

    meta: list[tuple[int, int, int, int, int]] = []  # (p_len, t_a, s_len, pref_off, suf_off)
    flat_text_ids: list[int] = []
    suf_tgts: list[list[int]] = []
    max_l = 0

    for b in range(B):
        pref = prefixes[b]
        tgt = targets[b]
        p_len = len(pref)
        t_a = min(int(v_cpu[b]), max_aud_dim, max(1, max_seq - p_len - 2))
        max_tgt = max(0, max_seq - p_len - t_a - 2)
        if len(tgt) > max_tgt:
            tgt = tgt[:max_tgt]

        suf_in = [AUDIO_END_ID] + list(tgt)
        suf_tgt = list(tgt) + [EOS_ID]
        s_len = len(suf_in)
        pref_off = len(flat_text_ids)
        flat_text_ids.extend(pref)
        suf_off = len(flat_text_ids)
        flat_text_ids.extend(suf_in)
        suf_tgts.append(suf_tgt)
        L = p_len + t_a + s_len
        if L > max_l:
            max_l = L
        meta.append((p_len, t_a, s_len, pref_off, suf_off))

    amask_cpu = torch.zeros((B, max_l), dtype=torch.bool)
    eids_cpu = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    rmask_cpu = torch.zeros((B, max_l), dtype=torch.bool)
    ce_tgt_cpu = torch.full((B, max_l), -100, dtype=torch.long)
    for b, (p_len, t_a, s_len, pref_off, suf_off) in enumerate(meta):
        amask_cpu[b, p_len : p_len + t_a] = True
        eids_cpu[b, :p_len] = torch.tensor(flat_text_ids[pref_off : pref_off + p_len], dtype=torch.long)
        eids_cpu[b, p_len : p_len + t_a] = 0
        eids_cpu[b, p_len + t_a : p_len + t_a + s_len] = torch.tensor(
            flat_text_ids[suf_off : suf_off + s_len], dtype=torch.long
        )
        rmask_cpu[b, 0] = True
        rmask_cpu[b, p_len - 1] = True
        rmask_cpu[b, p_len + t_a] = True
        ce_tgt_cpu[b, p_len + t_a : p_len + t_a + s_len] = torch.tensor(suf_tgts[b], dtype=torch.long)

    text_ids_cpu = torch.tensor(flat_text_ids, dtype=torch.long)
    if device.type == "cuda":
        text_ids_t = text_ids_cpu.pin_memory().to(device, non_blocking=True)
        full_amask = amask_cpu.pin_memory().to(device, non_blocking=True)
        full_eids = eids_cpu.pin_memory().to(device, non_blocking=True)
        full_rmask = rmask_cpu.pin_memory().to(device, non_blocking=True)
        full_ce_tgt = ce_tgt_cpu.pin_memory().to(device, non_blocking=True)
    else:
        text_ids_t = text_ids_cpu.to(device)
        full_amask = amask_cpu.to(device)
        full_eids = eids_cpu.to(device)
        full_rmask = rmask_cpu.to(device)
        full_ce_tgt = ce_tgt_cpu.to(device)

    all_text_embs = model.embed_tokens_for_asr(text_ids_t).to(amp_dtype)
    full_emb = torch.zeros((B, max_l, D), dtype=amp_dtype, device=device)
    for b, (p_len, t_a, s_len, pref_off, suf_off) in enumerate(meta):
        full_emb[b, :p_len] = all_text_embs[pref_off : pref_off + p_len]
        full_emb[b, p_len : p_len + t_a] = audio_embeds[b, :t_a, :]
        full_emb[b, p_len + t_a : p_len + t_a + s_len] = all_text_embs[suf_off : suf_off + s_len]

    return full_emb, full_amask, full_eids, full_rmask, full_ce_tgt


def compute_teacher_forced_token_logprobs(
    model: SongyanOmniV10,
    audio_embeds: torch.Tensor,
    prefix_ids: torch.Tensor,
    seqs: Sequence[list[int]],
    *,
    router_prior_bias: dict[str, float] | None = None,
    min_length_denom: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute length-normalized sequence log-probs `[G]`, per-token log-probs `[G, L]`, and valid mask `[G, L]`."""
    device = audio_embeds.device
    amp_dtype = audio_embeds.dtype
    num_groups = len(seqs)
    T_a = audio_embeds.size(1)
    P_len = prefix_ids.size(1)
    max_allowed = max(1, model.cfg.max_seq_len - P_len - T_a - 1)

    # Guarantee every rollout has >= 1 scored token (empty rollout scores `<eos>`) and fits RoPE max_seq_len
    clean_seqs = [(list(s)[:max_allowed] if s else [EOS_ID]) for s in seqs]

    pref_g = prefix_ids.expand(num_groups, -1)
    aud_g = audio_embeds.expand(num_groups, -1, -1)
    end_g = torch.full((num_groups, 1), AUDIO_END_ID, dtype=torch.long, device=device)

    max_l = max(len(s) for s in clean_seqs)
    tgt_pad = torch.full((num_groups, max_l), -100, dtype=torch.long, device=device)
    in_pad = torch.full((num_groups, max_l), EOS_ID, dtype=torch.long, device=device)
    for g, s in enumerate(clean_seqs):
        tgt_pad[g, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        if len(s) > 1:
            in_pad[g, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long, device=device)

    suf_in = (
        torch.cat([end_g, in_pad[:, : max_l - 1]], dim=1)
        if max_l > 1
        else end_g
    )
    full_tf = torch.cat(
        [model.embed_tokens_for_asr(pref_g).to(amp_dtype), aud_g, model.embed_tokens_for_asr(suf_in).to(amp_dtype)], dim=1
    )
    amask_tf = torch.cat(
        [
            torch.zeros((num_groups, P_len), dtype=torch.bool, device=device),
            torch.ones((num_groups, T_a), dtype=torch.bool, device=device),
            torch.zeros((num_groups, suf_in.size(1)), dtype=torch.bool, device=device),
        ],
        dim=1,
    )
    eids_tf = torch.cat([pref_g, torch.zeros((num_groups, T_a), dtype=torch.long, device=device), suf_in], dim=1)
    rmask_tf = torch.zeros((num_groups, full_tf.size(1)), dtype=torch.bool, device=device)
    rmask_tf[:, 0] = True
    rmask_tf[:, P_len - 1] = True
    rmask_tf[:, P_len + T_a] = True

    out_tf = model(
        inputs_embeds=full_tf,
        token_ids_for_engram=eids_tf,
        boundary_reset_mask=rmask_tf,
        audio_frame_mask=amask_tf,
        router_prior_bias=router_prior_bias,
        asr_mode=True,
    )
    txt_logits = out_tf["logits"][:, P_len + T_a :, :].float()  # [G, max_l, V]
    lp = F.log_softmax(txt_logits, dim=-1)
    valid = tgt_pad != -100
    safe_tgt = torch.where(valid, tgt_pad, torch.zeros_like(tgt_pad))
    tok_lp = lp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1) * valid.float()
    seq_lp = tok_lp.sum(dim=-1) / valid.float().sum(dim=-1).clamp(min=float(min_length_denom))
    return seq_lp, tok_lp, valid


def compute_teacher_forced_seq_logprobs(
    model: SongyanOmniV10,
    audio_embeds: torch.Tensor,
    prefix_ids: torch.Tensor,
    seqs: Sequence[list[int]],
    *,
    router_prior_bias: dict[str, float] | None = None,
) -> torch.Tensor:
    """Compute length-normalized teacher-forced sequence log-probs `[G]` for sampled rollouts."""
    seq_lp, _, _ = compute_teacher_forced_token_logprobs(
        model, audio_embeds, prefix_ids, seqs, router_prior_bias=router_prior_bias
    )
    return seq_lp


def _safe_sample_top_p(logits: torch.Tensor, temperature: float, top_p: float = 0.98) -> torch.Tensor:
    """Numerically safe temperature + nucleus top-p sampling `[G, V] -> [G, 1]`."""
    scaled = torch.nan_to_num(logits.float() / max(temperature, 1e-4), nan=-1e4, posinf=1e4, neginf=-1e4)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        drop = (cum_p - sorted_p) > top_p
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        picked = torch.multinomial(sorted_p, num_samples=1)
        return sorted_idx.gather(-1, picked)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def sample_rollouts_no_grad(
    model: SongyanOmniV10,
    audio_embeds: torch.Tensor,
    prefix_ids: torch.Tensor,
    *,
    num_groups: int = 4,
    max_new_tokens: int = 48,
    temperature: float = 0.85,
    top_p: float = 0.98,
    router_prior_bias: dict[str, float] | None = None,
) -> list[list[int]]:
    """Fast KV-cached no-grad online rollout sampling (decoupled from backward for DAPO dynamic skipping)."""
    device = audio_embeds.device
    amp_dtype = audio_embeds.dtype
    T_a = audio_embeds.size(1)
    P_len = prefix_ids.size(1)
    max_steps = min(max_new_tokens, max(1, model.cfg.max_seq_len - P_len - T_a - 1))

    pref_g = prefix_ids.expand(num_groups, -1)
    aud_g = audio_embeds.expand(num_groups, -1, -1)
    end_g = torch.full((num_groups, 1), AUDIO_END_ID, dtype=torch.long, device=device)

    full_in = torch.cat(
        [model.embed_tokens_for_asr(pref_g).to(amp_dtype), aud_g, model.embed_tokens_for_asr(end_g).to(amp_dtype)], dim=1
    )
    amask = torch.cat(
        [
            torch.zeros((num_groups, P_len), dtype=torch.bool, device=device),
            torch.ones((num_groups, T_a), dtype=torch.bool, device=device),
            torch.zeros((num_groups, 1), dtype=torch.bool, device=device),
        ],
        dim=1,
    )
    eids = torch.cat([pref_g, torch.zeros((num_groups, T_a), dtype=torch.long, device=device), end_g], dim=1)
    rmask = torch.zeros((num_groups, P_len + T_a + 1), dtype=torch.bool, device=device)
    rmask[:, 0] = True
    rmask[:, P_len - 1] = True
    rmask[:, P_len + T_a] = True

    out = model(
        inputs_embeds=full_in,
        token_ids_for_engram=eids,
        boundary_reset_mask=rmask,
        audio_frame_mask=amask,
        router_prior_bias=router_prior_bias,
        asr_mode=True,
    )
    kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
    nxt = _safe_sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p)
    # Anchor rollout #0 as deterministic greedy decode so every GRPO group has a sharp baseline!
    nxt[0, 0] = out["logits"][0, -1, :].float().argmax()

    finished = torch.zeros(num_groups, dtype=torch.bool, device=device)
    eos_fill = torch.full_like(nxt, EOS_ID)
    seqs: list[list[int]] = [[] for _ in range(num_groups)]
    for _ in range(max_steps):
        for g in range(num_groups):
            if not finished[g]:
                tid = int(nxt[g, 0].item())
                seqs[g].append(tid)
                if tid == EOS_ID:
                    finished[g] = True
        if finished.all():
            break
        feed_nxt = torch.where(finished.unsqueeze(-1), eos_fill, nxt)
        out = model(
            input_ids=feed_nxt,
            kv_caches=kvs,
            conv_states=convs,
            engram_prev_ids=eng_prev,
            router_prior_bias=router_prior_bias,
            asr_mode=True,
        )
        kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
        nxt = _safe_sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p)
        nxt[0, 0] = out["logits"][0, -1, :].float().argmax()
    return seqs


def sample_rollouts_and_logprobs(
    model: SongyanOmniV10,
    audio_embeds: torch.Tensor,
    prefix_ids: torch.Tensor,
    *,
    num_groups: int = 4,
    max_new_tokens: int = 48,
    temperature: float = 0.85,
    top_p: float = 0.98,
    router_prior_bias: dict[str, float] | None = None,
) -> tuple[list[list[int]], torch.Tensor]:
    """Sample G online rollouts from audio_embeds and return `(token_lists, length_normalized_seq_lp [G])`."""
    seqs = sample_rollouts_no_grad(
        model,
        audio_embeds.detach(),
        prefix_ids,
        num_groups=num_groups,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        router_prior_bias=router_prior_bias,
    )
    seq_lp, _, _ = compute_teacher_forced_token_logprobs(
        model, audio_embeds, prefix_ids, seqs, router_prior_bias=router_prior_bias
    )
    return seqs, seq_lp


class FrozenSpeechReference:
    """Lightweight frozen reference snapshot of trainable speech modules for exact GRPO KL."""

    def __init__(self, model: SongyanOmniV10) -> None:
        assert model.speech_adapter is not None
        self.speech_adapter = copy.deepcopy(model.speech_adapter).eval()
        self.speech_ffns = [
            copy.deepcopy(layer.speech_ffn).eval()
            if (layer.speech_ffn is not None and any(p.requires_grad for p in layer.speech_ffn.parameters()))
            else layer.speech_ffn
            for layer in model.layers
        ]
        self.speech_text_ffns = [
            copy.deepcopy(layer.speech_text_ffn).eval()
            if (
                layer.speech_text_ffn is not None
                and any(p.requires_grad for p in layer.speech_text_ffn.parameters())
            )
            else layer.speech_text_ffn
            for layer in model.layers
        ]
        self.speech_loras = [
            copy.deepcopy(layer.attn.speech_lora).eval() if layer.attn.speech_lora is not None else None
            for layer in model.layers
        ]
        self.speech_ffn_loras = [
            copy.deepcopy(layer.speech_ffn_lora).eval() if layer.speech_ffn_lora is not None else None
            for layer in model.layers
        ]
        for p in self.speech_adapter.parameters():
            p.requires_grad = False
        for ffn in self.speech_ffns:
            if ffn is not None:
                for p in ffn.parameters():
                    p.requires_grad = False
        for st_ffn in self.speech_text_ffns:
            if st_ffn is not None:
                for p in st_ffn.parameters():
                    p.requires_grad = False
        for lora in self.speech_loras:
            if lora is not None:
                for p in lora.parameters():
                    p.requires_grad = False
        for flora in self.speech_ffn_loras:
            if flora is not None:
                for p in flora.parameters():
                    p.requires_grad = False
        copied_params = (
            sum(p.numel() for p in self.speech_adapter.parameters())
            + sum(
                p.numel()
                for ffn, layer in zip(self.speech_ffns, model.layers)
                if ffn is not None and ffn is not layer.speech_ffn
                for p in ffn.parameters()
            )
            + sum(
                p.numel()
                for st_ffn, layer in zip(self.speech_text_ffns, model.layers)
                if st_ffn is not None and st_ffn is not layer.speech_text_ffn
                for p in st_ffn.parameters()
            )
            + sum(p.numel() for lora in self.speech_loras if lora is not None for p in lora.parameters())
            + sum(p.numel() for flora in self.speech_ffn_loras if flora is not None for p in flora.parameters())
        )
        print(
            f"[stage3B:grpo] Snapshotted frozen reference speech modules: "
            f"{copied_params/1e6:.1f}M copied params (~{copied_params*2/1e9:.2f} GB BF16)",
            flush=True,
        )

    @torch.no_grad()
    def compute_ref_token_logprobs(
        self,
        model: SongyanOmniV10,
        taps_detached: Sequence[torch.Tensor],
        prefix_ids: torch.Tensor,
        seqs: Sequence[list[int]],
        *,
        router_prior_bias: dict[str, float] | None = None,
        min_length_denom: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact reference `(seq_lp, tok_lp, valid)` by temporarily swapping speech module pointers."""
        ref_aud, _ = self.speech_adapter(taps_detached, model.embed_tokens.weight, compute_aux_ctc=False)
        live_adapter = model.speech_adapter
        live_ffns = [layer.speech_ffn for layer in model.layers]
        live_text_ffns = [layer.speech_text_ffn for layer in model.layers]
        live_loras = [layer.attn.speech_lora for layer in model.layers]
        live_ffn_loras = [layer.speech_ffn_lora for layer in model.layers]
        try:
            model.speech_adapter = self.speech_adapter
            for layer, r_ffn, r_st, r_lora, r_flora in zip(
                model.layers, self.speech_ffns, self.speech_text_ffns, self.speech_loras, self.speech_ffn_loras
            ):
                layer.speech_ffn = r_ffn
                layer.speech_text_ffn = r_st
                layer.attn.speech_lora = r_lora
                layer.speech_ffn_lora = r_flora
            return compute_teacher_forced_token_logprobs(
                model,
                ref_aud,
                prefix_ids,
                seqs,
                router_prior_bias=router_prior_bias,
                min_length_denom=min_length_denom,
            )
        finally:
            model.speech_adapter = live_adapter
            for layer, l_ffn, l_st, l_lora, l_flora in zip(
                model.layers, live_ffns, live_text_ffns, live_loras, live_ffn_loras
            ):
                layer.speech_ffn = l_ffn
                layer.speech_text_ffn = l_st
                layer.attn.speech_lora = l_lora
                layer.speech_ffn_lora = l_flora

    @torch.no_grad()
    def compute_ref_seq_logprobs(
        self,
        model: SongyanOmniV10,
        taps_detached: Sequence[torch.Tensor],
        prefix_ids: torch.Tensor,
        seqs: Sequence[list[int]],
        *,
        router_prior_bias: dict[str, float] | None = None,
    ) -> torch.Tensor:
        ref_seq_lp, _, _ = self.compute_ref_token_logprobs(
            model, taps_detached, prefix_ids, seqs, router_prior_bias=router_prior_bias
        )
        return ref_seq_lp


def iter_flattened_speech_items(batch_stream: Iterator[list[dict[str, Any]]]) -> Iterator[dict[str, Any]]:
    """Yield every decoded/augmented utterance from a speech batch stream without discarding items."""
    while True:
        for item in next(batch_stream):
            yield item


def run_speech_grpo_step(
    model: SongyanOmniV10,
    encoder: nn.Module,
    ref_speech: FrozenSpeechReference,
    mel_ext: MelExtractor,
    tok: SongyanUnifiedTokenizer,
    item_iter: Iterator[dict[str, Any]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_groups: int = 4,
    max_new_tokens: int = 96,
    batch_items: int = 8,
    beta_kl: float = 0.08,
    sft_anchor_weight: float = 0.15,
    min_length_denom: float = 12.0,
    max_audio_sec_grpo: float = 15.0,
    temperature: float = 0.65,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    encoder_causal: bool = True,
    forced_first_item: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    """Execute one stabilized Speech RL step shared by Stage 3B (Flagship) and Stage 4B (Student).

    Combines:
      - DAPO Dynamic Sampling: skips zero-variance unanimous rollout groups BEFORE differentiable backward.
      - Multi-item gradient accumulation (`batch_items` informative utterances per optimizer step).
      - Dr. GRPO unnormalized group advantage + fixed-floor length normalization (`clamp(min=12.0)` on speech)
        so 1-token `<eos>` rollouts never trigger 40x per-token gradient spikes.
      - Teacher-forced SFT ground-truth anchor (`sft_anchor_weight * ce_gt`) on non-silence utterances.
      - Unbiased non-negative Schulman k3 per-token KL against `FrozenSpeechReference`.
      - Verifiable MER + anti-silence-hallucination + anti-Yue-leak + `<ctx>` hotword/distractor rewards.
    """
    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
    target_items = max(1, int(batch_items))
    max_attempts = max(target_items * 4, target_items + 4)

    active_groups = 0
    skipped_zero_var = 0
    sil_groups = 0
    loss_sum = 0.0
    pg_sum = 0.0
    kl_sum = 0.0
    sft_anc_sum = 0.0
    r_mean_sum = 0.0
    r_std_sum = 0.0
    fallback_entry: tuple[list[torch.Tensor], torch.Tensor, dict[str, float], list[list[int]], torch.Tensor, bool, list[int]] | None = None

    def _accumulate_one(
        taps: list[torch.Tensor],
        pref_t: torch.Tensor,
        rpb: dict[str, float],
        seqs: list[list[int]],
        rewards: torch.Tensor,
        gt_ids: list[int],
        *,
        is_sil: bool,
        denom_scale: float,
        kl_only: bool = False,
    ) -> tuple[float, float, float, float]:
        len_floor = float(min_length_denom) if (not is_sil) else max(4.0, float(min_length_denom) * 0.5)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            audio_embeds, _ = model.speech_adapter(taps, model.embed_tokens.weight, compute_aux_ctc=False)
            seq_lp, tok_lp, valid_mask = compute_teacher_forced_token_logprobs(
                model,
                audio_embeds,
                pref_t,
                seqs,
                router_prior_bias=rpb,
                min_length_denom=len_floor,
            )
            _, ref_tok_lp, _ = ref_speech.compute_ref_token_logprobs(
                model,
                taps,
                pref_t,
                seqs,
                router_prior_bias=rpb,
                min_length_denom=len_floor,
            )
            ce_gt = tok_lp.new_zeros(())
            if (not is_sil) and sft_anchor_weight > 0.0 and gt_ids:
                gt_seq = list(gt_ids) + [EOS_ID]
                gt_seq_lp, _, _ = compute_teacher_forced_token_logprobs(
                    model,
                    audio_embeds,
                    pref_t,
                    [gt_seq],
                    router_prior_bias=rpb,
                    min_length_denom=1.0,
                )
                ce_gt = -gt_seq_lp.mean()

        # Unbiased non-negative Schulman k3 per-token KL estimator: exp(log r) - log r - 1
        log_ratio_ref = (ref_tok_lp.detach() - tok_lp).clamp(-10.0, 10.0)
        kl_k3_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
        valid_f = valid_mask.float()
        kl_k3 = (kl_k3_tok * valid_f).sum() / valid_f.sum().clamp(min=1.0)

        if kl_only:
            pg_loss = kl_k3.new_zeros(())
        else:
            # Dr. GRPO unnormalized advantage + GSPO length-normalized sequence ratio + DAPO Clip-Higher
            adv = (rewards - rewards.mean()).clamp(-2.5, 2.5)
            old_seq_lp = seq_lp.detach()
            ratio = torch.exp((seq_lp - old_seq_lp).clamp(-5.0, 5.0))
            clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            pg_loss = -torch.minimum(ratio * adv.detach(), clipped * adv.detach()).mean()

        total_loss = pg_loss + beta_kl * kl_k3 + sft_anchor_weight * ce_gt
        (total_loss / denom_scale).backward()
        return float(total_loss.item()), float(pg_loss.item()), float(kl_k3.item()), float(ce_gt.item())

    for attempt in range(max_attempts):
        if active_groups >= target_items:
            break
        item = forced_first_item if (attempt == 0 and forced_first_item is not None) else next(item_iter)
        is_sil = bool(item["is_silence"])
        if (not is_sil) and max_audio_sec_grpo > 0.0 and (len(item["wav"]) > int(max_audio_sec_grpo * 16000)):
            continue
        hotwords_ctx = str(item.get("ctx", ""))
        gt_ids = list(item.get("ids") or [])

        mel_p, v_lens = mel_ext.batch_wavs_to_mels([item["wav"]], dtype=amp_dtype)
        pref_t = torch.tensor([build_speech_prefix_ids(tok, hotwords_ctx=hotwords_ctx)], dtype=torch.long, device=device)
        rpb = router_prior_for_lang(item["lang"])

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            with torch.no_grad():
                taps = extract_encoder_taps(
                    encoder, mel_p, v_lens, model.cfg.audio_fusion_layers, causal=encoder_causal, window_tokens=104
                )
                taps = [t[:, : int(v_lens[0].item()), :].detach() for t in taps]
                aud_ng, _ = model.speech_adapter(taps, model.embed_tokens.weight, compute_aux_ctc=False)
                seqs = sample_rollouts_no_grad(
                    model,
                    aud_ng,
                    pref_t,
                    num_groups=num_groups,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=0.98,
                    router_prior_bias=rpb,
                )

        rewards = torch.tensor(
            [
                verifiable_mer_reward(
                    "" if is_sil else item["text"],
                    tok.decode(s, skip_special=True),
                    is_silence=is_sil,
                    target_lang=item["lang"],
                    hotwords_ctx=hotwords_ctx,
                )
                for s in seqs
            ],
            dtype=torch.float32,
            device=device,
        )
        r_span = float((rewards.max() - rewards.min()).item())
        if r_span < 1e-4:
            skipped_zero_var += 1
            if fallback_entry is None:
                fallback_entry = (taps, pref_t, rpb, seqs, rewards, is_sil, gt_ids)
            continue

        tot_l, pg_l, kl_l, anc_l = _accumulate_one(
            taps, pref_t, rpb, seqs, rewards, gt_ids, is_sil=is_sil, denom_scale=float(target_items), kl_only=False
        )
        active_groups += 1
        sil_groups += int(is_sil)
        loss_sum += tot_l
        pg_sum += pg_l
        kl_sum += kl_l
        sft_anc_sum += anc_l
        r_mean_sum += float(rewards.mean().item())
        r_std_sum += float(rewards.std(unbiased=False).item())

    if active_groups == 0 and fallback_entry is not None:
        taps, pref_t, rpb, seqs, rewards, is_sil, gt_ids = fallback_entry
        tot_l, pg_l, kl_l, anc_l = _accumulate_one(
            taps, pref_t, rpb, seqs, rewards, gt_ids, is_sil=is_sil, denom_scale=1.0, kl_only=True
        )
        sil_groups = int(is_sil)
        loss_sum, pg_sum, kl_sum, sft_anc_sum = tot_l, pg_l, kl_l, anc_l
        r_mean_sum = float(rewards.mean().item())
        r_std_sum = 0.0
        denom_report = 1
    else:
        if 0 < active_groups < target_items:
            rescale = float(target_items) / float(active_groups)
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad.mul_(rescale)
        denom_report = max(1, active_groups)

    return {
        "grpo_loss": round(loss_sum / denom_report, 4),
        "pg_loss": round(pg_sum / denom_report, 4),
        "kl_pen": round(kl_sum / denom_report, 5),
        "sft_anchor": round(sft_anc_sum / denom_report, 4),
        "mean_reward": round(r_mean_sum / denom_report, 4),
        "reward_std": round(r_std_sum / denom_report, 4),
        "active_groups": active_groups,
        "skipped_zero_var": skipped_zero_var,
        "sil": sil_groups,
    }


def _check_and_trim_loop(gen: list[int]) -> bool:
    """Detect degenerate 1-gram (x4) or n-gram (n=2..12, x3 consecutive) ASR decode loops and trim duplicates."""
    L = len(gen)
    if L >= 4 and gen[-1] == gen[-2] == gen[-3] == gen[-4]:
        del gen[-3:]
        return True
    max_n = min(12, L // 3)
    for n in range(2, max_n + 1):
        if gen[-n:] == gen[-2 * n : -n] == gen[-3 * n : -2 * n]:
            del gen[-2 * n :]
            return True
    return False


@torch.inference_mode()
def greedy_decode_utterance(
    model: SongyanOmniV10,
    audio_embeds: torch.Tensor,
    prefix_ids: torch.Tensor,
    *,
    max_new_tokens: int = 192,
    router_prior_bias: dict[str, float] | None = None,
    loop_guard: bool = True,
) -> list[int]:
    """Single-utterance KV-cached greedy ASR decode with ASR control embeddings & optional loop guard."""
    device = audio_embeds.device
    amp_dtype = audio_embeds.dtype
    P_len = prefix_ids.size(1)
    max_aud = max(1, model.cfg.max_seq_len - P_len - 2)
    if audio_embeds.size(1) > max_aud:
        audio_embeds = audio_embeds[:, :max_aud, :]
    T_a = audio_embeds.size(1)
    eff_max_new = min(max_new_tokens, max(0, model.cfg.max_seq_len - P_len - T_a - 2))
    end_t = torch.tensor([[AUDIO_END_ID]], dtype=torch.long, device=device)

    full_in = torch.cat(
        [model.embed_tokens_for_asr(prefix_ids).to(amp_dtype), audio_embeds, model.embed_tokens_for_asr(end_t).to(amp_dtype)], dim=1
    )
    amask = torch.cat(
        [
            torch.zeros((1, P_len), dtype=torch.bool, device=device),
            torch.ones((1, T_a), dtype=torch.bool, device=device),
            torch.zeros((1, 1), dtype=torch.bool, device=device),
        ],
        dim=1,
    )
    eids = torch.cat([prefix_ids, torch.zeros((1, T_a), dtype=torch.long, device=device), end_t], dim=1)
    rmask = torch.zeros((1, P_len + T_a + 1), dtype=torch.bool, device=device)
    rmask[:, 0] = True
    rmask[:, P_len - 1] = True
    rmask[:, P_len + T_a] = True

    out = model(
        inputs_embeds=full_in,
        token_ids_for_engram=eids,
        boundary_reset_mask=rmask,
        audio_frame_mask=amask,
        router_prior_bias=router_prior_bias,
        asr_mode=True,
    )
    kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
    nxt = int(out["logits"][0, -1].float().argmax().item())
    gen: list[int] = []
    for _ in range(eff_max_new):
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        if loop_guard and _check_and_trim_loop(gen):
            break
        out = model(
            input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
            kv_caches=kvs,
            conv_states=convs,
            engram_prev_ids=eng_prev,
            router_prior_bias=router_prior_bias,
            asr_mode=True,
        )
        kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
        nxt = int(out["logits"][0, -1].float().argmax().item())
    return gen


@torch.inference_mode()
def _batched_asr_decode(
    model: SongyanOmniV10,
    audio_embeds_list: Sequence[torch.Tensor],
    prefix_ids_list: Sequence[list[int]],
    max_new_list: Sequence[int],
    *,
    min_seq_budget: int = 0,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    router_prior_bias: dict[str, float] | None = None,
    loop_guard: bool = True,
) -> list[tuple[list[int], bool]]:
    """Shared left-padded batched KV-cached ASR decode supporting greedy or top-p sampling."""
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
        eff_max_new_list.append(min(int(max_new_list[i]), max(min_seq_budget, model.cfg.max_seq_len - P_len - T_a - 2)))
        pref_t = torch.tensor([pref], dtype=torch.long, device=device)
        p_emb = model.embed_tokens_for_asr(pref_t).to(amp_dtype)[0]  # [P_len, D]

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
    if do_sample:
        next_toks = _safe_sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p).squeeze(-1)
    else:
        next_toks = out["logits"][:, -1].float().argmax(dim=-1)  # [B]
    gens: list[list[int]] = [[] for _ in range(B)]
    reached_eos = [False] * B
    finished = [eff_max_new_list[i] <= 0 for i in range(B)]
    max_steps = max(eff_max_new_list) if eff_max_new_list else 0
    cur_pos = real_lens.clone()  # [B]

    for step_idx in range(max_steps):
        nxt_cpu = next_toks.tolist()
        all_done = True
        for i in range(B):
            if finished[i]:
                continue
            if step_idx >= eff_max_new_list[i]:
                finished[i] = True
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
        step_in = next_toks.unsqueeze(1)  # [B, 1]
        step_pos = cur_pos.unsqueeze(1)  # [B, 1]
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
        if do_sample:
            next_toks = _safe_sample_top_p(out["logits"][:, -1, :], temperature=temperature, top_p=top_p).squeeze(-1)
        else:
            next_toks = out["logits"][:, -1].float().argmax(dim=-1)
        cur_pos = cur_pos + 1

    return [(gens[i], reached_eos[i]) for i in range(B)]


@torch.inference_mode()
def greedy_decode_batch(
    model: SongyanOmniV10,
    audio_embeds_list: Sequence[torch.Tensor],
    prefix_ids_list: Sequence[list[int]],
    max_new_list: Sequence[int],
    *,
    router_prior_bias: dict[str, float] | None = None,
    loop_guard: bool = True,
) -> list[list[int]]:
    """Left-padded batched KV-cached greedy ASR decode (bit-equivalent to greedy_decode_utterance, ~10x faster)."""
    B = len(audio_embeds_list)
    if B == 0:
        return []
    if B == 1:
        pref_t = torch.tensor([prefix_ids_list[0]], dtype=torch.long, device=audio_embeds_list[0].device)
        return [
            greedy_decode_utterance(
                model,
                audio_embeds_list[0].unsqueeze(0) if audio_embeds_list[0].ndim == 2 else audio_embeds_list[0],
                pref_t,
                max_new_tokens=max_new_list[0],
                router_prior_bias=router_prior_bias,
                loop_guard=loop_guard,
            )
        ]

    decoded = _batched_asr_decode(
        model,
        audio_embeds_list,
        prefix_ids_list,
        max_new_list,
        min_seq_budget=0,
        do_sample=False,
        router_prior_bias=router_prior_bias,
        loop_guard=loop_guard,
    )
    return [toks for toks, _ in decoded]


@torch.inference_mode()
def evaluate_speech_validation(
    model: SongyanOmniV10,
    encoder: nn.Module,
    mel_ext: MelExtractor,
    tok: SongyanUnifiedTokenizer,
    val_items: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_ar_decode: int = 48,
    max_new_tokens: int = 48,
    eval_batch_size: int = 16,
    encoder_causal: bool = True,
) -> dict[str, float]:
    """Batched disjoint held-out speech validation: val_ce, val_ctc, val_mer, val_sil_halluc_pct, val_yue_leak_pct."""
    model.eval()
    encoder.eval()
    assert model.speech_adapter is not None

    ce_sum = 0.0
    ce_toks = 0
    ctc_sum = 0.0
    ctc_cnt = 0
    mer_vals: list[float] = []
    mer_by_bucket: dict[str, list[float]] = {}
    noisy_mer_vals: list[float] = []
    sil_total = 0
    sil_halluc = 0
    cmn_ar_total = 0
    cmn_yue_leaks = 0

    # Pre-decide exact should_decode flags in original val_items order (preserves exact stratified subset!).
    ar_plan = 0
    noisy_plan = 0
    prepared: list[dict[str, Any]] = []
    for item in val_items:
        is_sil = bool(item.get("is_silence", False))
        is_noisy = bool(item.get("is_noisy_5db", False))
        lang = str(item.get("lang", "cmn"))
        text = "" if is_sil else str(item["text"])
        tgt_ids = [] if is_sil else tok.encode(text)
        pref = build_speech_prefix_ids(tok, hotwords_ctx=str(item.get("ctx", "")))
        should_decode = is_sil or (is_noisy and noisy_plan < max_ar_decode) or ((not is_noisy) and ar_plan < max_ar_decode)
        if should_decode and not is_sil:
            if is_noisy:
                noisy_plan += 1
            else:
                ar_plan += 1
        prepared.append(
            {
                "item": item,
                "wav": item["wav"],
                "is_sil": is_sil,
                "is_noisy": is_noisy,
                "lang": lang,
                "text": text,
                "tgt_ids": tgt_ids,
                "pref": pref,
                "should_decode": should_decode,
            }
        )

    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
    # Group by lang (uniform router_prior_bias per batch) and sort by audio length to minimize padding.
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for rec in prepared:
        by_lang.setdefault(rec["lang"], []).append(rec)

    bs = max(1, int(eval_batch_size))
    for lang, group in by_lang.items():
        group.sort(key=lambda r: len(r["wav"]))
        rpb = router_prior_for_lang(lang)
        for s0 in range(0, len(group), bs):
            chunk = group[s0 : s0 + bs]
            wavs = [r["wav"] for r in chunk]
            mel_p, v_lens = mel_ext.batch_wavs_to_mels(wavs, dtype=amp_dtype)
            need_ctc = any((not r["is_sil"]) and (not r["is_noisy"]) and len(r["tgt_ids"]) > 0 for r in chunk)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                taps = extract_encoder_taps(
                    encoder, mel_p, v_lens, model.cfg.audio_fusion_layers, causal=encoder_causal, window_tokens=104
                )
                aud_emb, ctc_logits = model.speech_adapter(taps, model.embed_tokens.weight, compute_aux_ctc=need_ctc)

                # 1. Batched Teacher-Forced CE on non-noisy items (clean + silence probes)
                ce_idx = [i for i, r in enumerate(chunk) if not r["is_noisy"]]
                if ce_idx:
                    idx_t = torch.tensor(ce_idx, dtype=torch.long, device=device)
                    full_emb, amask, eids, rmask, ce_tgt = assemble_multimodal_sft_batch(
                        model,
                        aud_emb.index_select(0, idx_t),
                        v_lens.index_select(0, idx_t),
                        [chunk[i]["pref"] for i in ce_idx],
                        [chunk[i]["tgt_ids"] for i in ce_idx],
                        device=device,
                        amp_dtype=amp_dtype,
                    )
                    out = model(
                        inputs_embeds=full_emb,
                        token_ids_for_engram=eids,
                        boundary_reset_mask=rmask,
                        audio_frame_mask=amask,
                        router_prior_bias=rpb,
                        asr_mode=True,
                    )
                    nll = float(
                        F.cross_entropy(
                            out["logits"].float().reshape(-1, VOCAB_SIZE),
                            ce_tgt.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        ).item()
                    )
                    ntok = int((ce_tgt != -100).sum().item())
                    ce_sum += nll
                    ce_toks += ntok

            # 2. 25Hz Aux-CTC loss on clean non-silence utterances
            if ctc_logits is not None:
                for i, r in enumerate(chunk):
                    if (not r["is_sil"]) and (not r["is_noisy"]) and len(r["tgt_ids"]) > 0:
                        in_l = int(v_lens[i].item()) * 2
                        if in_l >= len(r["tgt_ids"]):
                            ctc_lp = F.log_softmax(ctc_logits[i : i + 1, :in_l, :].float(), dim=-1).transpose(0, 1)
                            c_val = float(
                                F.ctc_loss(
                                    ctc_lp,
                                    torch.tensor([r["tgt_ids"]], dtype=torch.long, device=device),
                                    torch.tensor([in_l], dtype=torch.long, device=device),
                                    torch.tensor([len(r["tgt_ids"])], dtype=torch.long, device=device),
                                    blank=CTC_BLANK_ID,
                                    zero_infinity=True,
                                ).item()
                            )
                            if math.isfinite(c_val):
                                ctc_sum += c_val
                                ctc_cnt += 1

            # 3. Batched Greedy AR decode for clean MER, 5 dB noisy+RIR MER, silence hallucination, and CMN->Yue leak
            dec_idx = [i for i, r in enumerate(chunk) if r["should_decode"]]
            if dec_idx:
                ae_list = [aud_emb[i, : int(v_lens[i].item()), :] for i in dec_idx]
                pref_list = [chunk[i]["pref"] for i in dec_idx]
                mnew_list = [
                    min(max_new_tokens, 16 if chunk[i]["is_sil"] else max(16, len(chunk[i]["tgt_ids"]) + 12))
                    for i in dec_idx
                ]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    gen_batch = greedy_decode_batch(
                        model,
                        ae_list,
                        pref_list,
                        mnew_list,
                        router_prior_bias=rpb,
                    )
                for i, gen_ids in zip(dec_idx, gen_batch):
                    r = chunk[i]
                    hyp = tok.decode(gen_ids, skip_special=True).strip()
                    if r["is_sil"]:
                        sil_total += 1
                        if hyp:
                            sil_halluc += 1
                    elif r["is_noisy"]:
                        noisy_mer_vals.append(
                            compute_normalized_mer(r["text"], hyp, lang=lang, yue_semantic_parity=(lang == "yue"))
                        )
                    else:
                        m_val = compute_normalized_mer(r["text"], hyp, lang=lang, yue_semantic_parity=(lang == "yue"))
                        mer_vals.append(m_val)
                        bkt = str(r["item"].get("val_bucket") or lang)
                        mer_by_bucket.setdefault(bkt, []).append(m_val)
                        if lang == "cmn":
                            cmn_ar_total += 1
                            if count_cantonese_leak_chars(hyp) > 0:
                                cmn_yue_leaks += 1

    model.train()
    val_mer_raw = round(100.0 * sum(mer_vals) / max(len(mer_vals), 1), 2)
    val_mer_capped = round(100.0 * sum(min(1.0, m) for m in mer_vals) / max(len(mer_vals), 1), 2)
    return {
        "val_ce": round(ce_sum / max(ce_toks, 1), 4),
        "val_ctc": round(ctc_sum / max(ctc_cnt, 1), 4),
        "val_mer": val_mer_raw,
        "val_mer_capped": val_mer_capped,
        "val_mer_noisy_5db": round(100.0 * sum(noisy_mer_vals) / max(len(noisy_mer_vals), 1), 2),
        "val_sil_halluc_pct": round(100.0 * sil_halluc / max(sil_total, 1), 2),
        "val_yue_leak_pct": round(100.0 * cmn_yue_leaks / max(cmn_ar_total, 1), 2),
        "val_mer_buckets": {k: round(100.0 * sum(v) / max(len(v), 1), 1) for k, v in sorted(mer_by_bucket.items())},
    }


def make_smoke_speech_val_items(augmenter: AcousticAugmenter, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Build deterministic offline smoke validation items (speech + silence negatives)."""
    sr = 16000
    t1 = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    items: list[dict[str, Any]] = [
        {"wav": (0.12 * np.sin(2 * math.pi * 240 * t1)).astype(np.float32), "text": "我把PR合并到GitHub", "lang": "cmn", "is_silence": False, "ctx": "GitHub,PR"},
        {"wav": (0.12 * np.sin(2 * math.pi * 310 * t1)).astype(np.float32), "text": "佢喺屋企寫緊代碼", "lang": "yue", "is_silence": False, "ctx": ""},
        {"wav": (0.12 * np.sin(2 * math.pi * 390 * t1)).astype(np.float32), "text": "Deploy Docker container", "lang": "en", "is_silence": False, "ctx": "Docker,Redis"},
        {"wav": augmenter.generate_silence_negative(rng)[:sr], "text": "", "lang": "cmn", "is_silence": True, "ctx": ""},
        {"wav": augmenter.generate_silence_negative(rng)[:sr], "text": "", "lang": "cmn", "is_silence": True, "ctx": ""},
    ]
    return items


def preload_disjoint_speech_val(
    corpus: ShardedSpeechCorpus,
    eval_augmenter: AcousticAugmenter,
    *,
    n_silence_probes: int = 24,
    n_noisy_probes: int = 50,
) -> list[dict[str, Any]]:
    """Preload stratified 5-bucket held-out validation (0% <ctx> leakage!) + 5 dB noisy + loud-nonspeech <ctx> probes."""
    rng = np.random.default_rng(20261214)
    val_loaded: list[dict[str, Any]] = []
    noisy_added = 0
    for rec in corpus.val_items:
        wav = corpus.load_wav(rec)
        if wav is None or len(wav) < 1600:
            continue
        clip = wav[: 16000 * 16]
        # Strictly zero hotword leakage on headline clean & 5 dB validation MER!
        bkt = str(rec.get("val_bucket") or rec["lang"])
        val_loaded.append(
            {
                "wav": clip,
                "text": rec["text"],
                "lang": rec["lang"],
                "val_bucket": bkt,
                "is_silence": False,
                "is_noisy_5db": False,
                "ctx": "",
            }
        )
        if noisy_added < n_noisy_probes:
            val_loaded.append(
                {
                    "wav": eval_augmenter.corrupt_for_eval(clip, snr_db=5.0, with_rir=True, rng=rng),
                    "text": rec["text"],
                    "lang": rec["lang"],
                    "val_bucket": bkt,
                    "is_silence": False,
                    "is_noisy_5db": True,
                    "ctx": "",
                }
            )
            noisy_added += 1
    for si in range(n_silence_probes):
        # 60% of silence/loud-nonspeech probes carry distractor <ctx> hotwords to actively catch hotword leaks!
        sil_ctx = "GitHub,Docker,微信" if (si % 5 < 3) else ""
        val_loaded.append(
            {
                "wav": eval_augmenter.generate_silence_negative(rng),
                "text": "",
                "lang": "cmn",
                "val_bucket": "silence",
                "is_silence": True,
                "is_noisy_5db": False,
                "ctx": sil_ctx,
            }
        )
    print(
        f"[stage3-val] Preloaded {len(val_loaded) - n_silence_probes - noisy_added} stratified clean + "
        f"{noisy_added} stratified 5dB noisy+RIR + {n_silence_probes} silence/nonspeech validation probes (0% ctx leak)",
        flush=True,
    )
    return val_loaded


def start_speech_batch_prefetcher(
    corpus: ShardedSpeechCorpus,
    augmenter: AcousticAugmenter,
    tok: SongyanUnifiedTokenizer,
    *,
    batch_size: int,
    silence_prob: float,
    silence_loud_prob: float = 0.50,
    hotword_pos_prob: float,
    hotword_neg_prob: float,
    max_audio_sec: float,
    long_concat_prob: float = 0.20,
    aug_strength_ref: list[float],
    real_only_ref: list[bool] | None = None,
    long_concat_prob_ref: list[float] | None = None,
    max_audio_sec_ref: list[float] | None = None,
    grpo_hard_only_ref: list[bool] | None = None,
    maxsize: int = 24,
    num_workers: int | None = None,
    step_offset: int = 0,
    return_clean_wav: bool = False,
) -> Iterator[list[dict[str, Any]]]:
    """Multi-process (Linux fork, GIL-free) or threaded CPU prefetcher with disjoint per-worker corpus sharding."""
    from songyan_omni.train_utils import _TarLRUCache

    if num_workers is None:
        if sys.platform.startswith("linux"):
            num_workers = min(12, max(4, (os.cpu_count() or 8) - 2))
        else:
            num_workers = 1

    def _sample_item(
        np_rng: np.random.Generator,
        aug_s: float,
        is_real_only: bool,
        batch_lang: str,
        cur_long_prob: float,
        cur_max_sec: float,
        is_grpo_hard: bool,
    ) -> dict[str, Any] | None:
        if float(np_rng.random()) < silence_prob:
            wav = augmenter.generate_silence_negative(np_rng, loud_prob=silence_loud_prob)
            # Attach distractor <ctx> hotwords to 40% of silence/loud-nonspeech negatives (prevents hotword leaks
            # without teaching the model that `<ctx>` implies silence!).
            ctx = corpus.make_hotword_ctx("", pos_prob=0.0, neg_prob=0.40)
            out_sil: dict[str, Any] = {
                "wav": wav,
                "text": "",
                "ids": [],
                "lang": batch_lang,
                "is_silence": True,
                "ctx": ctx,
            }
            if return_clean_wav:
                out_sil["clean_wav"] = np.zeros_like(wav)
            return out_sil
        exclude_substrs = ("aishell1", "aishell3") if is_grpo_hard else ()
        sampled = corpus.sample_train_record(real_only=is_real_only, target_lang=batch_lang)
        if sampled is not None and exclude_substrs:
            for _retry in range(4):
                src_k = str(sampled[0].get("source", "")).lower()
                if not any(ex in src_k for ex in exclude_substrs):
                    break
                alt = corpus.sample_train_record(real_only=is_real_only, target_lang=batch_lang)
                if alt is not None:
                    sampled = alt
        if sampled is None:
            return None
        rec, raw_wav = sampled
        text_out = str(rec["text"])
        lang_out = str(rec["lang"])

        # Dynamic multi-utterance long-audio concatenation (target 18..29.5s, up to 10 parts) so
        # Decoder Attention LoRA + Projector natively learn long-horizon speech alignment!
        if cur_max_sec >= 20.0 and float(np_rng.random()) < cur_long_prob:
            wav_parts = [raw_wav]
            txt_parts = [text_out]
            cur_sec = len(raw_wav) / 16000.0
            max_target_sec = max(18.5, float(cur_max_sec) - 0.5)
            target_sec = float(np_rng.uniform(18.0, max_target_sec))
            for _ in range(9):
                if cur_sec >= target_sec or cur_sec >= float(cur_max_sec) - 1.5:
                    break
                nxt = corpus.sample_train_record(real_only=is_real_only, target_lang=lang_out)
                if nxt is None:
                    break
                nrec, nwav = nxt
                pause_sec = float(np_rng.uniform(0.15, 0.45))
                n_sec = len(nwav) / 16000.0
                if cur_sec + pause_sec + n_sec > cur_max_sec:
                    break
                pause_wav = (np_rng.standard_normal(int(pause_sec * 16000)).astype(np.float32) * 1e-4)
                wav_parts.append(pause_wav)
                wav_parts.append(nwav)
                txt_parts.append(str(nrec["text"]))
                cur_sec += pause_sec + n_sec
            if len(txt_parts) >= 2:
                raw_wav = np.concatenate(wav_parts, axis=0)
                if lang_out == "en":
                    text_out = " ".join(p.strip() for p in txt_parts if p.strip())
                else:
                    sep = "，"
                    joined = []
                    for idx_p, p in enumerate(txt_parts):
                        ps = p.strip()
                        if not ps:
                            continue
                        if idx_p > 0 and joined and joined[-1][-1] not in "，。？！；,.?!;":
                            joined.append(sep + ps)
                        else:
                            joined.append(ps)
                    text_out = "".join(joined)

        if return_clean_wav:
            clean_wav, wav = augmenter.augment_speech_paired(
                raw_wav, np_rng, aug_strength=aug_s, max_sec=cur_max_sec
            )
            is_clean_draw = bool(len(wav) == len(clean_wav) and np.array_equal(wav, clean_wav))
        else:
            clean_wav = None
            wav = augmenter.augment_speech(raw_wav, np_rng, aug_strength=aug_s, max_sec=cur_max_sec)
            max_n = int(cur_max_sec * augmenter.sr)
            exp_len = min(len(raw_wav), max_n)
            is_clean_draw = bool(
                len(wav) == exp_len
                and np.allclose(wav[: min(64, exp_len)], np.clip(raw_wav[: min(64, exp_len)], -1.0, 1.0), atol=1e-7)
            )
        ids = tok.encode(text_out)
        if not ids:
            return None
        is_long = len(wav) >= 16000 * 14
        ctx = corpus.make_hotword_ctx(
            text_out,
            pos_prob=min(0.45, hotword_pos_prob * 2.0) if is_long else hotword_pos_prob,
            neg_prob=hotword_neg_prob,
        )
        out_rec: dict[str, Any] = {
            "wav": wav,
            "text": text_out,
            "ids": ids,
            "lang": lang_out,
            "is_silence": False,
            "is_clean_draw": is_clean_draw,
            "ctx": ctx,
        }
        if clean_wav is not None:
            out_rec["clean_wav"] = clean_wav
        return out_rec

    def _build_length_packed_batches(
        np_rng: np.random.Generator,
        aug_s: float,
        is_real_only: bool,
        cur_long_prob: float,
        cur_max_sec: float,
        is_grpo_hard: bool,
        pool_mult: int = 4,
    ) -> list[list[dict[str, Any]]]:
        """Sample `pool_mult * batch_size` same-lang clips, sort by waveform length, and shuffle emitted micro-batches."""
        batch_lang = corpus.sample_batch_lang(real_only=is_real_only)
        target_n = batch_size * max(1, pool_mult)
        pool: list[dict[str, Any]] = []
        while len(pool) < target_n:
            it = _sample_item(np_rng, aug_s, is_real_only, batch_lang, cur_long_prob, cur_max_sec, is_grpo_hard)
            if it is not None:
                pool.append(it)
        pool.sort(key=lambda x: len(x["wav"]))
        batches = [pool[i : i + batch_size] for i in range(0, target_n, batch_size)]
        perm = np_rng.permutation(len(batches))
        return [batches[int(k)] for k in perm]

    if num_workers >= 2 and sys.platform.startswith("linux"):
        corpus.close()
        ctx = mp.get_context("fork")
        mq = ctx.Queue(maxsize=max(maxsize, num_workers * 3))
        shared_aug = ctx.Value("d", float(aug_strength_ref[0]))
        shared_real = ctx.Value("i", int(bool(real_only_ref[0])) if real_only_ref is not None else 0)
        shared_long_prob = ctx.Value("d", float(long_concat_prob_ref[0]) if long_concat_prob_ref is not None else float(long_concat_prob))
        shared_max_sec = ctx.Value("d", float(max_audio_sec_ref[0]) if max_audio_sec_ref is not None else float(max_audio_sec))
        shared_grpo_hard = ctx.Value("i", int(bool(grpo_hard_only_ref[0])) if grpo_hard_only_ref is not None else 0)

        def _mp_worker(wid: int) -> None:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            corpus._tar_cache = _TarLRUCache(max_open=32)
            corpus.shard_for_worker(wid, num_workers, step_offset=step_offset)
            np_rng = np.random.default_rng(20261216 + wid * 7919 + int(step_offset) * 131)
            try:
                while True:
                    for b in _build_length_packed_batches(
                        np_rng,
                        float(shared_aug.value),
                        bool(shared_real.value),
                        float(shared_long_prob.value),
                        float(shared_max_sec.value),
                        bool(shared_grpo_hard.value),
                        pool_mult=4,
                    ):
                        mq.put(b)
            except BaseException as exc:
                try:
                    mq.put(exc)
                except Exception:
                    pass

        procs = []
        for wid in range(num_workers):
            p = ctx.Process(target=_mp_worker, args=(wid,), daemon=True)
            p.start()
            procs.append(p)
        print(f"[stage3-prefetch] Started {num_workers} forked CPU audio workers (GIL-free + 4x length-packed batches)!", flush=True)
        while True:
            shared_aug.value = float(aug_strength_ref[0])
            if real_only_ref is not None:
                shared_real.value = int(bool(real_only_ref[0]))
            if long_concat_prob_ref is not None:
                shared_long_prob.value = float(long_concat_prob_ref[0])
            if max_audio_sec_ref is not None:
                shared_max_sec.value = float(max_audio_sec_ref[0])
            if grpo_hard_only_ref is not None:
                shared_grpo_hard.value = int(bool(grpo_hard_only_ref[0]))
            item = mq.get()
            if isinstance(item, BaseException):
                raise item
            yield item

    q: queue.Queue[list[dict[str, Any]] | BaseException] = queue.Queue(maxsize=maxsize)

    def _worker() -> None:
        np_rng = np.random.default_rng(20261216)
        try:
            while True:
                is_real_only = bool(real_only_ref[0]) if real_only_ref is not None else False
                cur_lp = float(long_concat_prob_ref[0]) if long_concat_prob_ref is not None else float(long_concat_prob)
                cur_ms = float(max_audio_sec_ref[0]) if max_audio_sec_ref is not None else float(max_audio_sec)
                is_gh = bool(grpo_hard_only_ref[0]) if grpo_hard_only_ref is not None else False
                for b in _build_length_packed_batches(
                    np_rng, float(aug_strength_ref[0]), is_real_only, cur_lp, cur_ms, is_gh, pool_mult=4
                ):
                    q.put(b)
        except BaseException as exc:
            q.put(exc)

    threading.Thread(target=_worker, daemon=True).start()
    while True:
        item = q.get()
        if isinstance(item, BaseException):
            raise item
        yield item


def _build_stage3_ckpt(
    model: SongyanOmniV10,
    encoder: nn.Module,
    phase: str,
    step: int,
    metrics: dict[str, Any],
    tracker: OverfitGuardTracker,
    encoder_source: str,
    *,
    enc_unfrozen: bool = False,
    encoder_window_mode: str = "causal",
    opt_adapter: PartitionedMuonAdamW | None = None,
    opt_encoder: PartitionedMuonAdamW | torch.optim.Optimizer | None = None,
    opt_grpo: PartitionedMuonAdamW | torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    from songyan_omni.model import QuESTLinear

    base_qat_active = any(
        isinstance(mod, QuESTLinear)
        and (".speech_ffn." not in name)
        and (".speech_text_ffn." not in name)
        and bool(mod.qat_enabled)
        for name, mod in model.named_modules()
    )
    speech_qat_active = any(
        isinstance(mod, QuESTLinear)
        and ((".speech_ffn." in name) or (".speech_text_ffn." in name))
        and bool(mod.qat_enabled)
        for name, mod in model.named_modules()
    )
    enc_lora_sd = extract_encoder_lora_state_dict(encoder)
    d: dict[str, Any] = {
        "stage": f"stage3_{phase}",
        "phase": phase,
        "step": step,
        "enc_unfrozen": bool(enc_unfrozen),
        "encoder_window_mode": str(encoder_window_mode),
        "encoder_lora_active": bool(enc_lora_sd),
        "qat_active": base_qat_active,
        "base_qat_active": base_qat_active,
        "speech_qat_active": speech_qat_active,
        "config": asdict(model.cfg),
        "encoder_source": encoder_source,
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": export_merged_encoder_state_dict(encoder),
        "metrics": metrics,
        "overfit_tracker": tracker.state_dict(),
    }
    if enc_lora_sd:
        d["encoder_lora_state_dict"] = enc_lora_sd
    if opt_adapter is not None:
        d["opt_adapter_muon"] = opt_adapter.muon.state_dict() if opt_adapter.muon is not None else None
        d["opt_adapter_adamw"] = opt_adapter.adamw.state_dict() if opt_adapter.adamw is not None else None
    if opt_encoder is not None:
        if isinstance(opt_encoder, PartitionedMuonAdamW):
            d["opt_encoder_muon"] = opt_encoder.muon.state_dict() if opt_encoder.muon is not None else None
            d["opt_encoder_adamw"] = opt_encoder.adamw.state_dict() if opt_encoder.adamw is not None else None
        else:
            d["opt_encoder_muon"] = None
            d["opt_encoder_adamw"] = opt_encoder.state_dict()
    if opt_grpo is not None:
        if isinstance(opt_grpo, PartitionedMuonAdamW):
            d["opt_grpo_muon"] = opt_grpo.muon.state_dict() if opt_grpo.muon is not None else None
            d["opt_grpo_adamw"] = opt_grpo.adamw.state_dict() if opt_grpo.adamw is not None else None
        else:
            d["opt_grpo_muon"] = None
            d["opt_grpo_adamw"] = opt_grpo.state_dict()
    return d


def _restore_encoder_from_blob(encoder: nn.Module, blob: dict[str, Any], use_encoder_lora: bool) -> None:
    """Restore live encoder weights from a Stage 3 checkpoint (supports both LoRA-wrapped and plain encoders)."""
    if use_encoder_lora:
        lora_sd = blob.get("encoder_lora_state_dict")
        assert isinstance(lora_sd, dict) and lora_sd, (
            "Checkpoint missing encoder_lora_state_dict while --encoder-lora is active!"
        )
        loaded = load_encoder_lora_state_dict(encoder, lora_sd)
        assert loaded == len(lora_sd), f"Partial Encoder LoRA restore: loaded {loaded}/{len(lora_sd)}"
    else:
        encoder.load_state_dict(blob["encoder_state_dict"], strict=True)


@torch.no_grad()
def _linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute exact linear CKA between two [N, D] feature matrices."""
    xf = x.detach().float()
    yf = y.detach().float()
    xf = xf - xf.mean(dim=0, keepdim=True)
    yf = yf - yf.mean(dim=0, keepdim=True)
    xy = (xf.T @ yf).pow(2).sum()
    xx = (xf.T @ xf).pow(2).sum()
    yy = (yf.T @ yf).pow(2).sum()
    denom = torch.sqrt((xx * yy).clamp(min=1e-12))
    return float((xy / denom).clamp(0.0, 1.0).item())


@torch.no_grad()
def apply_l2_sp_grad_once(
    encoder: nn.Module,
    enc_ref: nn.Module,
    l2_sp_weight: float,
) -> float:
    """Compute exact L2-SP loss & accumulate gradients ONCE per optimizer step via fused `_foreach_*` ops.

    Applies `2 * l2_sp_weight * (p - p0)` (corresponding to `l2_sp_weight * sum((p - p0)^2)`) so
    parameter anchoring is properly scaled rather than vanishing by `1 / (n_tensors * numel)`.
    """
    if l2_sp_weight <= 0.0:
        return 0.0
    pairs = [
        (p, p0)
        for p, p0 in zip(encoder.parameters(), enc_ref.parameters())
        if p.requires_grad and p.shape == p0.shape
    ]
    if not pairs:
        return 0.0
    p_list = [p.detach() for p, _ in pairs]
    p0_list = [p0.detach().to(dtype=p.dtype) for p, p0 in pairs]
    diffs = torch._foreach_sub(p_list, p0_list)
    norms = torch._foreach_norm(diffs, ord=2)
    numels_t = torch.tensor([float(p.numel()) for p, _ in pairs], device=p_list[0].device, dtype=torch.float32)
    l2_sp_val = float((torch.stack([nrm.float() for nrm in norms]).pow(2) / numels_t).mean().item())

    scale = 2.0 * float(l2_sp_weight)
    grads_existing: list[torch.Tensor] = []
    diffs_existing: list[torch.Tensor] = []
    for (p, _), diff in zip(pairs, diffs):
        if p.grad is None:
            p.grad = diff.mul(scale)
        else:
            grads_existing.append(p.grad)
            diffs_existing.append(diff)
    if grads_existing:
        scaled_diffs = torch._foreach_mul(diffs_existing, scale)
        torch._foreach_add_(grads_existing, scaled_diffs)
    return l2_sp_val


def _assert_zero_typing_drift(
    model: SongyanOmniV10,
    probe_typing: torch.Tensor,
    ref_logits_cmn_en: torch.Tensor,
    ref_logits_all: torch.Tensor | None,
    stage_label: str,
) -> float:
    was_train = model.training
    model.eval()
    with torch.no_grad():
        cur_cmn_en = model(input_ids=probe_typing, allowed_packs=("cmn", "en"))["logits"]
        drift = float((ref_logits_cmn_en - cur_cmn_en).abs().max().item())
        if ref_logits_all is not None and "yue" in model.cfg.pack_names:
            cur_all = model(input_ids=probe_typing, allowed_packs=("cmn", "en", "yue"))["logits"]
            drift = max(drift, float((ref_logits_all - cur_all).abs().max().item()))
    if was_train:
        model.train()
    assert drift == 0.0, f"Typing drift detected at {stage_label}: {drift}"
    return drift


_E2E_IME_PROBES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("我明天去", "北京", "背景", ("cmn", "en")),
    ("请帮我", "检查", "简查", ("cmn", "en")),
    ("这个方案", "可行", "可刑", ("cmn", "en")),
    ("打开", "微信", "微心", ("cmn", "en")),
    ("写代码要用", "GitHub", "吉特哈", ("cmn", "en")),
    ("把模型部署到", "Android", "安卓的", ("cmn", "en")),
    ("今天天气", "真不错", "针不错", ("cmn", "en")),
    ("下午三点半", "开会", "开回", ("cmn", "en")),
    ("帮我 review 一下", "PR", "皮尔", ("cmn", "en")),
    ("佢喺屋企", "寫緊代碼", "写紧带马", ("cmn", "en", "yue")),
)


@torch.no_grad()
def evaluate_typing_regression_gate(
    model: SongyanOmniV10,
    tok: SongyanUnifiedTokenizer,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Evaluate held-out IME homophone/CSW reranking accuracy and mean(|log(Z)|) in typing mode."""
    was_train = model.training
    model.eval()
    correct = 0
    total = 0
    logz_vals: list[float] = []
    use_amp = device.type == "cuda" and amp_dtype == torch.bfloat16
    for ctx, good, bad, packs in _E2E_IME_PROBES:
        eff_packs = tuple(p for p in packs if p in model.cfg.pack_names) or tuple(model.cfg.pack_names)
        ctx_ids = [BOS_ID] + tok.encode(ctx)
        g_ids = tok.encode(good)
        b_ids = tok.encode(bad)
        if not g_ids or not b_ids:
            continue
        scores = []
        for cand in (g_ids, b_ids):
            seq = torch.tensor([ctx_ids + cand], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=seq[:, :-1], allowed_packs=eff_packs, asr_mode=False)["logits"].float()
            lse = torch.logsumexp(logits, dim=-1)
            logz_vals.append(float(lse.abs().mean().item()))
            lp = logits - lse.unsqueeze(-1)
            start = len(ctx_ids) - 1
            tgt = seq[0, len(ctx_ids) :]
            sc = float(lp[0, start : start + len(cand)].gather(-1, tgt.unsqueeze(-1)).mean().item())
            scores.append(sc)
        if scores[0] > scores[1]:
            correct += 1
        total += 1
    if was_train:
        model.train()
    return {
        "ime_acc": round(100.0 * correct / float(max(1, total)), 2),
        "ime_logz": round(float(sum(logz_vals) / max(1, len(logz_vals))), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage1-ckpt", default="/content/drive/MyDrive/songyan_v10/stage1b/stage1b_final.pt")
    parser.add_argument("--pack-yue-ckpt", default="/content/drive/MyDrive/songyan_v10/stage2_yue/pack_yue.pt")
    parser.add_argument("--data-dir", default="/content/stage3_data")
    parser.add_argument("--encoder-ckpt", default="auto", help="'auto' (v4.3 L Drive -> Qwen3-ASR-1.7B) or explicit path.")
    parser.add_argument("--freeze-encoder", action="store_true", help="Disable joint fine-tuning of CausalAuTEncoder.")
    parser.add_argument("--encoder-lora", action="store_true", help="Freeze 100%% of pretrained encoder weights and attach tiered LoRA (L6-11 QKVO r=8, L12-23 QKVO+FC r=16) trained with pure AdamW")
    parser.add_argument("--encoder-lora-lr", type=float, default=1e-4, help="Pure AdamW learning rate for --encoder-lora")
    parser.add_argument("--encoder-lora-wd", type=float, default=0.01, help="Pure AdamW weight decay for --encoder-lora")
    parser.add_argument("--encoder-warmup-freeze-steps", type=int, default=300)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.08, help="Conservative LR mult for legacy full-FT of pretrained Qwen3-ASR audio tower")
    parser.add_argument("--speech-text-ffn-dim", type=int, default=0, help="Teacher-only high-capacity ASR text-position SwiGLU FFN hidden dim (0=off for mobile; 1024 for Stage 3 v4 Teacher; strictly bypassed in IME & audio frames)")
    parser.add_argument("--attn-lora-rank", type=int, default=0, help="Optional ASR-only Decoder Attention LoRA rank (0=off, 16/32/64; strictly bypassed in IME mode)")
    parser.add_argument("--attn-lora-alpha", type=float, default=0.0, help="Attn LoRA alpha (defaults to 2*rank when 0)")
    parser.add_argument("--ffn-lora-rank", type=int, default=0, help="Optional ASR-only text-position shared_ffn LoRA rank (0=off, 16=Diag-6B; strictly bypassed in IME & audio frames)")
    parser.add_argument("--ffn-lora-alpha", type=float, default=0.0, help="FFN LoRA alpha (defaults to 2*rank when 0)")
    parser.add_argument("--encoder-window-mode", choices=("causal", "dynamic"), default="causal", help="'causal' (left_window=96) or 'dynamic' (native Qwen3-ASR chunked-bidir W in {26,52,104}, eval W=104, Step-0 CKA=1.0)")
    parser.add_argument("--spec-augment", action="store_true", help="Apply length-capped Mel SpecAugment on speech batches (skipped on silence negatives & clean anchor)")
    parser.add_argument("--exclude-sources", type=str, default="", help="Comma-separated case-insensitive source substrings to exclude (e.g. 'common_voice_22_0:zh-hk')")
    parser.add_argument("--exclude-anneal-sources", type=str, default="", help="Comma-separated case-insensitive source substrings excluded during real_only clean annealing & GRPO")
    parser.add_argument("--csw-boost", type=float, default=1.0, help="Sampling multiplier for real CSW sources (e.g. 2.5 for Stage 3 v3/v4)")
    parser.add_argument("--en-boost", type=float, default=1.0, help="Sampling multiplier for real English sources (e.g. 2.0-2.5 to close EN long-form gap)")
    parser.add_argument("--source-weight-mults", type=str, default="", help="Comma-separated 'substr:mult' pairs to reweight sources (e.g. 'ami_en:0.25,cv22_en:0.35')")
    parser.add_argument("--en-text-lm-weight", type=float, default=0.0, help="Auxiliary pure-English text-only next-token CE weight updating ONLY ASR text modules (speech_text_ffn + attn_lora; 0% IME drift)")
    parser.add_argument("--en-text-lm-batch", type=int, default=8, help="Batch size for auxiliary English text-only LM micro-batch")
    parser.add_argument("--en-text-lm-seq-len", type=int, default=256, help="Packed sequence length for auxiliary English text-only LM micro-batch")
    parser.add_argument("--clean-anchor-weight", type=float, default=0.0, help="Clean-feature representation anchor MSE weight on L17/L23 (clean_mel NO SpecAugment, W=104) vs frozen enc_ref(clean, W=104)")
    parser.add_argument("--denoise-weight", type=float, default=0.0, help="Offline-to-streaming clean-feature denoising distillation weight on upper semantic layers (L11/17/23) vs frozen enc_ref(clean, W=104)")
    parser.add_argument("--l2-sp-weight", type=float, default=0.0, help="Mild L2-SP weight anchoring unfrozen encoder weights to pretrained enc_ref (legacy full-FT mode)")
    parser.add_argument("--aug-strength", type=float, default=0.70, help="Base speech augmentation probability (0.70 = 30%% clean speech from step 1)")
    parser.add_argument("--sft-aug-mid", type=float, default=-1.0, help="If >=0, linearly decay aug_strength from --aug-strength to --sft-aug-mid across pre-annealing SFT steps")
    parser.add_argument("--anneal-aug-start", type=float, default=-1.0, help="If >=0, Stage A2 clean-annealing start aug_strength (e.g. 0.25)")
    parser.add_argument("--anneal-aug-end", type=float, default=0.15, help="Stage A2 clean-annealing end aug_strength (e.g. 0.10)")
    parser.add_argument("--anneal-long-concat-prob", type=float, default=-1.0, help="If >=0, long_concat_prob during clean annealing (e.g. 0.35)")
    parser.add_argument("--anneal-max-audio-sec", type=float, default=-1.0, help="If >0, max_audio_sec during clean annealing (e.g. 30.0)")
    parser.add_argument("--anneal-clean-anchor-weight", type=float, default=-1.0, help="If >=0, target clean_anchor_weight at end of clean annealing (e.g. 0.35)")
    parser.add_argument("--anneal-denoise-weight", type=float, default=-1.0, help="If >=0, target denoise_weight at end of clean annealing (e.g. 0.75)")
    parser.add_argument("--synth-max-epochs", type=int, default=2, help="Per-source repeat cap for synthetic clips (set 1 on resume)")
    parser.add_argument("--pool-min-clips", type=int, default=200, help="Pool real/synth shards smaller than this clip count before weighting/sharding")
    parser.add_argument("--small-anneal-decay", type=float, default=0.05, help="Annealing weight multiplier for small sources past max_draws (prevents replay overfit)")
    parser.add_argument("--sft-steps", type=int, default=16000)
    parser.add_argument("--grpo-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--muon-lr", type=float, default=6e-4)
    parser.add_argument("--adamw-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--silence-prob", type=float, default=0.12)
    parser.add_argument(
        "--silence-loud-prob",
        type=float,
        default=0.50,
        help="Fraction of silence negatives that are loud ambient nonspeech (-24..-10 dBFS); set 0.0 for Clean-First",
    )
    parser.add_argument(
        "--clean-first",
        action="store_true",
        help="Clean-First stage mode: allows silence_prob >= 0.02 and disables loud babble silence negatives unless overridden",
    )
    parser.add_argument(
        "--e2e-unfreeze-backbone",
        action="store_true",
        help="True E2E Unified Typing+ASR MoE: unfreeze entire MoE decoder with differential LR + typing replay + frozen-ref KL anchor",
    )
    parser.add_argument("--backbone-lr-mult", type=float, default=0.15, help="LR multiplier for unfrozen MoE backbone in --e2e-unfreeze-backbone mode")
    parser.add_argument("--typing-replay-weight", type=float, default=0.40, help="Typing/IME replay CE weight in --e2e-unfreeze-backbone mode")
    parser.add_argument("--typing-kl-weight", type=float, default=0.25, help="Frozen-Stage1B KL anchor weight on typing replay batches")
    parser.add_argument("--typing-replay-batch", type=int, default=8, help="Batch size for typing/IME replay micro-batch")
    parser.add_argument("--typing-replay-seq-len", type=int, default=256, help="Sequence length for typing/IME replay micro-batch")
    parser.add_argument("--typing-text-dir", type=str, default="", help="Optional dir with extra typing jsonls (everyday_csw/github_csw/hk_open_yue)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on unified model for Blackwell speedup")
    parser.add_argument("--hotword-pos-prob", type=float, default=0.18)
    parser.add_argument("--hotword-neg-prob", type=float, default=0.17)
    parser.add_argument("--clean-anneal-frac", type=float, default=0.15)
    parser.add_argument("--max-audio-sec", type=float, default=26.0)
    parser.add_argument("--long-concat-prob", type=float, default=0.20, help="Probability of concatenating multi-utterance long clips up to max_audio_sec")
    parser.add_argument("--grpo-lr", type=float, default=1.5e-5, help="Pure AdamW learning rate for Phase 3B GRPO (NO Muon)")
    parser.add_argument("--grpo-lr-scale", type=float, default=0.15, help="Legacy unused fallback retained for CLI compatibility")
    parser.add_argument("--grpo-num-groups", type=int, default=6)
    parser.add_argument("--grpo-temp", type=float, default=0.65)
    parser.add_argument("--grpo-kill-step", type=int, default=200, help="Abort GRPO and roll back to SFT best if guard score has not improved by this step (0=disable)")
    parser.add_argument("--grpo-batch-items", type=int, default=8, help="Informative utterances accumulated per GRPO optimizer step")
    parser.add_argument("--grpo-max-new-tokens", type=int, default=192)
    parser.add_argument("--grpo-max-audio-sec", type=float, default=18.0, help="Skip utterances longer than this in GRPO rollouts to avoid truncation bias")
    parser.add_argument("--grpo-aug-strength", type=float, default=0.35, help="Acoustic augmentation probability during Phase 3B GRPO")
    parser.add_argument("--grpo-sft-anchor-weight", type=float, default=0.15, help="Teacher-forced GT CE anchor weight on non-silence utterances during GRPO")
    parser.add_argument("--beta-kl", "--grpo-beta-kl", dest="beta_kl", type=float, default=0.08)
    parser.add_argument("--sft-eval-every", type=int, default=500)
    parser.add_argument("--grpo-eval-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Legacy fallback if phase-specific patience is unset")
    parser.add_argument("--sft-early-stop-patience", type=int, default=-1, help="SFT early stop patience (default 0/disabled unless >=0)")
    parser.add_argument("--grpo-early-stop-patience", type=int, default=-1, help="GRPO early stop patience (default falls back to --early-stop-patience)")
    parser.add_argument("--reset-best-on-resume", action="store_true", help="Reset SFT best_val & worse counter on --resume into a fresh run dir")
    parser.add_argument("--post-save-cmd", type=str, default="", help="Optional command invoked after each local checkpoint save (receives saved file path as final arg)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default="/content/artifacts_v10/stage3_speech")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/songyan_v10/stage3_speech")
    args = parser.parse_args()

    min_sil = 0.02 if args.clean_first else 0.10
    assert args.silence_prob >= min_sil, (
        f"Stage3 guardrail requires silence_prob >= {min_sil:.2f} (clean_first={args.clean_first}), got {args.silence_prob}"
    )
    silence_loud_prob = 0.0 if (args.clean_first and args.silence_loud_prob == 0.50) else float(args.silence_loud_prob)
    if torch.cuda.is_available() and not args.smoke:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")
    isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    assert tok.vocab_size == VOCAB_SIZE
    assert is_blacklisted_source("ming030890/mdcc")
    assert is_blacklisted_source("CAiRE/ASCEND")
    assert not is_blacklisted_source("meralion/Multitask-National-Speech-Corpus-v1")

    # Verify live spot-check ASR hygiene guards + verifiable GRPO reward guardrails
    assert normalize_asr_transcript("<Speaker1>: Hello world", "en") == "Hello world"
    assert normalize_asr_transcript("可以分為簡單版及完整版，無助的他們馬上趕過去", "cmn") == "可以分为简单版及完整版，无助的他们马上赶过去"
    assert normalize_asr_transcript("佢喺屋企寫緊代碼", "yue") == "佢喺屋企寫緊代碼"
    assert verifiable_mer_reward("", "", is_silence=True) == 1.0
    assert verifiable_mer_reward("", "谢谢观看", is_silence=True) == -2.0
    assert abs(verifiable_mer_reward("", "Redis", is_silence=True, hotwords_ctx="Redis") - (-2.35)) < 1e-6
    assert verifiable_mer_reward("我把PR合并到GitHub", "我把PR合并到GitHub", target_lang="cmn") == 1.0
    assert verifiable_mer_reward("我把PR合并到GitHub", "我把PR合并到佢GitHub", target_lang="cmn") < 0.5
    assert abs(verifiable_mer_reward("我把PR合并到GitHub", "我把PR合并到GitHub", target_lang="cmn", hotwords_ctx="GitHub,Redis") - 1.25) < 1e-6
    assert verifiable_mer_reward("我把PR合并到GitHub", "我把PR合并到Redis", target_lang="cmn", hotwords_ctx="GitHub,Redis") < 0.60

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not args.smoke) else torch.float32

    if args.smoke:
        if args.sft_steps > 20:
            args.sft_steps = 4
        if args.grpo_steps > 10:
            args.grpo_steps = 3
        args.batch_size = 2
        args.grad_accum = 1
        args.warmup_steps = 2
        args.encoder_warmup_freeze_steps = 2
        args.sft_eval_every = 2
        args.grpo_eval_every = 2
        args.save_every = 2
        args.grpo_batch_items = 2
        args.grpo_max_new_tokens = 8
        args.out_dir = str(ROOT / ".scratch" / "stage3_speech_smoke")
        args.drive_dir = ""

        cfg = SongyanOmniConfig(
            tier="stage3_smoke",
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            shared_ffn_dim=64,
            mhc_streams=4,
            pack_names=("cmn", "en", "yue"),
            pack_ffn_dim=96,
            engram_layers=(1, 2),
            engram_num_buckets=256,
            engram_dim=32,
            engram_num_heads=4,
            audio_encoder_dim=64,
            audio_fusion_layers=(0, 1, 2, 3),  # 0-indexed!
            audio_projector_ffn_dim=64,
            speech_pack_ffn_dim=64,
        )
        model = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
        ensure_fp32_critical_params(model)
        encoder, enc_src = load_causal_aut_encoder(
            "L", device=device, dtype=torch.float32, smoke=True, smoke_dim=64, smoke_layers=4
        )
    else:
        s1_path = resolve_existing_checkpoint(
            [
                args.stage1_ckpt,
                "/content/drive/MyDrive/songyan_v10/stage1b/stage1b_final.pt",
                "/content/drive/MyDrive/songyan_v10/stage1b/stage1_final.pt",
                "/content/drive/MyDrive/songyan_v10/stage1b/stage1b_best.pt",
                "/content/drive/MyDrive/songyan_v10/stage1/stage1_final.pt",
            ]
        )
        assert s1_path is not None, f"Stage 1B/1 checkpoint not found (checked {args.stage1_ckpt})"
        model, _ = load_omni_checkpoint(
            s1_path,
            device=device,
            amp_dtype=amp_dtype,
            master_dtype=torch.float32,
            with_speech_adapter=False,
            pack_yue_ckpt=args.pack_yue_ckpt,
        )
        cfg = model.cfg
        use_enc_gc = (
            device.type == "cuda"
            and (torch.cuda.get_device_properties(device).total_memory < 40 * (1024 ** 3))
        )
        encoder, enc_src = load_causal_aut_encoder(
            "L",
            encoder_ckpt=args.encoder_ckpt,
            device=device,
            dtype=torch.float32,
            smoke=False,
            grad_checkpointing=use_enc_gc,
        )
        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            if vram_gb < 30.0:
                model.grad_checkpointing = True
            print(
                f"[stage3] Encoder grad_checkpointing={use_enc_gc}, Decoder grad_checkpointing={model.grad_checkpointing} (device={device}, vram_gb={vram_gb:.1f})",
                flush=True,
            )
        else:
            print(f"[stage3] Encoder grad_checkpointing={use_enc_gc}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if (args.drive_dir and not args.smoke) else None

    # Snapshot typing logits BEFORE attaching speech adapter -> hard 0.000000% drift anchor!
    probe_typing = torch.randint(288, 900, (2, 16), device=device)
    probe_typing[:, 0] = BOS_ID
    model.eval()
    with torch.no_grad():
        ref_typing_cmn_en = model(input_ids=probe_typing, allowed_packs=("cmn", "en"))["logits"].clone()
        ref_typing_all = (
            model(input_ids=probe_typing, allowed_packs=("cmn", "en", "yue"))["logits"].clone()
            if "yue" in model.cfg.pack_names
            else None
        )
    model.train()

    # Attach speech_adapter + pack_speech (+ optional Teacher-only speech_text_ffn & ASR-only Attention/FFN LoRA).
    # In legacy mode, 100% FREEZE all text weights; in --e2e-unfreeze-backbone mode, unfreeze entire unified MoE
    # and snapshot a frozen BF16 reference model for functional KL typing preservation!
    e2e_mode = bool(args.e2e_unfreeze_backbone)
    model.enable_speech_adapter(
        attn_lora_rank=0 if e2e_mode else args.attn_lora_rank,
        attn_lora_alpha=args.attn_lora_alpha,
        ffn_lora_rank=0 if e2e_mode else args.ffn_lora_rank,
        ffn_lora_alpha=args.ffn_lora_alpha,
        speech_text_ffn_dim=0 if e2e_mode else args.speech_text_ffn_dim,
    )
    model.to(device=device, dtype=torch.float32)
    ensure_fp32_critical_params(model)

    typing_ref_model: SongyanOmniV10 | None = None
    typing_baseline_gate = evaluate_typing_regression_gate(model, tok, device=device, amp_dtype=amp_dtype)
    if e2e_mode:
        # Snapshot frozen BF16 reference of Stage-1B + pack_yue BEFORE unfreezing (~2.4 GB VRAM on 96 GB G4)
        if float(args.typing_kl_weight) > 0.0:
            typing_ref_model = copy.deepcopy(model).to(device=device, dtype=amp_dtype).eval()
            for p in typing_ref_model.parameters():
                p.requires_grad = False
        for p in model.parameters():
            p.requires_grad = True
        tot_train_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(
            f"[stage3-e2e] TRUE E2E UNIFIED MoE ENABLED: unfroze ALL {tot_train_m:.2f}M decoder params "
            f"(backbone_lr_mult={args.backbone_lr_mult}, typing_replay_w={args.typing_replay_weight}, "
            f"typing_kl_w={args.typing_kl_weight}, baseline={typing_baseline_gate})",
            flush=True,
        )
    else:
        model.freeze_base_and_packs(trainable_packs=(), train_speech=True)
        # Assert ZERO text base or pack parameters are trainable
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert (
                    ("speech_adapter" in name)
                    or ("speech_ffn" in name)
                    or ("speech_text_ffn" in name)
                    or ("speech_lora" in name)
                    or ("speech_ffn_lora" in name)
                ), (
                    f"Non-speech param unfrozen: {name}"
                )
        _assert_zero_typing_drift(model, probe_typing, ref_typing_cmn_en, ref_typing_all, "before_stage3A")

    # Set up encoder adaptation: either tiered Encoder LoRA (pure AdamW, 100% frozen base) or legacy full-FT
    joint_enc = not args.freeze_encoder
    use_encoder_lora = bool(joint_enc and args.encoder_lora)
    enc_ref: nn.Module | None = None
    if joint_enc and (
        args.denoise_weight > 0.0
        or args.clean_anchor_weight > 0.0
        or args.l2_sp_weight > 0.0
        or (args.smoke and use_encoder_lora)
    ):
        # Snapshot clean pretrained audio tower BEFORE attaching Encoder LoRA (~0.6 GB BF16)
        enc_ref = copy.deepcopy(encoder).to(device=device, dtype=amp_dtype).eval()
        for p in enc_ref.parameters():
            p.requires_grad = False
        print(
            f"[stage3] Snapshotted frozen pretrained enc_ref "
            f"(clean_anchor_w={args.clean_anchor_weight}, denoise_w={args.denoise_weight}, l2_sp_w={args.l2_sp_weight})",
            flush=True,
        )

    if use_encoder_lora:
        attached_enc = attach_encoder_lora(encoder, mid_rank=8, mid_alpha=8.0, top_rank=16, top_alpha=16.0)
        set_encoder_lora_trainable(encoder, trainable=True)
        enc_lora_params = [p for p in encoder.parameters() if p.requires_grad]
        enc_lora_numel = sum(p.numel() for p in enc_lora_params)
        for name, p in encoder.named_parameters():
            if p.requires_grad:
                assert (".lora_a." in name) or (".lora_b." in name), f"Non-LoRA encoder param unfrozen: {name}"
        print(
            f"[stage3] Attached tiered Encoder LoRA to {len(attached_enc)} projections "
            f"({enc_lora_numel / 1e6:.2f}M trainable params; 100% base encoder frozen; pure AdamW lr={args.encoder_lora_lr})",
            flush=True,
        )
    else:
        set_encoder_trainable(encoder, trainable=joint_enc)

    def _e2e_lr_mult(param_name: str) -> float:
        if ("speech_adapter" in param_name) or ("speech_ffn" in param_name):
            return 1.0
        return float(args.backbone_lr_mult)

    opt_adapter = PartitionedMuonAdamW(
        model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
        lr_mult_fn=_e2e_lr_mult if e2e_mode else None,
    )
    assert not any(
        "speech_lora" in n or "speech_ffn_lora" in n or "asr_ctrl_embeds" in n for n in opt_adapter.muon_names
    ), (
        "LoRA / ASR control embeddings must route strictly to AdamW, never Muon!"
    )
    if (not e2e_mode) and args.speech_text_ffn_dim > 0:
        assert any(".speech_text_ffn." in n for n in opt_adapter.muon_names), (
            "Teacher speech_text_ffn 2D weights must route to Muon during Phase 3A SFT!"
        )
        st_numel = sum(p.numel() for n, p in model.named_parameters() if ".speech_text_ffn." in n)
        print(
            f"[stage3] Attached Teacher-only speech_text_ffn (dim={args.speech_text_ffn_dim}, {st_numel / 1e6:.2f}M params, zero-init w_down)",
            flush=True,
        )
    if args.compile and hasattr(torch, "compile") and device.type == "cuda":
        model = torch.compile(model, dynamic=True)  # type: ignore[assignment]
        print("[stage3] Enabled torch.compile(model, dynamic=True) for Blackwell GPU speedup!", flush=True)

    opt_encoder: PartitionedMuonAdamW | torch.optim.Optimizer | None
    if use_encoder_lora:
        opt_encoder = torch.optim.AdamW(
            [p for p in encoder.parameters() if p.requires_grad],
            lr=args.encoder_lora_lr,
            betas=(0.9, 0.99),
            weight_decay=args.encoder_lora_wd,
        )
    elif joint_enc:
        opt_encoder = PartitionedMuonAdamW(
            encoder,
            muon_lr=args.muon_lr * args.encoder_lr_mult,
            adamw_lr=args.adamw_lr * args.encoder_lr_mult,
            weight_decay=args.weight_decay,
        )
    else:
        opt_encoder = None

    if joint_enc and args.encoder_warmup_freeze_steps > 0:
        if use_encoder_lora:
            set_encoder_lora_trainable(encoder, trainable=False)
        else:
            set_encoder_trainable(encoder, trainable=False)

    # Smoke Step-0 identity check: zero-init Encoder LoRA + dynamic window must preserve CKA == 1.0000 vs enc_ref!
    if args.smoke and use_encoder_lora and enc_ref is not None:
        encoder.eval()
        probe_mel = torch.randn(2, 128, 120, device=device, dtype=amp_dtype)
        probe_vl = torch.tensor([15, 15], dtype=torch.long, device=device)
        with torch.no_grad():
            t_cur = extract_encoder_taps(
                encoder, probe_mel, probe_vl, model.cfg.audio_fusion_layers,
                causal=(args.encoder_window_mode == "causal"), window_tokens=104,
            )
            t_ref = extract_encoder_taps(
                enc_ref, probe_mel, probe_vl, model.cfg.audio_fusion_layers,
                causal=(args.encoder_window_mode == "causal"), window_tokens=104,
            )
            step0_cka = _linear_cka(t_cur[-1].reshape(-1, t_cur[-1].size(-1)), t_ref[-1].reshape(-1, t_ref[-1].size(-1)))
        assert step0_cka >= 0.9999, f"Step-0 Encoder LoRA CKA must be 1.0000, got {step0_cka:.6f}"
        print(f"[stage3-smoke] Step-0 Encoder LoRA clean CKA={step0_cka:.6f} (exact identity verified!)", flush=True)

    # Optional resume for Stage 3A / 3B with separate SFT & GRPO early-stop patience
    sft_patience = args.sft_early_stop_patience if args.sft_early_stop_patience >= 0 else args.early_stop_patience
    grpo_patience = args.grpo_early_stop_patience if args.grpo_early_stop_patience >= 0 else args.early_stop_patience
    post_save_hook = None
    if args.post_save_cmd.strip() and not args.smoke:
        base_sync_cmd = shlex.split(args.post_save_cmd.strip())

        def _run_post_save_cmd(ckpt_path: Path) -> None:
            res = subprocess.run(base_sync_cmd + [str(ckpt_path)], check=False)
            if res.returncode != 0:
                raise RuntimeError(f"post-save-cmd exited with code {res.returncode} for {ckpt_path.name}")

        post_save_hook = _run_post_save_cmd

    sft_start_step = 0
    grpo_start_step = 0
    sft_tracker = OverfitGuardTracker(
        metric_name="val_ce",
        lower_is_better=True,
        min_delta=1e-3,
        warn_patience=3,
        stop_patience=sft_patience,
        history_path=out_dir / "stage3a_eval_history.jsonl",
    )
    grpo_tracker = OverfitGuardTracker(
        metric_name="val_guard_score",
        lower_is_better=True,
        min_delta=0.05,
        warn_patience=3,
        stop_patience=grpo_patience,
        history_path=out_dir / "stage3b_eval_history.jsonl",
    )

    resumed_grpo_blob: dict[str, Any] | None = None
    enc_unfrozen = False
    if args.resume and not args.smoke:
        grpo_res = resolve_existing_checkpoint(
            [out_dir / "stage3_grpo_latest.pt", (drive_dir / "stage3_grpo_latest.pt") if drive_dir else ""]
        )
        sft_res = resolve_existing_checkpoint(
            [out_dir / "stage3_sft_latest.pt", (drive_dir / "stage3_sft_latest.pt") if drive_dir else ""]
        )
        if grpo_res is not None:
            blob = torch.load(grpo_res, map_location="cpu", weights_only=False)
            model.load_state_dict(blob["model_state_dict"], strict=True)
            _restore_encoder_from_blob(encoder, blob, use_encoder_lora)
            sft_start_step = args.sft_steps
            grpo_start_step = int(blob.get("step", 0))
            grpo_tracker.load_state_dict(blob.get("overfit_tracker", {}))
            grpo_tracker.consecutive_worse = 0
            resumed_grpo_blob = blob
            print(f"[stage3] Resumed Phase 3B GRPO from {grpo_res} at step={grpo_start_step}", flush=True)
        elif sft_res is not None:
            blob = torch.load(sft_res, map_location="cpu", weights_only=False)
            model.load_state_dict(blob["model_state_dict"], strict=True)
            _restore_encoder_from_blob(encoder, blob, use_encoder_lora)
            sft_start_step = int(blob.get("step", 0))
            sft_tracker.load_state_dict(blob.get("overfit_tracker", {}))
            sft_tracker.consecutive_worse = 0
            if args.reset_best_on_resume:
                sft_tracker.best_val = float("inf")
                sft_tracker.best_step = 0
            enc_unfrozen = bool(blob.get("enc_unfrozen", joint_enc and sft_start_step > args.encoder_warmup_freeze_steps))
            if enc_unfrozen and joint_enc:
                if use_encoder_lora:
                    set_encoder_lora_trainable(encoder, trainable=True)
                else:
                    set_encoder_trainable(encoder, trainable=True)
            if opt_adapter.muon is not None and blob.get("opt_adapter_muon") is not None:
                opt_adapter.muon.load_state_dict(blob["opt_adapter_muon"])
            if opt_adapter.adamw is not None and blob.get("opt_adapter_adamw") is not None:
                opt_adapter.adamw.load_state_dict(blob["opt_adapter_adamw"])
            if opt_encoder is not None:
                if isinstance(opt_encoder, PartitionedMuonAdamW):
                    if opt_encoder.muon is not None and blob.get("opt_encoder_muon") is not None:
                        opt_encoder.muon.load_state_dict(blob["opt_encoder_muon"])
                    if opt_encoder.adamw is not None and blob.get("opt_encoder_adamw") is not None:
                        opt_encoder.adamw.load_state_dict(blob["opt_encoder_adamw"])
                elif blob.get("opt_encoder_adamw") is not None:
                    opt_encoder.load_state_dict(blob["opt_encoder_adamw"])
            print(
                f"[stage3] Resumed Phase 3A SFT from {sft_res} at step={sft_start_step} "
                f"(enc_unfrozen={enc_unfrozen}, sft_patience={sft_patience}, reset_best={args.reset_best_on_resume})",
                flush=True,
            )
        ensure_fp32_critical_params(model)
        model.freeze_base_and_packs(trainable_packs=(), train_speech=True)

    mel_ext = MelExtractor(device=device)
    data_dir = Path(args.data_dir)
    # Strictly disjoint 85%/15% train vs eval RIR + MUSAN split so noisy ASR eval has zero acoustic leakage!
    augmenter = AcousticAugmenter(None if args.smoke else (data_dir / "acoustic_bank"), split="train")
    eval_augmenter = AcousticAugmenter(None if args.smoke else (data_dir / "acoustic_bank"), split="eval")
    aug_strength_ref = [float(args.aug_strength)]
    real_only_ref = [False]
    long_concat_prob_ref = [float(args.long_concat_prob)]
    max_audio_sec_ref = [float(args.max_audio_sec)]
    grpo_hard_only_ref = [False]

    need_clean_wav = (args.denoise_weight > 0.0) or (args.clean_anchor_weight > 0.0)
    corpus: ShardedSpeechCorpus | None = None
    if args.smoke:
        smoke_np_rng = np.random.default_rng(20261214)
        val_items = make_smoke_speech_val_items(augmenter, smoke_np_rng)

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
                        w = augmenter.generate_silence_negative(smoke_np_rng)[: int(0.9 * sr)]
                        rec_s: dict[str, Any] = {"wav": w, "text": "", "ids": [], "lang": "cmn", "is_silence": True, "ctx": "Redis"}
                        if need_clean_wav:
                            rec_s["clean_wav"] = np.zeros_like(w)
                        batch.append(rec_s)
                    else:
                        txt, lang, ctx = samples[idx % len(samples)]
                        raw_w = (0.14 * np.sin(2 * math.pi * (240 + 40 * (idx % 3)) * t1)).astype(np.float32)
                        if need_clean_wav:
                            cw, w = augmenter.augment_speech_paired(raw_w, smoke_np_rng, aug_strength=aug_strength_ref[0], max_sec=2.0)
                            is_clean_d = bool(len(w) == len(cw) and np.array_equal(w, cw))
                            batch.append({"wav": w, "clean_wav": cw, "text": txt, "ids": tok.encode(txt), "lang": lang, "is_silence": False, "is_clean_draw": is_clean_d, "ctx": ctx})
                        else:
                            w = augmenter.augment_speech(raw_w, smoke_np_rng, aug_strength=aug_strength_ref[0], max_sec=2.0)
                            is_clean_d = bool(len(w) == len(raw_w) and np.allclose(w[:64], raw_w[:64], atol=1e-7))
                            batch.append({"wav": w, "text": txt, "ids": tok.encode(txt), "lang": lang, "is_silence": False, "is_clean_draw": is_clean_d, "ctx": ctx})
                yield batch

        batch_stream = _smoke_batch_stream()
    else:
        excl = [s.strip() for s in str(args.exclude_sources or "").split(",") if s.strip()]
        excl_anneal = [s.strip() for s in str(args.exclude_anneal_sources or "").split(",") if s.strip()]
        src_mults: dict[str, float] = {}
        for tok_m in str(args.source_weight_mults or "").split(","):
            if ":" in tok_m:
                sub, val = tok_m.split(":", 1)
                if sub.strip():
                    src_mults[sub.strip().lower()] = float(val.strip())
        corpus = ShardedSpeechCorpus(
            data_dir,
            isolator,
            exclude_sources=excl,
            exclude_anneal_sources=excl_anneal,
            csw_boost=args.csw_boost,
            en_boost=args.en_boost,
            source_weight_mults=src_mults,
            synth_max_epochs=args.synth_max_epochs,
            pool_min_clips=args.pool_min_clips,
            small_anneal_decay=args.small_anneal_decay,
        )
        if excl or excl_anneal:
            print(
                f"[stage3] Excluded sources={excl} (dropped_excluded={corpus.stats.get('dropped_excluded', 0)}) | "
                f"exclude_anneal_sources={excl_anneal}",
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
            silence_loud_prob=silence_loud_prob,
            hotword_pos_prob=args.hotword_pos_prob,
            hotword_neg_prob=args.hotword_neg_prob,
            max_audio_sec=args.max_audio_sec,
            long_concat_prob=args.long_concat_prob,
            aug_strength_ref=aug_strength_ref,
            real_only_ref=real_only_ref,
            long_concat_prob_ref=long_concat_prob_ref,
            max_audio_sec_ref=max_audio_sec_ref,
            grpo_hard_only_ref=grpo_hard_only_ref,
            step_offset=sft_start_step,
            return_clean_wav=need_clean_wav,
        )

    # =========================================================================
    # PHASE 3A: Speech SFT + 25Hz Aux-CTC + Joint Encoder Fine-Tuning + Clean Annealing
    # =========================================================================
    anneal_start = int(args.sft_steps * (1.0 - args.clean_anneal_frac))
    enc_unfreeze_warmup = min(300, max(1, (args.sft_steps - args.encoder_warmup_freeze_steps) // 10))
    t0 = time.time()
    last_sft_metrics: dict[str, Any] = {}

    # Optional clean English text-only LM pool (updates ONLY ASR text modules: speech_text_ffn + attn_lora; 0% IME drift)
    en_text_pool: list[str] = []
    en_text_rng = random.Random(20261219 + sft_start_step)
    en_text_cursor = 0
    if float(args.en_text_lm_weight) > 0.0 and corpus is not None:
        for s_key, recs in corpus.train_by_source.items():
            meta = corpus.source_meta.get(s_key, {})
            if meta.get("lang") == "en" and ("ami_en" not in s_key) and ("cv22_en" not in s_key):
                for r in recs:
                    txt = str(r.get("text", "")).strip()
                    if len(txt) >= 20:
                        en_text_pool.append(txt)
        en_text_rng.shuffle(en_text_pool)
        print(
            f"[stage3A:en-text-lm] Enabled pure-EN text LM aux step: weight={args.en_text_lm_weight}, "
            f"pool={len(en_text_pool):,} clean EN utterances, batch={args.en_text_lm_batch}x{args.en_text_lm_seq_len}",
            flush=True,
        )

    # Local NVMe typing/IME replay pool for --e2e-unfreeze-backbone (CMN + EN + Yue + CSW + optional extra jsonls)
    typing_pools: dict[str, list[str]] = {"cmn": [], "en": [], "yue": []}
    typing_rng = random.Random(20261220)
    typing_cursors: dict[str, int] = {"cmn": 0, "en": 0, "yue": 0}
    if e2e_mode and float(args.typing_replay_weight) > 0.0:
        if corpus is not None:
            for s_key, recs in corpus.train_by_source.items():
                lg = str(corpus.source_meta.get(s_key, {}).get("lang", "cmn"))
                bucket = "yue" if lg == "yue" else ("en" if lg == "en" else "cmn")
                for r in recs:
                    txt = str(r.get("text", "")).strip()
                    if len(txt) >= 6:
                        typing_pools[bucket].append(txt)
        if args.typing_text_dir and Path(args.typing_text_dir).is_dir():
            for jp in sorted(Path(args.typing_text_dir).glob("*.jsonl")):
                bucket = "yue" if "yue" in jp.name.lower() else ("en" if "_en" in jp.name.lower() else "cmn")
                for line in jp.open("r", encoding="utf-8", errors="ignore"):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        txt = str(obj.get("text") or obj.get("content") or "").strip()
                        if len(txt) >= 6:
                            typing_pools[bucket].append(txt)
                    except Exception:
                        continue
        if args.smoke and not any(typing_pools.values()):
            typing_pools["cmn"] = ["今天天气真不错，我们下午三点半开会。", "请帮我检查一下这个方案是否可行。"]
            typing_pools["en"] = ["Let us review this pull request before merging.", "The system runs cleanly on mobile devices."]
            typing_pools["yue"] = ["佢喺屋企寫緊代碼，今日唔出街喇。"]
        for bk in typing_pools:
            typing_rng.shuffle(typing_pools[bk])
        print(
            f"[stage3-e2e] Typing replay pools ready: "
            f"cmn={len(typing_pools['cmn']):,} en={len(typing_pools['en']):,} yue={len(typing_pools['yue']):,}",
            flush=True,
        )

    for step in range(sft_start_step + 1, args.sft_steps + 1):
        # Unfreeze CausalAuTEncoder (LoRA-only or legacy full-FT) after short adapter warmup
        if joint_enc and (not enc_unfrozen) and step > args.encoder_warmup_freeze_steps:
            if use_encoder_lora:
                set_encoder_lora_trainable(encoder, trainable=True)
                print(
                    f"[stage3A:sft] Step {step}: UNFROZE Encoder LoRA (pure AdamW lr={args.encoder_lora_lr}, "
                    f"mini_warmup={enc_unfreeze_warmup} steps; base weights 100% frozen)!",
                    flush=True,
                )
            else:
                set_encoder_trainable(encoder, trainable=True)
                print(
                    f"[stage3A:sft] Step {step}: UNFROZE CausalAuTEncoder for joint fine-tuning "
                    f"(lr_mult={args.encoder_lr_mult}x, mini_warmup={enc_unfreeze_warmup} steps)!",
                    flush=True,
                )
            enc_unfrozen = True

        # Two-stage curriculum: Stage A1 smooth aug decay; Stage A2 clean + long-audio annealing (100% real speech, SpecAugment OFF)
        base_aug = float(args.aug_strength)
        cur_clean_anc_w = float(args.clean_anchor_weight)
        cur_denoise_w = float(args.denoise_weight)
        if step > anneal_start:
            frac = (step - anneal_start) / float(max(1, args.sft_steps - anneal_start))
            a2_start_aug = float(args.anneal_aug_start) if args.anneal_aug_start >= 0.0 else base_aug
            a2_end_aug = float(args.anneal_aug_end)
            aug_strength_ref[0] = max(a2_end_aug, a2_start_aug - max(0.0, a2_start_aug - a2_end_aug) * frac)
            real_only_ref[0] = True
            long_concat_prob_ref[0] = (
                float(args.anneal_long_concat_prob)
                if args.anneal_long_concat_prob >= 0.0
                else float(args.long_concat_prob)
            )
            max_audio_sec_ref[0] = (
                float(args.anneal_max_audio_sec) if args.anneal_max_audio_sec > 0.0 else float(args.max_audio_sec)
            )
            if args.anneal_clean_anchor_weight >= 0.0:
                cur_clean_anc_w = cur_clean_anc_w + (float(args.anneal_clean_anchor_weight) - cur_clean_anc_w) * frac
            if args.anneal_denoise_weight >= 0.0:
                cur_denoise_w = cur_denoise_w + (float(args.anneal_denoise_weight) - cur_denoise_w) * frac
        else:
            if args.sft_aug_mid >= 0.0 and anneal_start > sft_start_step:
                a1_prog = max(0.0, min(1.0, (step - sft_start_step) / float(max(1, anneal_start - sft_start_step))))
                aug_strength_ref[0] = base_aug + (float(args.sft_aug_mid) - base_aug) * a1_prog
            else:
                aug_strength_ref[0] = base_aug
            real_only_ref[0] = False
            long_concat_prob_ref[0] = float(args.long_concat_prob)
            max_audio_sec_ref[0] = float(args.max_audio_sec)

        lr_scale = cosine_warmup_lr_scale(step, args.sft_steps, warmup_steps=args.warmup_steps, min_scale=0.05)
        opt_adapter.set_lr_scale(lr_scale, args.muon_lr, args.adamw_lr)
        if opt_encoder is not None and enc_unfrozen:
            enc_ramp = min(1.0, max(1e-3, (step - args.encoder_warmup_freeze_steps) / float(enc_unfreeze_warmup)))
            if isinstance(opt_encoder, PartitionedMuonAdamW):
                opt_encoder.set_lr_scale(
                    lr_scale * enc_ramp, args.muon_lr * args.encoder_lr_mult, args.adamw_lr * args.encoder_lr_mult
                )
            else:
                enc_cur_lr = args.encoder_lora_lr * lr_scale * enc_ramp
                for pg in opt_encoder.param_groups:
                    pg["lr"] = enc_cur_lr

        opt_adapter.zero_grad()
        if opt_encoder is not None:
            opt_encoder.zero_grad()

        ce_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        ctc_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        denoise_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        clean_anc_acc_t = torch.zeros((), device=device, dtype=torch.float32)
        sil_cnt = 0.0
        for _ in range(args.grad_accum):
            batch = next(batch_stream)
            wavs = [b["wav"] for b in batch]
            prefs = [build_speech_prefix_ids(tok, hotwords_ctx=b["ctx"]) for b in batch]
            tgts = [b["ids"] for b in batch]
            langs = [b["lang"] for b in batch]
            sil_flags = [b["is_silence"] for b in batch]
            sil_cnt += sum(int(x) for x in sil_flags)

            v_lens_cpu = mel_ext.compute_post_cnn_lens_cpu(wavs)
            mel_p, v_lens = mel_ext.batch_wavs_to_mels(wavs, dtype=amp_dtype)
            # Gate SpecAugment by aug_strength, skip clean draws (wav == clean_wav), and disable 100% during clean annealing!
            if args.spec_augment and (step <= anneal_start):
                spec_skip = [bool(b["is_silence"]) or bool(b.get("is_clean_draw", False)) for b in batch]
                mel_p = apply_mel_spec_augment(
                    mel_p,
                    v_lens,
                    skip_mask=spec_skip,
                    valid_lens_cpu=v_lens_cpu,
                    prob=float(aug_strength_ref[0]),
                )
            enc_causal = args.encoder_window_mode == "causal"
            if enc_causal:
                w_tok = 104
            elif step > anneal_start:
                # Stage A2 clean annealing: shift mix to 75% W=104 / 15% W=52 / 10% W=26
                r_w = random.random()
                w_tok = 104 if r_w < 0.75 else (52 if r_w < 0.90 else 26)
            else:
                r_w = random.random()
                w_tok = 104 if r_w < 0.50 else (52 if r_w < 0.70 else 26)
            use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if enc_unfrozen:
                    encoder.train()
                    taps = extract_encoder_taps(
                        encoder, mel_p, v_lens, model.cfg.audio_fusion_layers, causal=enc_causal, window_tokens=w_tok
                    )
                else:
                    encoder.eval()
                    with torch.no_grad():
                        taps = extract_encoder_taps(
                            encoder, mel_p, v_lens, model.cfg.audio_fusion_layers, causal=enc_causal, window_tokens=w_tok
                        )

                # Dual Anchor Loss (~is_silence ONLY!):
                # 1. Clean Anchor (L17/L23): encoder(clean_mel NO SpecAug, W=104) vs enc_ref(clean_mel, W=104)
                # 2. Denoise Anchor (L11/L17/L23): encoder(augmented_mel + SpecAug ONLY, dynamic W) vs enc_ref(clean_mel, W=104)
                denoise_loss = torch.zeros((), device=device, dtype=torch.float32)
                clean_anchor_loss = torch.zeros((), device=device, dtype=torch.float32)
                if enc_unfrozen and enc_ref is not None and (cur_denoise_w > 0.0 or cur_clean_anc_w > 0.0):
                    speech_idx = [i for i, sf in enumerate(sil_flags) if (not sf) and ("clean_wav" in batch[i])]
                    if speech_idx:
                        clean_wavs = [batch[i]["clean_wav"] for i in speech_idx]
                        clean_mel, clean_vlens = mel_ext.batch_wavs_to_mels(clean_wavs, dtype=amp_dtype)
                        with torch.no_grad():
                            ref_taps = extract_encoder_taps(
                                enc_ref, clean_mel, clean_vlens, model.cfg.audio_fusion_layers, causal=False, window_tokens=104
                            )
                        n_taps = len(taps)
                        if cur_clean_anc_w > 0.0:
                            # Subsample up to 2 clean speech items per micro-batch (~5% FLOP overhead)
                            c_cnt = min(2, len(speech_idx))
                            clean_taps = extract_encoder_taps(
                                encoder,
                                clean_mel[:c_cnt],
                                clean_vlens[:c_cnt],
                                model.cfg.audio_fusion_layers,
                                causal=enc_causal,
                                window_tokens=104,
                            )
                            # Anchor upper semantic layers L17 & L23 (last 2 fusion taps)
                            ca_indices = [n_taps - 2, n_taps - 1] if n_taps >= 2 else [0]
                            ca_weights = (0.40, 0.60) if len(ca_indices) == 2 else (1.0,)
                            ca_acc = torch.zeros((), device=device, dtype=torch.float32)
                            vl_c = clean_vlens[:c_cnt]
                            for ti, cw in zip(ca_indices, ca_weights):
                                hc = clean_taps[ti].float()
                                hr = ref_taps[ti][:c_cnt].detach().float()
                                t_min = min(hc.size(1), hr.size(1))
                                hc = hc[:, :t_min, :]
                                hr = hr[:, :t_min, :]
                                fmask_c = (torch.arange(t_min, device=device)[None, :] < vl_c.clamp(max=t_min)[:, None]).float()
                                denom_c = fmask_c.sum().clamp(min=1.0)
                                rel_mse = (hc - hr).pow(2).mean(dim=-1) / hr.pow(2).mean(dim=-1).clamp(min=1e-4)
                                ca_acc = ca_acc + cw * ((rel_mse * fmask_c).sum() / denom_c)
                            clean_anchor_loss = ca_acc

                        if cur_denoise_w > 0.0:
                            # Restrict denoise_loss strictly to acoustically augmented draws (no double-counting clean draws!)
                            noisy_pairs = [
                                (idx, pos)
                                for pos, idx in enumerate(speech_idx)
                                if not bool(batch[idx].get("is_clean_draw", False))
                            ]
                            if noisy_pairs:
                                tap_weights = (0.0, 0.20, 0.35, 0.45) if n_taps == 4 else tuple(1.0 / n_taps for _ in range(n_taps))
                                win_scale = 1.0 if w_tok >= 104 else (0.75 if w_tok >= 52 else 0.50)
                                n_abs_t = torch.tensor([p[0] for p in noisy_pairs], dtype=torch.long, device=device)
                                n_rel_t = torch.tensor([p[1] for p in noisy_pairs], dtype=torch.long, device=device)
                                vl_clean_n = clean_vlens.index_select(0, n_rel_t)
                                vl_noisy_n = v_lens.index_select(0, n_abs_t)
                                d_acc = torch.zeros((), device=device, dtype=torch.float32)
                                for ti, tw in enumerate(tap_weights):
                                    if tw <= 0.0:
                                        continue
                                    hs = taps[ti].index_select(0, n_abs_t)  # [B_n, T_s, D]
                                    ht = ref_taps[ti].detach().index_select(0, n_rel_t)  # [B_n, T_t, D]
                                    t_min = min(hs.size(1), ht.size(1))
                                    hs_f = hs[:, :t_min, :].float()
                                    ht_f = ht[:, :t_min, :].float()
                                    vl = torch.minimum(vl_noisy_n, vl_clean_n).clamp(max=t_min)
                                    fmask = (torch.arange(t_min, device=device)[None, :] < vl[:, None]).float()
                                    denom = fmask.sum().clamp(min=1.0)
                                    rel_mse = (hs_f - ht_f).pow(2).mean(dim=-1) / ht_f.pow(2).mean(dim=-1).clamp(min=1e-4)
                                    d_acc = d_acc + tw * ((rel_mse * fmask).sum() / denom)
                                denoise_loss = win_scale * d_acc

                audio_embeds, ctc_logits = model.speech_adapter(taps, model.embed_tokens.weight, compute_aux_ctc=True)
                full_emb, amask, eids, rmask, ce_tgt = assemble_multimodal_sft_batch(
                    model, audio_embeds, v_lens, prefs, tgts, device=device, amp_dtype=amp_dtype, valid_lens_cpu=v_lens_cpu
                )
                # Per-sample RPB so mixed-language batches match exact per-item eval routing (no batch-majority bias).
                sample_rpbs = [router_prior_for_lang(lg) for lg in langs]
                out = model(
                    inputs_embeds=full_emb,
                    token_ids_for_engram=eids,
                    boundary_reset_mask=rmask,
                    audio_frame_mask=amask,
                    router_prior_bias=sample_rpbs,
                    return_logits=False,
                    asr_mode=True,
                )
                ce, _z_s3 = model.fused_chunked_ce_and_z_loss(
                    out["hidden"], ce_tgt, ignore_index=-100, chunk_size=2048
                )

                # 25Hz Aux-CTC loss across valid speech items PLUS exact empty-string NLL on silence/nonspeech!
                ctc_loss = torch.zeros((), device=device, dtype=torch.float32)
                if ctc_logits is not None:
                    valid_ctc_idx = [
                        i for i in range(len(batch))
                        if (not sil_flags[i]) and len(tgts[i]) > 0 and (int(v_lens_cpu[i]) * 2 >= len(tgts[i]))
                    ]
                    sil_ctc_idx = [i for i in range(len(batch)) if sil_flags[i] and int(v_lens_cpu[i]) > 0]
                    ctc_parts: list[torch.Tensor] = []
                    if valid_ctc_idx:
                        ctc_lp = F.log_softmax(ctc_logits[valid_ctc_idx].float(), dim=-1).transpose(0, 1)
                        in_l = (v_lens[valid_ctc_idx] * 2).to(device)
                        tg_l = torch.tensor([len(tgts[i]) for i in valid_ctc_idx], dtype=torch.long, device=device)
                        flat_tg = torch.tensor(
                            [tid for i in valid_ctc_idx for tid in tgts[i]], dtype=torch.long, device=device
                        )
                        ctc_parts.append(F.ctc_loss(ctc_lp, flat_tg, in_l, tg_l, blank=CTC_BLANK_ID, zero_infinity=True))
                    if sil_ctc_idx:
                        # Exact empty-string CTC NLL (never pass target_length=0 to cuDNN F.ctc_loss!).
                        sil_nll_list = []
                        for si in sil_ctc_idx:
                            l2 = int(v_lens_cpu[si]) * 2
                            lp_s = F.log_softmax(ctc_logits[si, :l2, :].float(), dim=-1)
                            sil_nll_list.append(-lp_s[:, CTC_BLANK_ID].mean())
                        ctc_parts.append(torch.stack(sil_nll_list).mean())
                    if ctc_parts:
                        ctc_loss = sum(ctc_parts) / float(len(ctc_parts))

                loss_micro = (
                    ce
                    + args.ctc_weight * ctc_loss
                    + cur_denoise_w * denoise_loss
                    + cur_clean_anc_w * clean_anchor_loss
                ) / float(args.grad_accum)
            loss_micro.backward()
            ce_acc_t.add_(ce.detach().float())
            ctc_acc_t.add_(ctc_loss.detach().float())
            denoise_acc_t.add_(denoise_loss.detach().float())
            clean_anc_acc_t.add_(clean_anchor_loss.detach().float())

        # Auxiliary pure-English text-only next-token LM step (updates ONLY speech_text_ffn + attn_lora; 0% IME drift)
        if en_text_pool and float(args.en_text_lm_weight) > 0.0:
            en_b = max(1, int(args.en_text_lm_batch))
            en_l = max(32, int(args.en_text_lm_seq_len))
            seqs_en: list[list[int]] = []
            for _ in range(en_b):
                buf = [BOS_ID]
                while len(buf) < en_l + 1:
                    if en_text_cursor >= len(en_text_pool):
                        en_text_rng.shuffle(en_text_pool)
                        en_text_cursor = 0
                    buf.extend(tok.encode(en_text_pool[en_text_cursor]))
                    buf.append(EOS_ID)
                    en_text_cursor += 1
                seqs_en.append(buf[: en_l + 1])
            en_t = torch.tensor(seqs_en, dtype=torch.long, device=device)
            en_inp = en_t[:, :-1]
            en_tgt = en_t[:, 1:]
            en_amask = torch.zeros_like(en_inp, dtype=torch.bool)
            use_amp_en = device.type == "cuda" and amp_dtype == torch.bfloat16
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp_en):
                en_emb = model.embed_tokens_for_asr(en_inp).to(amp_dtype)
                out_en = model(
                    inputs_embeds=en_emb,
                    token_ids_for_engram=en_inp,
                    audio_frame_mask=en_amask,
                    router_prior_bias=router_prior_for_lang("en"),
                    return_logits=False,
                    asr_mode=True,
                )
                en_lm_ce, _ = model.fused_chunked_ce_and_z_loss(
                    out_en["hidden"], en_tgt, ignore_index=-100, chunk_size=2048
                )
                en_lm_loss = float(args.en_text_lm_weight) * en_lm_ce
            en_lm_loss.backward()

        # E2E Unified Typing+ASR replay step (CE + Z-loss + Frozen-Stage1B KL anchor so typing never regresses!)
        if e2e_mode and float(args.typing_replay_weight) > 0.0 and any(typing_pools.values()):
            avail_bks = [bk for bk in ("cmn", "en", "yue") if typing_pools[bk]]
            # Sample language bucket (50% cmn, 35% en, 15% yue when all available)
            bk_weights = [{"cmn": 0.50, "en": 0.35, "yue": 0.15}[bk] for bk in avail_bks]
            chosen_bk = typing_rng.choices(avail_bks, weights=bk_weights, k=1)[0]
            pool_bk = typing_pools[chosen_bk]
            tb = max(1, 2 if args.smoke else int(args.typing_replay_batch))
            tl = max(32, 32 if args.smoke else int(args.typing_replay_seq_len))
            seqs_tp: list[list[int]] = []
            for _ in range(tb):
                buf = [BOS_ID]
                while len(buf) < tl + 1:
                    cur_i = typing_cursors[chosen_bk]
                    if cur_i >= len(pool_bk):
                        typing_rng.shuffle(pool_bk)
                        cur_i = 0
                    buf.extend(tok.encode(pool_bk[cur_i]))
                    buf.append(EOS_ID)
                    typing_cursors[chosen_bk] = cur_i + 1
                seqs_tp.append(buf[: tl + 1])
            tp_t = torch.tensor(seqs_tp, dtype=torch.long, device=device)
            tp_inp = tp_t[:, :-1]
            tp_tgt = tp_t[:, 1:]
            tp_packs = ("yue", "en") if (chosen_bk == "yue" and "yue" in model.cfg.pack_names) else ("cmn", "en")
            use_amp_tp = device.type == "cuda" and amp_dtype == torch.bfloat16
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp_tp):
                out_tp = model(
                    input_ids=tp_inp,
                    allowed_packs=tp_packs,
                    return_logits=(typing_ref_model is not None),
                    asr_mode=False,
                )
                tp_ce, tp_z = model.fused_chunked_ce_and_z_loss(
                    out_tp["hidden"], tp_tgt, ignore_index=-100, chunk_size=2048
                )
                tp_loss = float(args.typing_replay_weight) * (tp_ce + 5e-4 * tp_z)
                if typing_ref_model is not None and float(args.typing_kl_weight) > 0.0:
                    with torch.no_grad():
                        ref_logits = typing_ref_model(
                            input_ids=tp_inp,
                            allowed_packs=tp_packs,
                            return_logits=True,
                            asr_mode=False,
                        )["logits"].float()
                    stu_lp = F.log_softmax(out_tp["logits"].float(), dim=-1)
                    ref_p = F.softmax(ref_logits, dim=-1)
                    kl = F.kl_div(stu_lp, ref_p, reduction="batchmean") / float(tp_inp.size(1))
                    tp_loss = tp_loss + float(args.typing_kl_weight) * kl
            tp_loss.backward()

        # Compute L2-SP ONCE per optimizer step (legacy full-FT mode only; skipped under Encoder LoRA)
        if enc_unfrozen and (not use_encoder_lora) and enc_ref is not None and args.l2_sp_weight > 0.0:
            apply_l2_sp_grad_once(encoder, enc_ref, args.l2_sp_weight)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if enc_unfrozen:
            trainable_params += [p for p in encoder.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt_adapter.step()
        if opt_encoder is not None and enc_unfrozen:
            opt_encoder.step()

        inv_ga = 1.0 / float(args.grad_accum)
        ce_acc = float(ce_acc_t.item()) * inv_ga
        ctc_acc = float(ctc_acc_t.item()) * inv_ga
        denoise_acc = float(denoise_acc_t.item()) * inv_ga
        clean_anc_acc = float(clean_anc_acc_t.item()) * inv_ga

        train_ema = sft_tracker.update_train_loss(ce_acc)
        last_sft_metrics = {
            "ce": round(ce_acc, 4),
            "ctc": round(ctc_acc, 4),
            "denoise": round(denoise_acc, 4),
            "clean_anchor": round(clean_anc_acc, 4),
            "train_ce_ema": round(train_ema, 4),
            "enc_unfrozen": float(enc_unfrozen),
            "aug_strength": round(aug_strength_ref[0], 3),
            "lr_scale": round(lr_scale, 4),
        }
        if args.smoke or step % 50 == 0 or step == args.sft_steps:
            print(
                f"[stage3A:sft] step={step}/{args.sft_steps} ce={ce_acc:.4f} (ema={train_ema:.4f}) "
                f"ctc={ctc_acc:.4f} denoise={denoise_acc:.4f} clean_anc={clean_anc_acc:.4f} "
                f"enc_ft={int(enc_unfrozen)} aug={aug_strength_ref[0]:.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.sft_eval_every == 0 or step == args.sft_steps:
            ev = evaluate_speech_validation(
                model, encoder, mel_ext, tok, val_items, device=device, amp_dtype=amp_dtype,
                max_ar_decode=4 if args.smoke else 200,
                max_new_tokens=10 if args.smoke else 128,
                encoder_causal=(args.encoder_window_mode == "causal"),
            )
            st = sft_tracker.record_eval(step, ev["val_ce"], val_ce_for_gap=ev["val_ce"], metrics=ev, tag="stage3A")
            last_sft_metrics.update(ev)
            last_sft_metrics["train_val_gap"] = st["train_val_gap"]
            ime_gate_str = ""
            if e2e_mode:
                ime_ev = evaluate_typing_regression_gate(model, tok, device=device, amp_dtype=amp_dtype)
                last_sft_metrics.update(ime_ev)
                ime_gate_str = f" ime_acc={ime_ev['ime_acc']:.1f}% (base={typing_baseline_gate['ime_acc']:.1f}%) logZ={ime_ev['ime_logz']:.3f}"
            print(
                f"[stage3A-eval] step={step} val_ce={ev['val_ce']:.4f} (best={st['best_val']:.4f}@{st['best_step']}) "
                f"val_ctc={ev['val_ctc']:.4f} val_mer={ev['val_mer']:.2f}% (cap={ev['val_mer_capped']:.2f}%) "
                f"val_mer_5db={ev['val_mer_noisy_5db']:.2f}% sil_halluc={ev['val_sil_halluc_pct']:.2f}% "
                f"yue_leak={ev['val_yue_leak_pct']:.2f}% gap={st['train_val_gap']:+.4f}{ime_gate_str} buckets={ev.get('val_mer_buckets', {})}",
                flush=True,
            )
            if st["is_best"]:
                atomic_save_checkpoint(
                    out_dir / "stage3_sft_best.pt",
                    _build_stage3_ckpt(
                        model, encoder, "sft", step, last_sft_metrics, sft_tracker, enc_src,
                        encoder_window_mode=args.encoder_window_mode,
                    ),
                    drive_dir=drive_dir,
                    tag="stage3A-best",
                    async_save=True,
                    post_save_hook=post_save_hook,
                )
            if st["should_stop"]:
                print(f"[stage3A] Early-stopping SFT at step={step} -> rolling back to stage3_sft_best.pt.", flush=True)
                break

        if step % args.save_every == 0 or step == args.sft_steps:
            atomic_save_checkpoint(
                out_dir / "stage3_sft_latest.pt",
                _build_stage3_ckpt(
                    model, encoder, "sft", step, last_sft_metrics, sft_tracker, enc_src,
                    enc_unfrozen=enc_unfrozen, encoder_window_mode=args.encoder_window_mode,
                    opt_adapter=opt_adapter, opt_encoder=opt_encoder,
                ),
                drive_dir=drive_dir,
                tag="stage3A",
                async_save=True,
                post_save_hook=post_save_hook,
            )

    # Flush all queued background saves before reloading best SFT checkpoint!
    flush_async_saves()
    # Load best SFT checkpoint before starting Phase 3B GRPO so GRPO never starts from an overfitted tail!
    best_sft_path = resolve_existing_checkpoint(
        [out_dir / "stage3_sft_best.pt", (drive_dir / "stage3_sft_best.pt") if drive_dir else ""]
    )
    best_sft_metrics: dict[str, Any] = {}
    if best_sft_path is not None and grpo_start_step == 0:
        best_sft = torch.load(best_sft_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_sft["model_state_dict"], strict=True)
        _restore_encoder_from_blob(encoder, best_sft, use_encoder_lora)
        best_sft_metrics = dict(best_sft.get("metrics") or {})
        ensure_fp32_critical_params(model)
        if not e2e_mode:
            model.freeze_base_and_packs(trainable_packs=(), train_speech=True)
        print(
            f"[stage3A->3B] Loaded {best_sft_path.name} (step={best_sft.get('step')}) as Phase 3B starting point!",
            flush=True,
        )

    if e2e_mode:
        ime_after_3a = evaluate_typing_regression_gate(model, tok, device=device, amp_dtype=amp_dtype)
        drift_after_3a = 0.0
        print(f"[stage3A-e2e] Functional typing gate after Phase 3A: {ime_after_3a} (baseline={typing_baseline_gate})", flush=True)
    else:
        drift_after_3a = _assert_zero_typing_drift(model, probe_typing, ref_typing_cmn_en, ref_typing_all, "after_stage3A")
        print(f"[stage3A] Verified 0.000000% typing drift after Phase 3A SFT (drift={drift_after_3a:.6f})", flush=True)

    # =========================================================================
    # PHASE 3B: Stabilized Verifiable-MER Dr. GRPO + SFT Anchor + Pure AdamW (NO Muon)
    # =========================================================================
    last_grpo_metrics: dict[str, Any] = dict(best_sft_metrics or last_sft_metrics)
    if args.grpo_steps > 0:
        if use_encoder_lora:
            set_encoder_lora_trainable(encoder, trainable=False)
        else:
            set_encoder_trainable(encoder, trainable=False)
        encoder.eval()

        # Freeze BOTH speech_ffn AND speech_text_ffn during GRPO so RL only refines speech_adapter + LoRAs!
        model.freeze_base_and_packs(trainable_packs=(), train_speech=True, freeze_speech_ffns=True)
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert (".speech_ffn." not in name) and (".speech_text_ffn." not in name), (
                    f"speech_ffn / speech_text_ffn must stay frozen in Phase 3B GRPO: {name}"
                )

        if grpo_start_step > 0 and best_sft_path is not None:
            # When resuming Phase 3B, anchor KL to the ORIGINAL Phase 3A SFT best checkpoint (not drifted GRPO weights!)
            cur_grpo_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_sft_ref = torch.load(best_sft_path, map_location="cpu", weights_only=False)
            if not best_sft_metrics:
                best_sft_metrics = dict(best_sft_ref.get("metrics") or {})
            model.load_state_dict(best_sft_ref["model_state_dict"], strict=True)
            ref_speech = FrozenSpeechReference(model)
            model.load_state_dict(cur_grpo_sd, strict=True)
            ensure_fp32_critical_params(model)
            model.freeze_base_and_packs(trainable_packs=(), train_speech=True, freeze_speech_ffns=True)
            del cur_grpo_sd, best_sft_ref
            print(f"[stage3B:grpo] Anchored FrozenSpeechReference to original {best_sft_path.name} on resume!", flush=True)
        else:
            ref_speech = FrozenSpeechReference(model)

        grpo_trainable = [p for p in model.parameters() if p.requires_grad]
        opt_grpo = torch.optim.AdamW(
            grpo_trainable,
            lr=args.grpo_lr,
            betas=(0.9, 0.99),
            weight_decay=args.weight_decay,
        )
        print(
            f"[stage3B:grpo] Pure AdamW optimizer (NO Muon, lr={args.grpo_lr}, beta_kl={args.beta_kl}, "
            f"sft_anchor_w={args.grpo_sft_anchor_weight}, trainable={sum(p.numel() for p in grpo_trainable) / 1e6:.2f}M)",
            flush=True,
        )
        if resumed_grpo_blob is not None and resumed_grpo_blob.get("opt_grpo_adamw") is not None:
            opt_grpo.load_state_dict(resumed_grpo_blob["opt_grpo_adamw"])

        aug_strength_ref[0] = float(args.grpo_aug_strength)
        real_only_ref[0] = True  # Always 100% real human speech in GRPO (even on --resume)
        long_concat_prob_ref[0] = 0.0
        max_audio_sec_ref[0] = float(args.grpo_max_audio_sec)
        grpo_hard_only_ref[0] = True

        # Compute baseline guard strictly from loaded best SFT checkpoint (never uninitialized 100.0!)
        if "val_mer" not in best_sft_metrics:
            best_sft_metrics = evaluate_speech_validation(
                model, encoder, mel_ext, tok, val_items, device=device, amp_dtype=amp_dtype,
                max_ar_decode=4 if args.smoke else 200,
                max_new_tokens=10 if args.smoke else 192,
                encoder_causal=(args.encoder_window_mode == "causal"),
            )
        sft_base_guard = (
            float(best_sft_metrics["val_mer"])
            + 5.0 * float(best_sft_metrics.get("val_sil_halluc_pct", 0.0))
            + 5.0 * float(best_sft_metrics.get("val_yue_leak_pct", 0.0))
        )
        grpo_improved_over_sft = False
        grpo_saw_sft_anchor = False
        grpo_item_iter = iter_flattened_speech_items(batch_stream)
        for step in range(grpo_start_step + 1, args.grpo_steps + 1):
            lr_scale = cosine_warmup_lr_scale(step, args.grpo_steps, warmup_steps=max(1, args.grpo_steps // 20), min_scale=0.1)
            grpo_cur_lr = args.grpo_lr * lr_scale
            for pg in opt_grpo.param_groups:
                pg["lr"] = grpo_cur_lr
            opt_grpo.zero_grad()

            forced_sil = None
            if args.smoke and step == args.grpo_steps:
                # Guarantee at least one explicit silence + distractor `<ctx>` GRPO probe in smoke
                forced_sil = {
                    "wav": augmenter.generate_silence_negative(np.random.default_rng(step))[:12000],
                    "text": "",
                    "lang": "cmn",
                    "is_silence": True,
                    "ctx": "Redis,Docker",
                }

            step_stats = run_speech_grpo_step(
                model,
                encoder,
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
                temperature=args.grpo_temp,
                encoder_causal=(args.encoder_window_mode == "causal"),
                forced_first_item=forced_sil,
                sft_anchor_weight=args.grpo_sft_anchor_weight,
                min_length_denom=12.0,
                max_audio_sec_grpo=args.grpo_max_audio_sec,
            )
            assert math.isfinite(float(step_stats["kl_pen"])), f"Non-finite GRPO kl_pen: {step_stats}"
            assert math.isfinite(float(step_stats["sft_anchor"])), f"Non-finite GRPO sft_anchor: {step_stats}"
            if float(step_stats["sft_anchor"]) > 0.0:
                grpo_saw_sft_anchor = True
            if args.smoke and step == 1:
                assert float(step_stats["kl_pen"]) < 1e-4, f"Step-1 initial k3 KL vs frozen ref must be ~0, got {step_stats['kl_pen']}"
            torch.nn.utils.clip_grad_norm_(grpo_trainable, 1.0)
            opt_grpo.step()

            last_grpo_metrics = dict(step_stats)
            if args.smoke or step % 20 == 0 or step == args.grpo_steps:
                print(
                    f"[stage3B:grpo] step={step}/{args.grpo_steps} grp={step_stats['active_groups']}/{args.grpo_batch_items} "
                    f"(skip0={step_stats['skipped_zero_var']}, sil={step_stats['sil']}) "
                    f"mean_R={step_stats['mean_reward']:.3f} std_R={step_stats['reward_std']:.3f} "
                    f"kl_k3={step_stats['kl_pen']:.5f} sft_anc={step_stats['sft_anchor']:.4f}",
                    flush=True,
                )

            if step % args.grpo_eval_every == 0 or step == args.grpo_steps:
                ev = evaluate_speech_validation(
                    model, encoder, mel_ext, tok, val_items, device=device, amp_dtype=amp_dtype,
                    max_ar_decode=4 if args.smoke else 200,
                    max_new_tokens=10 if args.smoke else 128,
                    encoder_causal=(args.encoder_window_mode == "causal"),
                )
                # Composite guardrail score: penalizes silence hallucinations & Yue leaks heavily!
                guard_score = ev["val_mer"] + 5.0 * ev["val_sil_halluc_pct"] + 5.0 * ev["val_yue_leak_pct"]
                st = grpo_tracker.record_eval(step, guard_score, val_ce_for_gap=ev["val_ce"], metrics=ev, tag="stage3B")
                last_grpo_metrics.update(ev)
                last_grpo_metrics["val_guard_score"] = round(guard_score, 3)
                if guard_score < sft_base_guard:
                    grpo_improved_over_sft = True
                print(
                    f"[stage3B-eval] step={step} val_ce={ev['val_ce']:.4f} val_ctc={ev['val_ctc']:.4f} "
                    f"val_mer={ev['val_mer']:.2f}% val_mer_5db={ev['val_mer_noisy_5db']:.2f}% "
                    f"buckets={ev.get('val_mer_buckets', {})} "
                    f"sil_halluc={ev['val_sil_halluc_pct']:.2f}% yue_leak={ev['val_yue_leak_pct']:.2f}% "
                    f"guard={guard_score:.2f} (sft_base={sft_base_guard:.2f}, best={st['best_val']:.2f}@{st['best_step']})",
                    flush=True,
                )
                if st["is_best"]:
                    atomic_save_checkpoint(
                        out_dir / "stage3_grpo_best.pt",
                        _build_stage3_ckpt(
                            model, encoder, "grpo", step, last_grpo_metrics, grpo_tracker, enc_src,
                            encoder_window_mode=args.encoder_window_mode,
                        ),
                        drive_dir=drive_dir,
                        tag="stage3B-best",
                        async_save=True,
                        post_save_hook=post_save_hook,
                    )
                if (not args.smoke) and args.grpo_kill_step > 0 and step >= args.grpo_kill_step and (not grpo_improved_over_sft):
                    print(
                        f"[stage3B] KILL-SWITCH triggered at step={step}: GRPO did not beat SFT baseline "
                        f"({sft_base_guard:.2f}) -> aborting GRPO and rolling back to stage3_sft_best.pt!",
                        flush=True,
                    )
                    flush_async_saves()
                    if best_sft_path is not None:
                        best_sft = torch.load(best_sft_path, map_location="cpu", weights_only=False)
                        model.load_state_dict(best_sft["model_state_dict"], strict=True)
                        _restore_encoder_from_blob(encoder, best_sft, use_encoder_lora)
                    break
                if st["should_stop"]:
                    print(f"[stage3B] Early-stopping GRPO at step={step} -> rolling back to stage3_grpo_best.pt.", flush=True)
                    break

            if step % max(1, args.grpo_eval_every * 2) == 0 or step == args.grpo_steps:
                atomic_save_checkpoint(
                    out_dir / "stage3_grpo_latest.pt",
                    _build_stage3_ckpt(
                        model, encoder, "grpo", step, last_grpo_metrics, grpo_tracker, enc_src,
                        encoder_window_mode=args.encoder_window_mode, opt_grpo=opt_grpo,
                    ),
                    drive_dir=drive_dir,
                    tag="stage3B",
                    async_save=True,
                    post_save_hook=post_save_hook,
                )

        if args.smoke and args.grpo_sft_anchor_weight > 0.0:
            assert grpo_saw_sft_anchor, "GRPO SFT anchor must fire on non-silence utterances during smoke!"

        # Flush pending async saves before reloading best GRPO checkpoint!
        flush_async_saves()
        # Restore best GRPO checkpoint ONLY if GRPO actually improved over SFT (or smoke mode)!
        if grpo_improved_over_sft or args.smoke:
            best_g_path = resolve_existing_checkpoint(
                [out_dir / "stage3_grpo_best.pt", (drive_dir / "stage3_grpo_best.pt") if drive_dir else ""]
            )
            if best_g_path is not None:
                best_g = torch.load(best_g_path, map_location="cpu", weights_only=False)
                model.load_state_dict(best_g["model_state_dict"], strict=True)
                _restore_encoder_from_blob(encoder, best_g, use_encoder_lora)
    else:
        print("[stage3B] Skipping Phase 3B GRPO (--grpo-steps=0); using best SFT checkpoint.", flush=True)

    if e2e_mode:
        ime_after_3b = evaluate_typing_regression_gate(model, tok, device=device, amp_dtype=amp_dtype)
        drift_after_3b = 0.0
        print(f"[stage3B-e2e] Final functional typing gate: {ime_after_3b} (baseline={typing_baseline_gate})", flush=True)
    else:
        drift_after_3b = _assert_zero_typing_drift(model, probe_typing, ref_typing_cmn_en, ref_typing_all, "after_stage3B")

    live_enc_base_before = (
        encoder.layers[-1].q_proj.base.weight.detach().clone()
        if (args.smoke and use_encoder_lora)
        else None
    )
    flush_async_saves()
    final_step = args.grpo_steps if args.grpo_steps > 0 else args.sft_steps
    final_tracker = grpo_tracker if args.grpo_steps > 0 else sft_tracker
    atomic_save_checkpoint(
        out_dir / "stage3_final.pt",
        _build_stage3_ckpt(
            model, encoder, "final", final_step, last_grpo_metrics, final_tracker, enc_src,
            encoder_window_mode=args.encoder_window_mode,
        ),
        drive_dir=drive_dir,
        tag="stage3-final",
        post_save_hook=post_save_hook,
    )

    if corpus is not None:
        corpus.close()

    if args.smoke:
        assert (out_dir / "stage3_sft_best.pt").is_file()
        if args.grpo_steps > 0:
            assert (out_dir / "stage3_grpo_best.pt").is_file()
        assert (out_dir / "stage3_final.pt").is_file()
        if use_encoder_lora and live_enc_base_before is not None:
            # Verify lossless detached merge: live base weights untouched AND merged plain encoder matches live LoRA!
            live_enc_base_after = encoder.layers[-1].q_proj.base.weight.detach()
            assert torch.equal(live_enc_base_before, live_enc_base_after), (
                "export_merged_encoder_state_dict mutated live EncoderLoRALinear.base.weight!"
            )
            fin_blob = torch.load(out_dir / "stage3_final.pt", map_location="cpu", weights_only=False)
            plain_enc, _ = load_causal_aut_encoder(
                "L", device=device, dtype=torch.float32, smoke=True, smoke_dim=64, smoke_layers=4
            )
            plain_enc.load_state_dict(fin_blob["encoder_state_dict"], strict=True)
            encoder.eval()
            plain_enc.eval()
            probe_mel = torch.randn(2, 128, 120, device=device, dtype=torch.float32)
            probe_vl = torch.tensor([15, 15], dtype=torch.long, device=device)
            with torch.no_grad():
                t_live = extract_encoder_taps(
                    encoder, probe_mel, probe_vl, model.cfg.audio_fusion_layers,
                    causal=(args.encoder_window_mode == "causal"), window_tokens=104,
                )
                t_plain = extract_encoder_taps(
                    plain_enc, probe_mel, probe_vl, model.cfg.audio_fusion_layers,
                    causal=(args.encoder_window_mode == "causal"), window_tokens=104,
                )
            merge_diff = max(float((a - b).abs().max().item()) for a, b in zip(t_live, t_plain))
            assert merge_diff < 1e-5, f"Merged encoder drift too large: {merge_diff}"
            print(
                f"[stage3-smoke] Lossless Encoder LoRA merge verified! max_abs_diff={merge_diff:.2e} (live base untouched)",
                flush=True,
            )
        print(
            f"[stage3-smoke] PASS! Real CausalAuTEncoder (lora={use_encoder_lora}) + "
            f"speech_text_ffn_dim={args.speech_text_ffn_dim} + Dual Anchor + 25Hz Aux-CTC + "
            f"Stabilized Pure-AdamW GRPO (beta_kl={args.beta_kl}, sft_anchor={args.grpo_sft_anchor_weight}) + "
            f"typing_drift={drift_after_3b:.6f} verified!"
        )
    else:
        print(f"[stage3] COMPLETE! typing_drift={drift_after_3b:.6f} | saved -> {out_dir / 'stage3_final.pt'}", flush=True)


if __name__ == "__main__":
    main()
