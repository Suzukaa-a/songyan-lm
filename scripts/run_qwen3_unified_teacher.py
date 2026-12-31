#!/usr/bin/env python3
"""Stage 1 Unified Typing + ASR Teacher Training & 7-Split Golden Eval (24k-Pruned Qwen3-1.7B-Base).

Trains a single V=24,576 Unified Typing + ASR Teacher end-to-end on:
  - Speech: ~1,000h dual-teacher-cleaned zero-NC real speech (FireRedASR2-AED + FireRedPunc +
            nvidia/canary-qwen-2.5b, excluding libriheavy_en LibriVox boilerplate).
  - Typing: CMN/EN/Yue/CSW + 30% Mandarin Pinyin dual-task (`<ime_ctx>...<ime_py>...<ime_hz>`).

Once Clean 7-split Golden Eval beats Qwen3-ASR-0.6B (<= 10.5%) AND IME reranking passes, this
same-vocab (V=24,576) Teacher provides soft-logit KL distillation into mobile `SongyanUnifiedMoE`
`M` (Android) and `S` (iOS KeyboardExtension <= 64 MB dirty footprint).

Usage:
  # Local 0-CU CPU smoke test (~5s):
  PYTHONPATH=src:../songyan-asr/src .venv/bin/python scripts/run_qwen3_unified_teacher.py --smoke

  # Colab G4 Stage 1-Clean training (~4-5h):
  PYTHONPATH=src python3 scripts/run_qwen3_unified_teacher.py \
      --data-dir /content/stage3_p1_data \
      --out-dir /content/artifacts_v10/qwen3_teacher_clean \
      --sft-steps 10000 --batch-size 16 --grad-accum 2 --post-save-cmd /content/async_upload_ckpt.sh

  # Full 7-split Golden Eval on a saved Teacher checkpoint:
  PYTHONPATH=src python3 scripts/run_qwen3_unified_teacher.py \
      --eval-only --eval-ckpt /content/artifacts_v10/qwen3_teacher_clean/teacher_best.pt \
      --golden-eval-dir /content/golden_eval_v10 --out-dir /content/evals_qwen3_teacher
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.data_utils import compute_normalized_mer, decode_audio_bytes_16k
from songyan_omni.eval_isolator import EvalIsolator, count_cantonese_leak_chars
from songyan_omni.qwen3_unified_teacher import SongyanQwen3UnifiedTeacher
from songyan_omni.tokenizer import (
    AUDIO_END_ID,
    BOS_ID,
    CTC_BLANK_ID,
    EOS_ID,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)
from songyan_omni.model import (
    attach_encoder_lora,
    export_merged_encoder_state_dict,
    set_encoder_lora_trainable,
)
from songyan_omni.train_utils import (
    AcousticAugmenter,
    MelExtractor,
    ShardedSpeechCorpus,
    atomic_save_checkpoint,
    cosine_warmup_lr_scale,
    extract_encoder_taps,
    load_causal_aut_encoder,
    set_encoder_trainable,
)

_IME_PROBES: tuple[tuple[str, str, str], ...] = (
    ("我明天去", "北京", "背景"),
    ("请帮我", "检查", "简查"),
    ("这个方案", "可行", "可刑"),
    ("打开", "微信", "微心"),
    ("写代码要用", "GitHub", "吉特哈"),
    ("把模型部署到", "Android", "安卓的"),
    ("今天天气", "真不错", "针不错"),
    ("下午三点半", "开会", "开回"),
    ("帮我 review 一下", "PR", "皮尔"),
    ("佢喺屋企", "寫緊代碼", "写紧带马"),
)


def _assemble_multimodal_batch(
    teacher: SongyanQwen3UnifiedTeacher,
    audio_embeds: torch.Tensor,
    valid_lens_cpu: Sequence[int],
    prefixes: Sequence[list[int]],
    targets: Sequence[list[int]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_seq: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[prefix, audio[:t_a], <audio_end>, tgt, <eos>]` into right-padded batch tensors."""
    B = len(prefixes)
    D = audio_embeds.size(-1)
    max_aud = audio_embeds.size(1)
    rows_emb: list[torch.Tensor] = []
    rows_tgt: list[list[int]] = []
    max_l = 0

    for b in range(B):
        pref = prefixes[b]
        tgt = targets[b]
        t_a = min(int(valid_lens_cpu[b]), max_aud, max(1, max_seq - len(pref) - len(tgt) - 3))
        suf = [AUDIO_END_ID] + list(tgt) + [EOS_ID]
        p_t = torch.tensor(pref, dtype=torch.long, device=device)
        s_t = torch.tensor(suf, dtype=torch.long, device=device)
        p_e = teacher.embed_tokens(p_t).to(amp_dtype)
        s_e = teacher.embed_tokens(s_t).to(amp_dtype)
        a_e = audio_embeds[b, :t_a].to(amp_dtype)
        # Input is everything except final <eos>; target aligns shifted by 1
        seq_e = torch.cat([p_e, a_e, s_e[:-1]], dim=0)
        seq_t = [-100] * (len(pref) + t_a) + list(tgt) + [EOS_ID]
        if len(seq_e) > max_seq:
            seq_e = seq_e[:max_seq]
            seq_t = seq_t[:max_seq]
        rows_emb.append(seq_e)
        rows_tgt.append(seq_t)
        max_l = max(max_l, len(seq_t))

    emb_out = torch.zeros((B, max_l, D), device=device, dtype=amp_dtype)
    attn_mask = torch.zeros((B, max_l), device=device, dtype=torch.long)
    tgt_out = torch.full((B, max_l), -100, device=device, dtype=torch.long)
    for b in range(B):
        L = len(rows_tgt[b])
        emb_out[b, :L] = rows_emb[b]
        attn_mask[b, :L] = 1
        tgt_out[b, :L] = torch.tensor(rows_tgt[b], dtype=torch.long, device=device)
    return emb_out, attn_mask, tgt_out


@torch.no_grad()
def evaluate_ime_probes(
    teacher: SongyanQwen3UnifiedTeacher,
    tok: SongyanUnifiedTokenizer,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    was_train = teacher.training
    teacher.eval()
    correct = total = 0
    logz_vals: list[float] = []
    use_amp = device.type == "cuda" and amp_dtype == torch.bfloat16
    for ctx, good, bad in _IME_PROBES:
        ctx_ids = [BOS_ID] + tok.encode(ctx)
        g_ids, b_ids = tok.encode(good), tok.encode(bad)
        if not g_ids or not b_ids:
            continue
        scores = []
        for cand in (g_ids, b_ids):
            seq = torch.tensor([ctx_ids + cand], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h, _ = teacher.forward_hidden(input_ids=seq[:, :-1])
                logits = teacher.compute_logits(h).float()
            lse = torch.logsumexp(logits, dim=-1)
            logz_vals.append(float(lse.abs().mean().item()))
            lp = logits - lse.unsqueeze(-1)
            start = len(ctx_ids) - 1
            tgt = seq[0, len(ctx_ids) :]
            scores.append(float(lp[0, start : start + len(cand)].gather(-1, tgt.unsqueeze(-1)).mean().item()))
        if scores[0] > scores[1]:
            correct += 1
        total += 1
    if was_train:
        teacher.train()
    return {
        "ime_acc": round(100.0 * correct / float(max(1, total)), 2),
        "ime_logz": round(float(sum(logz_vals) / max(1, len(logz_vals))), 4),
    }


@torch.no_grad()
def evaluate_speech_items(
    teacher: SongyanQwen3UnifiedTeacher,
    encoder: torch.nn.Module,
    mel_ext: MelExtractor,
    tok: SongyanUnifiedTokenizer,
    items: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    teacher.eval()
    encoder.eval()
    use_amp = device.type == "cuda" and amp_dtype == torch.bfloat16

    by_bucket: dict[str, list[float]] = defaultdict(list)
    sil_halluc = sil_tot = yue_leak = non_yue_tot = 0
    for it in items:
        wav = it["wav"]
        ref = str(it.get("text", "")).strip()
        lang = str(it.get("lang", "cmn")).strip().lower()
        bucket = str(it.get("bucket") or lang)
        is_sil = bool(it.get("is_silence", False)) or (not ref)

        mel, vl = mel_ext.batch_wavs_to_mels([wav], dtype=amp_dtype)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            taps = extract_encoder_taps(
                encoder, mel, vl, teacher.audio_fusion_layers, causal=False, window_tokens=104
            )
            a_emb, _ = teacher.audio_frontend(taps, teacher.embed_tokens.weight, compute_aux_ctc=False)
        va = int(vl[0].item())
        pref = tok.encode_asr_prefix(context_hotwords=str(it.get("ctx", "")), lang_hint="auto", mode="verbatim")
        pred_ids = teacher.generate_asr_greedy(a_emb[:, :va, :], pref, max_new_tokens=max_new_tokens, amp_dtype=amp_dtype)
        hyp = tok.decode(pred_ids).strip()

        if is_sil:
            sil_tot += 1
            if hyp:
                sil_halluc += 1
            continue
        mer_lang = "yue" if lang == "yue" else ("en" if lang == "en" else "cmn")
        mer = min(1.0, compute_normalized_mer(ref, hyp, lang=mer_lang, yue_semantic_parity=(mer_lang == "yue")))
        by_bucket[bucket].append(100.0 * mer)
        if mer_lang != "yue":
            non_yue_tot += 1
            if count_cantonese_leak_chars(hyp) > 0:
                yue_leak += 1

    all_mers = [m for ms in by_bucket.values() for m in ms]
    return {
        "val_mer": round(float(sum(all_mers) / max(1, len(all_mers))), 2),
        "buckets": {k: round(float(sum(v) / max(1, len(v))), 2) for k, v in sorted(by_bucket.items())},
        "sil_halluc_pct": round(100.0 * sil_halluc / max(1, sil_tot), 2),
        "yue_leak_pct": round(100.0 * yue_leak / max(1, non_yue_tot), 2),
    }


def _save_teacher_ckpt(
    path: Path,
    teacher: SongyanQwen3UnifiedTeacher,
    encoder: torch.nn.Module,
    step: int,
    metrics: dict[str, Any],
    base_model_id: str,
    use_encoder_lora: bool,
    *,
    post_save_cmd: str = "",
) -> None:
    enc_sd = export_merged_encoder_state_dict(encoder) if use_encoder_lora else {
        k: v.detach().cpu().to(torch.bfloat16) for k, v in encoder.state_dict().items()
    }
    blob = {
        "arch": "qwen3_unified_teacher_24k",
        "base_model_id": base_model_id,
        "step": int(step),
        "metrics": metrics,
        "teacher_state_dict": {
            k.replace("._orig_mod.", "."): v.detach().cpu().to(torch.bfloat16)
            for k, v in teacher.state_dict().items()
        },
        "encoder_state_dict": enc_sd,
    }
    hook = None
    if post_save_cmd:
        def _hook(saved_p: Path) -> None:
            subprocess.Popen([post_save_cmd, str(saved_p)])
        hook = _hook
    atomic_save_checkpoint(path, blob, drive_dir=None, tag=f"teacher@{step}", async_save=False, post_save_hook=hook)


def run_golden_eval(
    teacher: SongyanQwen3UnifiedTeacher,
    encoder: torch.nn.Module,
    mel_ext: MelExtractor,
    tok: SongyanUnifiedTokenizer,
    golden_dir: Path,
    out_dir: Path,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    tsv = golden_dir / "golden_eval_v10.tsv"
    assert tsv.is_file(), f"Missing {tsv}"
    # Load ContextASR hotwords by clip_id/id so contextasr_cmn/en match apples-to-apples hotword eval
    hotwords_by_uid: dict[str, str] = {}
    hw_path = golden_dir / "contextasr_hotwords.jsonl"
    if hw_path.is_file():
        for line in hw_path.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            uid_h = str(row.get("clip_id") or row.get("id") or row.get("utt_id") or "")
            hw_val = (
                row.get("positive_entities")
                or row.get("entity_list")
                or row.get("entities")
                or row.get("hotwords")
                or row.get("context")
                or ""
            )
            if isinstance(hw_val, list):
                hw_val = ", ".join(str(x) for x in hw_val if str(x).strip())
            if uid_h and str(hw_val).strip():
                hotwords_by_uid[uid_h] = str(hw_val).strip()
        print(f"[golden-eval] Loaded {len(hotwords_by_uid)} hotword contexts from {hw_path.name}", flush=True)

    items: list[dict[str, Any]] = []
    for line in tsv.open("r", encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 6:
            continue
        sp, uid, wav_p, lang, _dur, txt = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        p = Path(wav_p)
        if not p.is_file():
            p = golden_dir / "wavs" / Path(wav_p).parent.name / Path(wav_p).name
        if not p.is_file():
            continue
        wav = decode_audio_bytes_16k(p.read_bytes())
        if wav is None:
            continue
        items.append({
            "wav": wav,
            "text": txt,
            "lang": lang,
            "bucket": sp,
            "ctx": hotwords_by_uid.get(uid, ""),
            "is_silence": sp.startswith("halluc_"),
        })

    res = evaluate_speech_items(teacher, encoder, mel_ext, tok, items, device=device, amp_dtype=amp_dtype, max_new_tokens=256)
    # Also compute exact 7-split clean macro average (excluding ascend_en & halluc_*) for apples-to-apples Qwen3-ASR comparison
    clean_7 = ("ascend_zh", "ascend_csw", "cs_dialogue_test", "wsc_chuan_mandarin", "wsyue_asr_eval", "contextasr_cmn", "contextasr_en")
    c7_vals = [res["buckets"][k] for k in clean_7 if k in res["buckets"]]
    if c7_vals:
        res["clean_7split_mer"] = round(float(sum(c7_vals) / len(c7_vals)), 2)
    ime = evaluate_ime_probes(teacher, tok, device=device, amp_dtype=amp_dtype)
    res["ime"] = ime
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "qwen3_teacher_golden_eval.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[golden-eval] Saved -> {out_p}\n{json.dumps(res, indent=2, ensure_ascii=False)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 Unified Typing + ASR Teacher (24k Qwen3-1.7B-Base)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--base-model", type=str, default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/stage3_p1_data"))
    ap.add_argument("--exclude-sources", type=str, default="libriheavy_en,cv22_zh_hk")
    ap.add_argument("--long-concat-prob", type=float, default=0.25)
    ap.add_argument("--max-audio-sec", type=float, default=35.0)
    ap.add_argument("--typing-jsonl", type=Path, default=None)
    ap.add_argument("--sft-steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--frontend-lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr", type=float, default=2e-5)
    ap.add_argument("--backbone-warmup-freeze-steps", type=int, default=1500)
    ap.add_argument("--encoder-lora-lr", type=float, default=8e-5)
    ap.add_argument("--encoder-full-unfreeze-top", type=int, default=0)
    ap.add_argument("--encoder-warmup-freeze-steps", type=int, default=1500)
    ap.add_argument("--ctc-weight", type=float, default=0.30)
    ap.add_argument("--typing-weight", type=float, default=0.50)
    ap.add_argument("--typing-batch", type=int, default=8)
    ap.add_argument("--typing-seq-len", type=int, default=256)
    ap.add_argument("--aug-strength", type=float, default=0.0)
    ap.add_argument("--silence-prob", type=float, default=0.02)
    ap.add_argument("--silence-loud-prob", type=float, default=0.0)
    ap.add_argument("--csw-boost", type=float, default=2.0)
    ap.add_argument("--en-boost", type=float, default=1.5)
    ap.add_argument("--yue-boost", type=float, default=1.0)
    ap.add_argument("--regional-boost", type=float, default=1.0)
    ap.add_argument("--studio-weight", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--post-save-cmd", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--prefetch-workers", type=int, default=16)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/artifacts_v10/qwen3_teacher_clean"))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-ckpt", type=Path, default=None)
    ap.add_argument("--golden-eval-dir", type=Path, default=Path("/content/golden_eval_v10"))
    args = ap.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")
    assert tok.vocab_size == VOCAB_SIZE
    audio_dim = 64 if args.smoke else 1024
    fusion_layers = (0, 1, 2, 3) if args.smoke else (5, 11, 17, 23)

    teacher, vocab_stats = SongyanQwen3UnifiedTeacher.from_pretrained_text_base(
        args.base_model,
        tok,
        audio_in_dim=audio_dim,
        audio_fusion_layers=fusion_layers,
        smoke=args.smoke,
    )
    teacher.to(device=device, dtype=torch.float32)
    print(f"[teacher] Loaded {args.base_model} -> V={VOCAB_SIZE} (vocab_map={vocab_stats})", flush=True)

    encoder, _ = load_causal_aut_encoder(
        "L",
        device=device,
        dtype=torch.float32,
        smoke=args.smoke,
        smoke_dim=64,
        smoke_layers=4,
    )
    mel_ext = MelExtractor(device=device)

    if args.eval_only:
        assert args.eval_ckpt is not None and args.eval_ckpt.is_file(), f"Missing --eval-ckpt: {args.eval_ckpt}"
        blob = torch.load(args.eval_ckpt, map_location="cpu", weights_only=False)
        t_sd = {k.replace("._orig_mod.", "."): v for k, v in blob["teacher_state_dict"].items()}
        teacher.load_state_dict(t_sd, strict=True)
        encoder.load_state_dict(blob["encoder_state_dict"], strict=True)
        run_golden_eval(teacher, encoder, mel_ext, tok, args.golden_eval_dir, args.out_dir, device=device, amp_dtype=amp_dtype)
        return

    start_step = 0
    best_mer = 999.0
    if args.resume is not None and args.resume.is_file():
        rblob = torch.load(args.resume, map_location="cpu", weights_only=False)
        rt_sd = {k.replace("._orig_mod.", "."): v for k, v in rblob["teacher_state_dict"].items()}
        teacher.load_state_dict(rt_sd, strict=True)
        encoder.load_state_dict(rblob["encoder_state_dict"], strict=True)
        start_step = int(rblob.get("step", 0))
        rm = rblob.get("metrics") or {}
        if isinstance(rm, dict) and "val_mer" in rm:
            best_mer = float(rm["val_mer"])
        print(f"[teacher] RESUMED from {args.resume} (start_step={start_step}, best_mer={best_mer:.2f}%)", flush=True)

    use_enc_lora = args.encoder_full_unfreeze_top <= 0
    if use_enc_lora:
        attach_encoder_lora(encoder, mid_rank=8, mid_alpha=8.0, top_rank=16, top_alpha=16.0)
        set_encoder_lora_trainable(encoder, trainable=(start_step >= args.encoder_warmup_freeze_steps))
    else:
        for p in encoder.parameters():
            p.requires_grad = False
        if start_step >= args.encoder_warmup_freeze_steps:
            n_el = len(encoder.layers)
            for li in range(max(0, n_el - args.encoder_full_unfreeze_top), n_el):
                for p in encoder.layers[li].parameters():
                    p.requires_grad = True
            if getattr(encoder, "ln_post", None) is not None:
                for p in encoder.ln_post.parameters():
                    p.requires_grad = True
            print(f"[teacher] Unfroze FULL top-{args.encoder_full_unfreeze_top} encoder layers + ln_post!", flush=True)

    # Differential LR optimizer: higher LR on audio_frontend + lm_head_bias, conservative LR on 28L Qwen3 backbone
    fe_params = list(teacher.audio_frontend.parameters()) + [teacher.lm_head_bias]
    fe_ids = {id(p) for p in fe_params}
    bb_params = [p for p in teacher.parameters() if id(p) not in fe_ids]
    opt = torch.optim.AdamW(
        [
            {"params": fe_params, "lr": args.frontend_lr, "weight_decay": 0.01, "base_lr": args.frontend_lr},
            {"params": bb_params, "lr": args.backbone_lr, "weight_decay": 0.01, "base_lr": args.backbone_lr},
        ],
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    if use_enc_lora:
        enc_lora_params = [p for n, p in encoder.named_parameters() if (".lora_a." in n or ".lora_b." in n)]
    else:
        n_el = len(encoder.layers)
        enc_lora_params = [
            p
            for li in range(max(0, n_el - args.encoder_full_unfreeze_top), n_el)
            for p in encoder.layers[li].parameters()
        ]
        if getattr(encoder, "ln_post", None) is not None:
            enc_lora_params.extend(list(encoder.ln_post.parameters()))
    opt_enc = torch.optim.AdamW(enc_lora_params, lr=args.encoder_lora_lr, betas=(0.9, 0.99), weight_decay=0.01)

    if args.compile and hasattr(torch, "compile") and device.type == "cuda":
        teacher.llm = torch.compile(teacher.llm, dynamic=True)  # type: ignore[assignment]
        print("[teacher] Enabled torch.compile(teacher.llm, dynamic=True)!", flush=True)

    # Corpus & Typing Pool
    rng = random.Random(20261220)
    np_rng = np.random.default_rng(20261220)
    augmenter = AcousticAugmenter(None, split="train")
    corpus: ShardedSpeechCorpus | None = None
    typing_pool: list[str] = []
    val_items: list[dict[str, Any]] = []

    if args.smoke:
        args.sft_steps = 4
        args.batch_size = 2
        args.grad_accum = 1
        args.eval_every = 2
        args.save_every = 2
        args.backbone_warmup_freeze_steps = 2
        args.encoder_warmup_freeze_steps = 2
        typing_pool = [
            "今天天气真不错，我们下午三点半开会。",
            "Please review this PR before merging into main.",
            "佢喺屋企寫緊代碼，今日唔出街喇。",
        ]
        val_items = [
            {"wav": (0.15 * np.sin(np.linspace(0, 200, 16000))).astype(np.float32), "text": "你好世界", "lang": "cmn"},
            {"wav": (0.15 * np.sin(np.linspace(0, 200, 16000))).astype(np.float32), "text": "Hello world", "lang": "en"},
        ]
    else:
        isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
        excl = tuple(x.strip().lower() for x in args.exclude_sources.split(",") if x.strip())
        src_mults: dict[str, float] = {}
        if args.yue_boost != 1.0:
            for k_y in ("common_voice_22_0_yue", "cantonese_hk_8545_train", "cv22_yue", "hk8545_yue"):
                src_mults[k_y] = float(args.yue_boost)
        if args.regional_boost != 1.0:
            for k_r in ("southwestern_mandarin_dialectal_expr", "xinan_cmn_mit", "xinan_cmn", "pooled_regional"):
                src_mults[k_r] = float(args.regional_boost)
        if args.studio_weight != 1.0:
            for k_s in ("slr33_aishell1", "slr93_aishell3", "thchs30_segment_slr18", "aishell1", "aishell3", "thchs30"):
                src_mults[k_s] = float(args.studio_weight)
        corpus = ShardedSpeechCorpus(
            args.data_dir,
            isolator,
            csw_boost=args.csw_boost,
            en_boost=args.en_boost,
            exclude_sources=excl,
            source_weight_mults=src_mults or None,
        )
        for recs in corpus.train_by_source.values():
            for r in recs:
                t = str(r.get("text", "")).strip()
                if len(t) >= 6:
                    typing_pool.append(t)
        if args.typing_jsonl is not None and args.typing_jsonl.is_file():
            added_tp = 0
            for line in args.typing_jsonl.open("r", encoding="utf-8"):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    t = str(obj.get("text") or obj.get("sentence") or "").strip()
                except Exception:
                    t = line.strip()
                if len(t) >= 4:
                    typing_pool.append(t)
                    added_tp += 1
            print(f"[teacher] Loaded {added_tp:,} extra typing/IME texts from {args.typing_jsonl}", flush=True)
        rng.shuffle(typing_pool)
        # Preload stratified disjoint val probes (up to 120 clean + 16 quiet silence)
        for rec in corpus.val_items[:120]:
            wav = corpus.load_wav(rec)
            if wav is not None:
                val_items.append({"wav": wav, "text": rec["text"], "lang": rec["lang"]})
        for _ in range(16):
            val_items.append({"wav": augmenter.generate_silence_negative(np_rng, loud_prob=0.0), "text": "", "lang": "cmn", "is_silence": True})

    base_ime = evaluate_ime_probes(teacher, tok, device=device, amp_dtype=amp_dtype)
    print(f"[teacher] Step-0 IME baseline: {base_ime} | typing_pool={len(typing_pool):,} | val_items={len(val_items)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc_unfrozen = start_step >= args.encoder_warmup_freeze_steps
    bb_unfrozen = start_step >= args.backbone_warmup_freeze_steps
    if not bb_unfrozen:
        for p in bb_params:
            p.requires_grad = False
        print(f"[teacher] Step {start_step}: FROZE 28L Qwen3 backbone for first {args.backbone_warmup_freeze_steps} steps while random audio_frontend aligns!", flush=True)
    tp_cursor = 0
    t0 = time.time()
    use_amp = device.type == "cuda" and amp_dtype == torch.bfloat16

    batch_stream = None
    if (not args.smoke) and corpus is not None and args.prefetch_workers > 0:
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        from run_v10_stage3_speech_align import start_speech_batch_prefetcher

        batch_stream = start_speech_batch_prefetcher(
            corpus,
            augmenter,
            tok,
            batch_size=args.batch_size,
            silence_prob=args.silence_prob,
            silence_loud_prob=args.silence_loud_prob,
            hotword_pos_prob=0.15,
            hotword_neg_prob=0.10,
            max_audio_sec=args.max_audio_sec,
            long_concat_prob=args.long_concat_prob,
            aug_strength_ref=[args.aug_strength],
            real_only_ref=[True],
            maxsize=32,
            num_workers=args.prefetch_workers,
            step_offset=start_step,
        )

    for step in range(start_step + 1, args.sft_steps + 1):
        if (not bb_unfrozen) and step > args.backbone_warmup_freeze_steps:
            for p in bb_params:
                p.requires_grad = True
            bb_unfrozen = True
            print(f"[teacher] Step {step}: UNFROZE 28L Qwen3 backbone (lr={args.backbone_lr})!", flush=True)
        if (not enc_unfrozen) and step > args.encoder_warmup_freeze_steps:
            if use_enc_lora:
                set_encoder_lora_trainable(encoder, trainable=True)
            else:
                for p in enc_lora_params:
                    p.requires_grad = True
            enc_unfrozen = True
            print(f"[teacher] Step {step}: UNFROZE Encoder ({'LoRA' if use_enc_lora else f'FULL top-{args.encoder_full_unfreeze_top}'}, lr={args.encoder_lora_lr})!", flush=True)

        lr_scale = cosine_warmup_lr_scale(step, args.sft_steps, warmup_steps=args.warmup_steps, min_scale=0.05)
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_scale
        if enc_unfrozen:
            for pg in opt_enc.param_groups:
                pg["lr"] = args.encoder_lora_lr * lr_scale

        opt.zero_grad(set_to_none=True)
        opt_enc.zero_grad(set_to_none=True)
        teacher.train()
        encoder.train() if enc_unfrozen else encoder.eval()

        ce_sum = ctc_sum = tp_sum = 0.0
        for _ in range(args.grad_accum):
            wavs: list[np.ndarray] = []
            prefs: list[list[int]] = []
            tgts: list[list[int]] = []
            sil_flags: list[bool] = []

            if batch_stream is not None:
                batch_items = next(batch_stream)
                for it in batch_items:
                    wavs.append(it["wav"])
                    prefs.append(tok.encode_asr_prefix(context_hotwords=str(it.get("ctx", "")), lang_hint="auto", mode="verbatim"))
                    is_s = bool(it.get("is_silence", False))
                    tgts.append([] if is_s else list(it.get("ids") or tok.encode(str(it.get("text", "")))))
                    sil_flags.append(is_s)
            else:
                for _b in range(args.batch_size):
                    if args.smoke:
                        w = (0.15 * np.sin(np.linspace(0, 200, 16000))).astype(np.float32)
                        txt = "你好世界" if _b % 2 == 0 else "Hello world"
                        is_s = False
                    elif float(np_rng.random()) < args.silence_prob:
                        w = augmenter.generate_silence_negative(np_rng, loud_prob=args.silence_loud_prob)
                        txt = ""
                        is_s = True
                    else:
                        assert corpus is not None
                        sampled = corpus.sample_train_record(real_only=True)
                        if sampled is None:
                            w = augmenter.generate_silence_negative(np_rng, loud_prob=0.0)
                            txt = ""
                            is_s = True
                        else:
                            rec, w = sampled
                            if args.aug_strength > 0.0:
                                w = augmenter.augment_speech(w, np_rng, aug_strength=args.aug_strength, max_sec=26.0)
                            txt = str(rec.get("text", "")).strip()
                            is_s = not txt
                    wavs.append(w)
                    prefs.append(tok.encode_asr_prefix(context_hotwords="", lang_hint="auto", mode="verbatim"))
                    tgts.append([] if is_s else tok.encode(txt))
                    sil_flags.append(is_s)

            mel, vl = mel_ext.batch_wavs_to_mels(wavs, dtype=amp_dtype)
            vl_cpu = vl.tolist()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if enc_unfrozen:
                    taps = extract_encoder_taps(encoder, mel, vl, teacher.audio_fusion_layers, causal=False, window_tokens=104)
                else:
                    with torch.no_grad():
                        taps = extract_encoder_taps(encoder, mel, vl, teacher.audio_fusion_layers, causal=False, window_tokens=104)
                a_emb, ctc_logits = teacher.audio_frontend(taps, teacher.embed_tokens.weight, compute_aux_ctc=True)
                full_emb, attn_m, ce_tgt = _assemble_multimodal_batch(
                    teacher, a_emb, vl_cpu, prefs, tgts, device=device, amp_dtype=amp_dtype
                )
                h_out, _ = teacher.forward_hidden(inputs_embeds=full_emb, attention_mask=attn_m)
                ce, z_loss = teacher.fused_chunked_ce_and_z_loss(h_out, ce_tgt)

                ctc_loss = torch.zeros((), device=device, dtype=torch.float32)
                if ctc_logits is not None:
                    valid_idx = [i for i in range(len(wavs)) if (not sil_flags[i]) and tgts[i] and int(vl_cpu[i]) * 2 >= len(tgts[i])]
                    if valid_idx:
                        ctc_lp = F.log_softmax(ctc_logits[valid_idx].float(), dim=-1).transpose(0, 1)
                        in_l = (vl[valid_idx] * 2).to(device)
                        tg_l = torch.tensor([len(tgts[i]) for i in valid_idx], dtype=torch.long, device=device)
                        flat_tg = torch.tensor([t for i in valid_idx for t in tgts[i]], dtype=torch.long, device=device)
                        ctc_loss = F.ctc_loss(ctc_lp, flat_tg, in_l, tg_l, blank=CTC_BLANK_ID, zero_infinity=True)

                loss_s = (ce + 5e-4 * z_loss + args.ctc_weight * ctc_loss) / float(args.grad_accum)
            loss_s.backward()
            ce_sum += float(ce.detach().item())
            ctc_sum += float(ctc_loss.detach().item())

        # Joint Typing/IME text step on every optimizer update (only when backbone is trainable)
        if typing_pool and args.typing_weight > 0.0 and bb_unfrozen:
            tb = 2 if args.smoke else args.typing_batch
            tl = 32 if args.smoke else args.typing_seq_len
            seqs = []
            for _ in range(tb):
                buf = [BOS_ID]
                while len(buf) < tl + 1:
                    if tp_cursor >= len(typing_pool):
                        rng.shuffle(typing_pool)
                        tp_cursor = 0
                    buf.extend(tok.encode(typing_pool[tp_cursor]))
                    buf.append(EOS_ID)
                    tp_cursor += 1
                seqs.append(buf[: tl + 1])
            tp_t = torch.tensor(seqs, dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h_tp, _ = teacher.forward_hidden(input_ids=tp_t[:, :-1])
                tp_ce, tp_z = teacher.fused_chunked_ce_and_z_loss(h_tp, tp_t[:, 1:])
                tp_loss = args.typing_weight * (tp_ce + 5e-4 * tp_z)
            tp_loss.backward()
            tp_sum = float(tp_ce.detach().item())

        all_p = [p for p in teacher.parameters() if p.requires_grad] + (enc_lora_params if enc_unfrozen else [])
        torch.nn.utils.clip_grad_norm_(all_p, 1.0)
        opt.step()
        if enc_unfrozen:
            opt_enc.step()

        if args.smoke or step % 50 == 0 or step == args.sft_steps:
            print(
                f"[teacher] step={step}/{args.sft_steps} ce={ce_sum/args.grad_accum:.4f} "
                f"ctc={ctc_sum/args.grad_accum:.4f} tp_ce={tp_sum:.4f} enc_ft={int(enc_unfrozen)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.sft_steps:
            ev = evaluate_speech_items(teacher, encoder, mel_ext, tok, val_items, device=device, amp_dtype=amp_dtype, max_new_tokens=16 if args.smoke else 128)
            ime = evaluate_ime_probes(teacher, tok, device=device, amp_dtype=amp_dtype)
            ev["ime"] = ime
            print(
                f"[teacher-eval] step={step} val_mer={ev['val_mer']:.2f}% sil={ev['sil_halluc_pct']:.2f}% "
                f"yue_leak={ev['yue_leak_pct']:.2f}% ime_acc={ime['ime_acc']:.1f}% logZ={ime['ime_logz']:.3f} buckets={ev['buckets']}",
                flush=True,
            )
            if ev["val_mer"] <= best_mer:
                best_mer = ev["val_mer"]
                _save_teacher_ckpt(
                    args.out_dir / "teacher_best.pt",
                    teacher,
                    encoder,
                    step,
                    ev,
                    args.base_model,
                    use_enc_lora,
                    post_save_cmd=args.post_save_cmd,
                )

        if step % args.save_every == 0 or step == args.sft_steps:
            _save_teacher_ckpt(
                args.out_dir / "teacher_latest.pt",
                teacher,
                encoder,
                step,
                {"step": step, "best_mer": best_mer},
                args.base_model,
                use_enc_lora,
                post_save_cmd=args.post_save_cmd,
            )

    if corpus is not None:
        corpus.close()
    print(f"[teacher] COMPLETE! best_val_mer={best_mer:.2f}% | saved -> {args.out_dir / 'teacher_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
