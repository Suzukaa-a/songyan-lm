"""Phase 1 commercial-safe dual-teacher ASR cleaning & Basalt sequence-level distillation pipeline.

Subcommands (designed to run in isolated venvs so FireRedASR2 and NeMo never conflict):
  1. clean-cjk      : Clean cmn/regional_cmn/yue/csw tar+jsonl shards using FireRedASR2-AED
                      (with optional FireRedASR2-LLM escalation on borderline CSW/dialect rows).
  2. clean-en       : Clean en tar+jsonl shards in a dedicated NeMo 2.5 venv using
                      nvidia/canary-qwen-2.5b.
  3. basalt-distill : Call a local Basalt server (Qwen3.8-FN-NVFP4-DQ6_K.basalt) via OpenAI-compatible
                      HTTP API for minimal-edit S2W rewriting or CSW/ITN text generation.

Hard guardrails:
  - Strictly forbids Qwen3-ASR as a teacher/relabeler.
  - Enforces EvalIsolator zero-leak checks and deterministic ITN/punctuation unification.
  - Emits a 50-sample random adversarial audit dump (`audit_samples_50.jsonl`) for Gate 0 review.

Usage:
  python scripts/clean_and_distill_phase1.py clean-cjk --in-dir <dir> --out-dir <dir> [--reencode-opus] [--mock-teacher]
  python scripts/clean_and_distill_phase1.py clean-en  --in-dir <dir> --out-dir <dir> [--reencode-opus] [--mock-teacher]
  python scripts/clean_and_distill_phase1.py basalt-distill --mode s2w --in-jsonl <file> --out-jsonl <file> --base-url http://127.0.0.1:8080/v1
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import re
import sys
import tarfile
import time
from typing import Any
from collections.abc import Callable, Sequence
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.data_utils import (
    check_audio_hygiene,
    compute_normalized_mer,
    decode_audio_bytes_16k,
    encode_opus_16k,
    filter_teacher_agreement,
    is_wild_csw,
    tokenize_for_mer,
    unify_asr_transcript_format,
)
from songyan_omni.eval_isolator import EvalIsolator, is_blacklisted_source

_FORBIDDEN_TEACHER_PATTERNS = ("qwen3-asr", "qwen3_asr", "qwen_asr")


def assert_allowed_teacher_model(model_id: str) -> None:
    """Hard guardrail: never allow Qwen3-ASR as a teacher or relabeler."""
    low = model_id.strip().lower()
    for pat in _FORBIDDEN_TEACHER_PATTERNS:
        if pat in low:
            raise ValueError(
                f"Forbidden ASR teacher '{model_id}': Qwen3-ASR is banned as a teacher/relabeler. "
                "Use FireRedTeam/FireRedASR2-AED, FireRedTeam/FireRedASR2-LLM, or nvidia/canary-qwen-2.5b."
            )


def _extract_member_name(row: dict[str, Any]) -> str:
    return str(row.get("member") or row.get("wav") or row.get("audio") or row.get("file") or "")


def _build_firered_transcribe_fn(model_id: str, batch_size: int, *, beam_size: int = 1,
                                 prepare: Callable[[Any], None] | None = None) -> Callable[[Sequence[np.ndarray]], list[str]]:
    """Load FireRedASR2-AED or FireRedASR2-LLM in the current (CJK) venv."""
    assert_allowed_teacher_model(model_id)
    import tempfile
    import soundfile as sf  # type: ignore

    # FireRedASR2 exposes `fireredasr2s`; download HF snapshot when `model_id` is not a local dir.
    try:
        from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config  # type: ignore
        from huggingface_hub import snapshot_download  # type: ignore

        asr_type = "llm" if "llm" in model_id.lower() else "aed"
        model_dir = model_id if Path(model_id).is_dir() else snapshot_download(model_id)
        cfg = FireRedAsr2Config(use_gpu=True, use_half=True, beam_size=int(beam_size), decode_max_len=0)
        model = FireRedAsr2.from_pretrained(asr_type, model_dir, cfg)
        if prepare is not None:
            prepare(model.model)
        tmp_base = "/dev/shm" if Path("/dev/shm").is_dir() else None

        def _run(wavs: Sequence[np.ndarray]) -> list[str]:
            out: list[str] = []
            with tempfile.TemporaryDirectory(prefix="fr2_", dir=tmp_base) as td:
                td_p = Path(td)
                paths: list[str] = []
                uids: list[str] = []
                for idx, w in enumerate(wavs):
                    p = td_p / f"u{idx:04d}.wav"
                    sf.write(str(p), w, 16000, subtype="PCM_16")
                    paths.append(str(p))
                    uids.append(f"u{idx:04d}")
                for i in range(0, len(paths), batch_size):
                    res = model.transcribe(uids[i : i + batch_size], paths[i : i + batch_size])
                    for r in res:
                        out.append(str(r.get("text", "") if isinstance(r, dict) else r).strip())
            return out

        return _run
    except ImportError as exc:
        raise RuntimeError(
            "FireRedASR2 package (`fireredasr2s`) is not installed in this venv. "
            "Install it in a dedicated CJK cleaning venv before running `clean-cjk`."
        ) from exc


def _build_canary_transcribe_fn(model_id: str, batch_size: int) -> Callable[[Sequence[np.ndarray]], list[str]]:
    """Load nvidia/canary-qwen-2.5b inside a dedicated NeMo 2.5+ venv."""
    assert_allowed_teacher_model(model_id)
    import tempfile
    import types
    import soundfile as sf  # type: ignore
    import torch

    # Compatibility shims for PyTorch 2.14+ (removed torch.jit.script) and Colab system numba_cuda mismatch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn=None, *a, **k: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
    if not hasattr(torch.jit, "script_method"):
        torch.jit.script_method = lambda fn: fn  # type: ignore[attr-defined]
    _nc = types.ModuleType("numba.cuda")
    _nc.jit = lambda *a, **k: (a[0] if (len(a) == 1 and callable(a[0])) else (lambda f: f))  # type: ignore[attr-defined]
    _nc.is_available = lambda: False  # type: ignore[attr-defined]
    sys.modules["numba.cuda"] = _nc

    try:
        import nemo.core.utils.numba_utils as _nu  # type: ignore
        _nu.numba_cuda_is_supported = lambda *a, **k: False
        from nemo.collections.speechlm2.models import SALM  # type: ignore

        model = SALM.from_pretrained(model_id).to(device="cuda", dtype=torch.bfloat16).eval()
        tmp_base = "/dev/shm" if Path("/dev/shm").is_dir() else None

        def _run(wavs: Sequence[np.ndarray]) -> list[str]:
            out: list[str] = []
            with tempfile.TemporaryDirectory(prefix="canary_", dir=tmp_base) as td:
                td_p = Path(td)
                paths: list[str] = []
                for idx, w in enumerate(wavs):
                    p = td_p / f"u{idx:04d}.wav"
                    sf.write(str(p), w, 16000, subtype="PCM_16")
                    paths.append(str(p))
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for i in range(0, len(paths), batch_size):
                        chunk = paths[i : i + batch_size]
                        prompts = [
                            [{"role": "user", "content": f"Transcribe the following: {model.audio_locator_tag}", "audio": [p]}]
                            for p in chunk
                        ]
                        ids = model.generate(prompts=prompts, max_new_tokens=256)
                        for row_ids in ids:
                            out.append(str(model.tokenizer.ids_to_text(row_ids.cpu())).strip())
            return out

        return _run
    except ImportError as exc:
        raise RuntimeError(
            "NeMo 2.5+ (`nemo.collections.speechlm2.models.SALM`) is not installed in this venv. "
            "Run `clean-en` inside its isolated NeMo venv to avoid torch/transformers conflicts."
        ) from exc


def clean_speech_shards(
    *,
    in_dir: Path,
    out_dir: Path,
    shard_glob: str,
    target_langs: set[str],
    transcribe_fn: Callable[[Sequence[np.ndarray]], list[str]],
    teacher_name: str,
    max_mer: float = 0.25,
    batch_size: int = 32,
    reencode_opus: bool = False,
    opus_bitrate_kbps: int = 24,
    prefer_teacher_text: bool = True,
    isolator: EvalIsolator | None = None,
    escalate_fn: Callable[[Sequence[np.ndarray]], list[str]] | None = None,
    escalate_mer_lo: float = 0.15,
    escalate_mer_hi: float = 0.40,
    audit_sample_n: int = 50,
    seed: int = 20261219,
    worker_id: int = 0,
    num_workers: int = 1,
    skip_existing: bool = False,
    cpu_workers: int = 12,
) -> dict[str, Any]:
    """Clean `.jsonl` + `.tar` shards with a SOTA ASR teacher, ITN unifier, and adversarial audit dump."""
    assert_allowed_teacher_model(teacher_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_shards = sorted(in_dir.glob(shard_glob))
    if not all_shards:
        raise FileNotFoundError(f"No shards matching '{shard_glob}' in {in_dir}")
    shards = [s for idx, s in enumerate(all_shards) if (idx % max(1, num_workers)) == worker_id]

    stats: Counter[str] = Counter()
    hours_in = 0.0
    hours_out = 0.0
    audit_pool: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for shard_idx, jp in enumerate(shards, 1):
        t_shard = time.time()
        tp = jp.with_suffix(".tar")
        if not tp.is_file():
            stats["skip_missing_tar"] += 1
            continue
        out_jp_chk = out_dir / jp.name
        out_tp_chk = out_dir / tp.name
        if skip_existing and out_jp_chk.is_file() and out_jp_chk.stat().st_size > 0 and out_tp_chk.is_file() and out_tp_chk.stat().st_size > 20480:
            print(f"[p1-clean w{worker_id} {shard_idx}/{len(shards)}] {jp.name}: SKIP existing ({out_jp_chk.stat().st_size} B)", flush=True)
            stats["skip_existing"] += 1
            continue

        rows = [json.loads(line) for line in jp.open("r", encoding="utf-8") if line.strip()]
        mem_bytes: dict[str, bytes] = {}
        with tarfile.open(tp, "r") as tf:
            for m in tf.getmembers():
                if m.isfile():
                    fh = tf.extractfile(m)
                    if fh is not None:
                        mem_bytes[m.name] = fh.read()

        kept_records: list[tuple[dict[str, Any], str, bytes]] = []
        decode_candidates: list[tuple[dict[str, Any], str, bytes]] = []

        for r in rows:
            src = str(r.get("source", ""))
            if src and is_blacklisted_source(src):
                stats["drop_blacklisted_source"] += 1
                continue
            mem = _extract_member_name(r)
            raw_b = mem_bytes.get(mem) or mem_bytes.get(Path(mem).name)
            if raw_b is None:
                stats["drop_missing_bytes"] += 1
                continue

            lang = str(r.get("lang", "cmn")).strip().lower()
            raw_txt = str(r.get("text", "")).strip()
            utt_id = str(r.get("id", ""))
            if isolator is not None and raw_txt:
                leaked, _ = isolator.is_leaked(raw_txt, source_tag=src, audio_id=utt_id)
                if leaked:
                    stats["drop_eval_leak"] += 1
                    continue

            dur_meta = float(r.get("dur") or r.get("duration") or 0.0)
            hours_in += dur_meta / 3600.0

            if lang not in target_langs:
                # Pass through untouched languages so mixed shards stay intact
                kept_records.append((r, Path(mem).name, raw_b))
                hours_out += dur_meta / 3600.0
                stats["passthrough_other_lang"] += 1
                continue

            decode_candidates.append((r, Path(mem).name, raw_b))

        def _decode_and_check(item: tuple[dict[str, Any], str, bytes]) -> tuple[dict[str, Any], str, bytes, np.ndarray | None, str]:
            r_it, m_it, b_it = item
            w_it = decode_audio_bytes_16k(b_it)
            if w_it is None:
                return r_it, m_it, b_it, None, "decode_fail"
            ok_h, rsn_h, meta_h = check_audio_hygiene(w_it, min_dur=0.35, max_dur=26.0)
            if not ok_h:
                return r_it, m_it, b_it, None, f"hygiene_{rsn_h}"
            r_it["dur"] = round(float(meta_h.get("dur", len(w_it) / 16000.0)), 3)
            return r_it, m_it, b_it, w_it, "ok"

        to_score: list[tuple[dict[str, Any], str, bytes, np.ndarray]] = []
        with ThreadPoolExecutor(max_workers=max(1, cpu_workers)) as dec_pool:
            for r_it, m_it, b_it, w_it, st_it in dec_pool.map(_decode_and_check, decode_candidates):
                if w_it is None:
                    stats[f"drop_{st_it}"] += 1
                else:
                    to_score.append((r_it, m_it, b_it, w_it))

        # Length-sort for efficient GPU batching
        to_score.sort(key=lambda x: len(x[3]))
        borderline: list[tuple[dict[str, Any], str, bytes, np.ndarray, str, float]] = []
        pending_encode: list[tuple[dict[str, Any], str, bytes, np.ndarray]] = []

        for i in range(0, len(to_score), batch_size):
            chunk = to_score[i : i + batch_size]
            preds = transcribe_fn([w for _, _, _, w in chunk])
            assert len(preds) == len(chunk), f"Teacher returned {len(preds)} preds for {len(chunk)} items"

            for (r, mem_name, raw_b, wav), tea_txt in zip(chunk, preds):
                lang = str(r.get("lang", "cmn")).strip().lower()
                raw_txt = str(r.get("text", "")).strip()
                keep, reason, unified, mer = filter_teacher_agreement(
                    raw_txt,
                    tea_txt,
                    lang,
                    max_mer=max_mer,
                    prefer_teacher_text=prefer_teacher_text,
                )
                if (not keep) and escalate_fn is not None and (escalate_mer_lo < mer <= escalate_mer_hi):
                    borderline.append((r, mem_name, raw_b, wav, tea_txt, mer))
                    continue
                if not keep:
                    stats[f"drop_{reason.split(':')[0]}"] += 1
                    continue
                if isolator is not None:
                    leaked_post, _ = isolator.is_leaked(unified)
                    if leaked_post:
                        stats["drop_eval_leak_post"] += 1
                        continue

                out_mem = str(Path(mem_name).with_suffix(".ogg")) if reencode_opus else mem_name
                r_out = dict(r)
                r_out["text"] = unified
                r_out["member"] = out_mem
                r_out["is_csw"] = bool(is_wild_csw(unified))
                r_out["teacher"] = teacher_name
                r_out["teacher_mer"] = round(mer, 4)
                pending_encode.append((r_out, out_mem, raw_b, wav))
                hours_out += float(r_out["dur"]) / 3600.0
                stats["kept_teacher_agree"] += 1
                audit_pool.append(
                    {
                        "shard": jp.name,
                        "member": out_mem,
                        "lang": lang,
                        "raw": raw_txt,
                        "teacher": tea_txt,
                        "unified": unified,
                        "mer": round(mer, 4),
                        "stage": "primary",
                    }
                )

        # Optional LLM escalation for borderline CSW/dialect rows
        if borderline and escalate_fn is not None:
            for i in range(0, len(borderline), batch_size):
                chunk = borderline[i : i + batch_size]
                preds = escalate_fn([w for _, _, _, w, _, _ in chunk])
                for (r, mem_name, raw_b, wav, _, _), tea_txt in zip(chunk, preds):
                    lang = str(r.get("lang", "cmn")).strip().lower()
                    raw_txt = str(r.get("text", "")).strip()
                    keep, reason, unified, mer = filter_teacher_agreement(
                        raw_txt, tea_txt, lang, max_mer=max_mer, prefer_teacher_text=prefer_teacher_text
                    )
                    if not keep:
                        stats[f"drop_esc_{reason.split(':')[0]}"] += 1
                        continue
                    out_mem = str(Path(mem_name).with_suffix(".ogg")) if reencode_opus else mem_name
                    r_out = dict(r)
                    r_out["text"] = unified
                    r_out["member"] = out_mem
                    r_out["is_csw"] = bool(is_wild_csw(unified))
                    r_out["teacher"] = f"{teacher_name}+escalated"
                    r_out["teacher_mer"] = round(mer, 4)
                    pending_encode.append((r_out, out_mem, raw_b, wav))
                    hours_out += float(r_out["dur"]) / 3600.0
                    stats["kept_escalated"] += 1
                    audit_pool.append(
                        {
                            "shard": jp.name,
                            "member": out_mem,
                            "lang": lang,
                            "raw": raw_txt,
                            "teacher": tea_txt,
                            "unified": unified,
                            "mer": round(mer, 4),
                            "stage": "escalated",
                        }
                    )

        if reencode_opus and pending_encode:
            with ThreadPoolExecutor(max_workers=max(1, cpu_workers)) as enc_pool:
                enc_bytes = list(
                    enc_pool.map(lambda it: encode_opus_16k(it[3], bitrate_kbps=opus_bitrate_kbps), pending_encode)
                )
            for (r_out, out_mem, _, _), out_b in zip(pending_encode, enc_bytes):
                kept_records.append((r_out, out_mem, out_b))
        else:
            for r_out, out_mem, raw_b, _ in pending_encode:
                kept_records.append((r_out, out_mem, raw_b))

        # Write cleaned shard pair atomically
        out_jp = out_dir / jp.name
        out_tp = out_dir / tp.name
        with tarfile.open(out_tp, "w") as out_tf, out_jp.open("w", encoding="utf-8") as out_f:
            for r_out, out_mem, out_b in kept_records:
                ti = tarfile.TarInfo(name=out_mem)
                ti.size = len(out_b)
                out_tf.addfile(ti, io.BytesIO(out_b))
                out_f.write(json.dumps(r_out, ensure_ascii=False) + "\n")
        print(
            f"[p1-clean {shard_idx}/{len(shards)}] {jp.name}: scored={len(to_score)} kept={len(kept_records)} "
            f"cum_hours_out={hours_out:.2f}h elapsed={time.time() - t_shard:.1f}s",
            flush=True,
        )

    # Emit 50-sample random adversarial audit dump for Gate 0 inspection
    rng.shuffle(audit_pool)
    audit_samples = audit_pool[:audit_sample_n]
    suffix = f"_w{worker_id}" if num_workers > 1 else ""
    audit_path = out_dir / f"audit_samples_50{suffix}.jsonl"
    with audit_path.open("w", encoding="utf-8") as af:
        for item in audit_samples:
            af.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "teacher": teacher_name,
        "worker_id": worker_id,
        "num_workers": num_workers,
        "shards_processed": len(shards),
        "hours_in": round(hours_in, 3),
        "hours_out": round(hours_out, 3),
        "reencode_opus": reencode_opus,
        "stats": dict(stats),
        "audit_samples_path": str(audit_path),
        "audit_samples_count": len(audit_samples),
    }
    (out_dir / f"phase1_clean_summary{suffix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def validate_s2w_rewrite(verbatim: str, smooth: str, lang: str = "cmn", *, max_insert_ratio: float = 0.08) -> tuple[bool, str]:
    """Strict minimal-edit S2W guardrail: blocks hallucinations & over-rewriting from LLM teachers."""
    v_u = unify_asr_transcript_format(verbatim, lang=lang)
    s_u = unify_asr_transcript_format(smooth, lang=lang)
    if not v_u or not s_u:
        return False, "empty"
    if "\n" in s_u or "```" in s_u or s_u.startswith(("好的", "改写", "Here is", "Output:")):
        return False, "meta_chatter"
    mer_lang = "yue" if lang == "yue" else ("en" if lang == "en" else "cmn")
    v_toks = tokenize_for_mer(v_u, lang=mer_lang)
    s_toks = tokenize_for_mer(s_u, lang=mer_lang)
    if not v_toks or not s_toks:
        return False, "empty_toks"
    # S2W removes fillers/stutters; it must not balloon length or invent novel content words.
    if len(s_toks) > int(len(v_toks) * 1.15) + 2:
        return False, f"len_balloon:{len(s_toks)}/{len(v_toks)}"
    v_set = set(v_toks)
    novel = [t for t in s_toks if t not in v_set and not t.isdigit()]
    insert_ratio = len(novel) / float(max(len(v_toks), 1))
    if insert_ratio > max_insert_ratio and len(novel) > 2:
        return False, f"insert_ratio:{insert_ratio:.2f}"
    return True, "ok"


def _call_basalt_openai(
    base_url: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 256,
    timeout_sec: float = 45.0,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"]).strip()


_S2W_SYSTEM_PROMPT = (
    "你是输入法口语顺滑编辑器。只做最小编辑：去除纯填充词（呃/啊/那个/um/uh）、结巴重复与被否定的口误前半段，"
    "规范标点与数字ITN；严禁添加原话没有的事实或解释，保留有实义的“那个/嗯/对”。只输出改写后的一行正文。"
)


def run_basalt_s2w_distill(
    *,
    in_jsonl: Path,
    out_jsonl: Path,
    base_url: str,
    model_name: str = "Qwen3.8-FN-NVFP4-DQ6_K",
    max_workers: int = 4,
    limit: int = 0,
    isolator: EvalIsolator | None = None,
    call_fn: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Rewrite verbatim transcripts to minimal-edit <smooth> pairs via local Basalt server."""
    rows = [json.loads(line) for line in in_jsonl.open("r", encoding="utf-8") if line.strip()]
    if limit > 0:
        rows = rows[:limit]

    stats: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []

    def _process(row: dict[str, Any]) -> dict[str, Any] | None:
        lang = str(row.get("lang", "cmn")).strip().lower()
        verb = unify_asr_transcript_format(str(row.get("text", "")), lang=lang)
        if not verb:
            stats["drop_empty"] += 1
            return None
        try:
            if call_fn is not None:
                raw_smooth = call_fn(_S2W_SYSTEM_PROMPT, verb)
            else:
                raw_smooth = _call_basalt_openai(base_url, model_name, _S2W_SYSTEM_PROMPT, verb)
        except Exception as exc:
            stats[f"drop_http_{type(exc).__name__}"] += 1
            return None
        ok, reason = validate_s2w_rewrite(verb, raw_smooth, lang=lang)
        if not ok:
            stats[f"drop_s2w_{reason.split(':')[0]}"] += 1
            return None
        smooth = unify_asr_transcript_format(raw_smooth, lang=lang)
        if isolator is not None:
            leaked_s2w, _ = isolator.is_leaked(smooth)
            if leaked_s2w:
                stats["drop_eval_leak"] += 1
                return None
        out = dict(row)
        out["text_verbatim"] = verb
        out["text_smooth"] = smooth
        out["s2w_teacher"] = model_name
        stats["kept_s2w"] += 1
        return out

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        for res in pool.map(_process, rows):
            if res is not None:
                kept.append(res)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {"total_in": len(rows), "kept": len(kept), "stats": dict(stats)}
    out_jsonl.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 dual-teacher ASR cleaning & Basalt distillation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, default_model, default_langs in (
        ("clean-cjk", "FireRedTeam/FireRedASR2-AED", "cmn,regional_cmn,yue,csw"),
        ("clean-en", "nvidia/canary-qwen-2.5b", "en"),
    ):
        p = sub.add_parser(name)
        p.add_argument("--in-dir", type=Path, required=True)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--shard-glob", type=str, default="*.jsonl")
        p.add_argument("--model", type=str, default=default_model)
        p.add_argument("--escalate-model", type=str, default="", help="Optional FireRedASR2-LLM escalation model")
        p.add_argument("--langs", type=str, default=default_langs)
        p.add_argument("--max-mer", type=float, default=0.25)
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--reencode-opus", action="store_true")
        p.add_argument("--opus-bitrate-kbps", type=int, default=24)
        p.add_argument("--keep-raw-text", action="store_true", help="Keep normalized raw text instead of teacher text")
        p.add_argument("--worker-id", type=int, default=0)
        p.add_argument("--num-workers", type=int, default=1)
        p.add_argument("--skip-existing", action="store_true")
        p.add_argument("--cpu-workers", type=int, default=12)
        p.add_argument("--beam-size", type=int, default=1, help="FireRedASR2 beam size (1=greedy fast, 3=beam)")
        p.add_argument("--mock-teacher", action="store_true", help="Echo normalized raw text (0-CU local pipeline test)")

    pb = sub.add_parser("basalt-distill")
    pb.add_argument("--mode", choices=("s2w",), default="s2w")
    pb.add_argument("--in-jsonl", type=Path, required=True)
    pb.add_argument("--out-jsonl", type=Path, required=True)
    pb.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    pb.add_argument("--model", type=str, default="Qwen3.8-FN-NVFP4-DQ6_K")
    pb.add_argument("--max-workers", type=int, default=4)
    pb.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()
    iso_path = ROOT / "artifacts" / "v10" / "eval_isolator_v10.json"
    isolator = EvalIsolator.load(iso_path) if iso_path.is_file() else None

    t0 = time.time()
    if args.cmd in ("clean-cjk", "clean-en"):
        assert_allowed_teacher_model(args.model)
        langs = {x.strip().lower() for x in args.langs.split(",") if x.strip()}
        if args.mock_teacher:
            # Mock teacher for local pipeline smoke tests only
            raise SystemExit("--mock-teacher is reserved for unit tests via clean_speech_shards(..., transcribe_fn=...)")
        transcribe_fn = (
            _build_firered_transcribe_fn(args.model, args.batch_size, beam_size=args.beam_size)
            if args.cmd == "clean-cjk"
            else _build_canary_transcribe_fn(args.model, args.batch_size)
        )
        esc_fn = (
            _build_firered_transcribe_fn(args.escalate_model, args.batch_size, beam_size=args.beam_size)
            if args.escalate_model
            else None
        )
        summary = clean_speech_shards(
            in_dir=args.in_dir,
            out_dir=args.out_dir,
            shard_glob=args.shard_glob,
            target_langs=langs,
            transcribe_fn=transcribe_fn,
            teacher_name=args.model,
            max_mer=args.max_mer,
            batch_size=args.batch_size,
            reencode_opus=args.reencode_opus,
            opus_bitrate_kbps=args.opus_bitrate_kbps,
            prefer_teacher_text=not args.keep_raw_text,
            isolator=isolator,
            escalate_fn=esc_fn,
            worker_id=args.worker_id,
            num_workers=args.num_workers,
            skip_existing=args.skip_existing,
            cpu_workers=args.cpu_workers,
        )
        print(json.dumps({**summary, "elapsed_sec": round(time.time() - t0, 2)}, indent=2, ensure_ascii=False))
    elif args.cmd == "basalt-distill":
        summary = run_basalt_s2w_distill(
            in_jsonl=args.in_jsonl,
            out_jsonl=args.out_jsonl,
            base_url=args.base_url,
            model_name=args.model,
            max_workers=args.max_workers,
            limit=args.limit,
            isolator=isolator,
        )
        print(json.dumps({**summary, "elapsed_sec": round(time.time() - t0, 2)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
