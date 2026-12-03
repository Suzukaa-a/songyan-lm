"""Offline IME evaluation harness for SongyanLM.

Evaluates all dual-mode capabilities on a single unified benchmark:
  1. Rerank-CN (Pure Chinese context disambiguation)
  2. Rerank-CSW (Chinese-English code-switching)
  3. Rerank-T9 (Nine-key ambiguous candidates)
  4. Next-Word / Next-Phrase Prediction (hit@6)
  5. Smart Punctuation Prediction (hit@3)
  6. Self-Normalization calibration (mean |log Z|, verifying dot-product ~= log_softmax)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .model import SongyanLM
from .tokenizer import SongyanTokenizer


def evaluate_ime(
    model: SongyanLM,
    tokenizer: SongyanTokenizer,
    benchmark_path: str | Path,
    use_self_norm: bool = True,
) -> dict[str, Any]:
    model.eval()
    data = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    report: dict[str, Any] = {}

    # 1-5. Reranking benchmarks (26-key CN, CSW, 9-key T9, 18-key merged, modern internet slang)
    for split in ("rerank_cn", "rerank_csw", "rerank_t9", "rerank_merged18", "rerank_slang", "slang_rerank"):
        if split not in data:
            continue
        cases = data[split]
        correct_sn = 0
        correct_exact = 0
        details = []
        for item in cases:
            ctx_ids = tokenizer.encode(item["context"], add_bos=True)
            cand_ids = [tokenizer.encode(c) for c in item["candidates"]]
            scores_sn = model.score_candidates(ctx_ids, cand_ids, use_self_norm=True)
            scores_ex = model.score_candidates(ctx_ids, cand_ids, use_self_norm=False)
            pred_sn = item["candidates"][int(max(range(len(scores_sn)), key=lambda i: scores_sn[i]))]
            pred_ex = item["candidates"][int(max(range(len(scores_ex)), key=lambda i: scores_ex[i]))]
            if pred_sn == item["target"]:
                correct_sn += 1
            if pred_ex == item["target"]:
                correct_exact += 1
            details.append({
                "target": item["target"],
                "pred_sn": pred_sn,
                "pred_exact": pred_ex,
                "ok": pred_sn == item["target"],
            })
        n = max(1, len(cases))
        report[split] = {
            "acc_self_norm": round(correct_sn / n, 4),
            "acc_exact": round(correct_exact / n, 4),
            "correct": correct_sn,
            "total": len(cases),
        }

    # 4. Next-word / Next-phrase prediction (beam search)
    nw_cases = data.get("next_word", [])
    if nw_cases:
        nw_hits = 0
        nw_samples = []
        for item in nw_cases:
            ctx_ids = tokenizer.encode(item["context"], add_bos=True)
            preds = model.predict_next(ctx_ids, beam_width=6, max_steps=3, top_k=8)
            pred_strs = [tokenizer.decode(seq) for seq, _ in preds]
            hit = any(
                any(p.startswith(acc) or acc.startswith(p) for acc in item["acceptable"] if p)
                for p in pred_strs[:6]
            )
            if hit:
                nw_hits += 1
            nw_samples.append({"context": item["context"], "top5": pred_strs[:5], "hit": hit})
        report["next_word"] = {
            "hit_at_6": round(nw_hits / max(1, len(nw_cases)), 4),
            "hits": nw_hits,
            "total": len(nw_cases),
            "samples": nw_samples[:5],
        }

    # 5. Smart punctuation prediction
    punc_cases = data.get("punctuation", [])
    if punc_cases:
        punc_hits = 0
        for item in punc_cases:
            ctx_ids = tokenizer.encode(item["context"], add_bos=True)
            preds = model.predict_next(ctx_ids, beam_width=5, max_steps=1, top_k=5)
            pred_strs = [tokenizer.decode(seq) for seq, _ in preds]
            if any(p in item["expected"] for p in pred_strs[:3]):
                punc_hits += 1
        report["punctuation"] = {
            "hit_at_3": round(punc_hits / max(1, len(punc_cases)), 4),
            "hits": punc_hits,
            "total": len(punc_cases),
        }

    # 6. Measure Self-Normalization calibration |log Z|
    device = model.tok_emb.weight.device
    log_z_vals = []
    cal_cases = data.get("rerank_cn") or data.get("rerank_slang") or []
    with torch.no_grad():
        for item in cal_cases[:8]:
            ctx_ids = tokenizer.encode(item["context"], add_bos=True)
            t = torch.tensor([ctx_ids], dtype=torch.long, device=device)
            h, _, _ = model.forward_hidden(t)
            logits = model.project(h)
            lz = torch.logsumexp(logits.float(), dim=-1).abs().mean().item()
            log_z_vals.append(lz)
    report["mean_abs_log_z"] = round(sum(log_z_vals) / max(1, len(log_z_vals)), 4)

    return report
