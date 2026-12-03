"""Precompute calibrated Teacher candidate scores (Tier 1 plain LM & Tier 2 pinyin-conditioned)
over K-fold OOF hard-negative JSONL for Stage 2 Teacher->Student rerank distillation,
plus Tier-3 beam-search pinyin-to-Hanzi generation helper for dev-only R&D evaluation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import SongyanLM
from .tokenizer import BOS_ID, EOS_ID, SongyanTokenizer


@torch.no_grad()
def score_candidates_batch(
    model: SongyanLM,
    tok: SongyanTokenizer,
    ctx_str: str,
    cands: list[str],
    device: torch.device,
    dtype: torch.dtype,
    use_self_norm: bool = True,
) -> list[float]:
    """Score candidates given shared context prefix (matches C++ sylm_score_candidates)."""
    ctx_ids = tok.encode(ctx_str, add_bos=True)
    max_ctx = max(1, model.cfg.max_seq_len - 48)
    if len(ctx_ids) > max_ctx:
        ctx_ids = ctx_ids[-max_ctx:]

    cand_toks = [tok.encode(c, add_bos=False) for c in cands]
    ctx_t = torch.tensor([ctx_ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
        ctx_h, base_cache, base_conv = model.forward_hidden(ctx_t, start_pos=0)
        last_h = ctx_h[:, -1, :]  # [1, D]
        emb_w = model.tok_emb.weight if model.lm_head is None else model.lm_head.weight
        start_pos = len(ctx_ids)

        multi_indices = [i for i, cids in enumerate(cand_toks) if len(cids) > 1]
        h_multi = None
        if multi_indices:
            max_suf = max(len(cand_toks[i]) - 1 for i in multi_indices)
            B_m = len(multi_indices)
            inp = torch.zeros((B_m, max_suf), dtype=torch.long, device=device)
            for b_i, idx_c in enumerate(multi_indices):
                cids = cand_toks[idx_c]
                inp[b_i, : len(cids) - 1] = torch.tensor(cids[:-1], dtype=torch.long, device=device)
            exp_cache = [(k.expand(B_m, -1, -1, -1), v.expand(B_m, -1, -1, -1)) for k, v in base_cache]
            exp_conv = [c.expand(B_m, -1, -1) if c is not None else None for c in base_conv]
            h_multi, _, _ = model.forward_hidden(inp, kv_caches=exp_cache, conv_states=exp_conv, start_pos=start_pos)
        multi_pos = {idx_c: b_i for b_i, idx_c in enumerate(multi_indices)}

        out_scores: list[float] = []
        if use_self_norm:
            for idx_c, cids in enumerate(cand_toks):
                if not cids:
                    out_scores.append(-100.0)
                    continue
                s = torch.dot(last_h[0].float(), emb_w[cids[0]].float())
                if len(cids) > 1:
                    b_i = multi_pos[idx_c]
                    h_r = h_multi[b_i, : len(cids) - 1].float()
                    t_emb = emb_w[torch.tensor(cids[1:], dtype=torch.long, device=device)].float()
                    s = s + (h_r * t_emb).sum()
                out_scores.append(round(float(s.item()), 4))
        else:
            l0 = F.log_softmax(F.linear(last_h[0].float(), emb_w.float()), dim=-1)
            for idx_c, cids in enumerate(cand_toks):
                if not cids:
                    out_scores.append(-100.0)
                    continue
                s = float(l0[cids[0]].item())
                if len(cids) > 1:
                    b_i = multi_pos[idx_c]
                    h_r = h_multi[b_i, : len(cids) - 1].float()
                    lp = F.log_softmax(F.linear(h_r, emb_w.float()), dim=-1)
                    t_idx = torch.tensor(cids[1:], dtype=torch.long, device=device)
                    s += float(lp[torch.arange(len(cids) - 1, device=device), t_idx].sum().item())
                out_scores.append(round(s, 4))
    return out_scores


@torch.no_grad()
def generate_pinyin_beam(
    model: SongyanLM,
    tok: SongyanTokenizer,
    ctx_str: str,
    syllables: list[str],
    valid_char_ids_by_syl: dict[str, list[int]],
    device: torch.device,
    dtype: torch.dtype,
    beam_width: int = 4,
) -> list[tuple[str, float]]:
    """Tier-3 R&D: constrained syllable-by-syllable beam search from <PY> syl_1..syl_n <HZ>."""
    if not syllables or not tok.is_pinyin_aware:
        return []
    prompt = tok.format_pinyin_prompt(ctx_str, syllables)
    ctx_ids = tok.encode(prompt, add_bos=True)
    if len(ctx_ids) + len(syllables) + 2 >= model.cfg.max_seq_len:
        return []

    emb_w = (model.tok_emb.weight if model.lm_head is None else model.lm_head.weight).float()
    ctx_t = torch.tensor([ctx_ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
        ctx_h, base_cache, base_conv = model.forward_hidden(ctx_t, start_pos=0)

    # Maintain beam states: (token_ids_list, cumulative_logp, kv_cache, conv_state, last_hidden)
    beams = [([], 0.0, base_cache, base_conv, ctx_h[:, -1, :].float())]
    base_pos = len(ctx_ids)

    for step_idx, syl in enumerate(syllables):
        allowed = valid_char_ids_by_syl.get(syl)
        if not allowed:
            return []
        allowed_t = torch.tensor(allowed, dtype=torch.long, device=device)
        allowed_emb = emb_w[allowed_t]  # [M, D]

        next_candidates = []
        for seq_ids, cum_lp, kv_c, conv_c, h_last in beams:
            logits = F.linear(h_last[0], allowed_emb)  # [M]
            logp = F.log_softmax(logits, dim=-1)
            k = min(beam_width, len(allowed))
            top_v, top_i = torch.topk(logp, k)
            for v_sc, idx_m in zip(top_v.tolist(), top_i.tolist()):
                tid = allowed[idx_m]
                next_candidates.append((cum_lp + v_sc, seq_ids + [tid], tid, kv_c, conv_c))

        next_candidates.sort(key=lambda x: -x[0])
        top_next = next_candidates[:beam_width]
        if step_idx == len(syllables) - 1:
            return [(tok.decode(seq), round(sc, 4)) for sc, seq, *_ in top_next]

        new_beams = []
        pos = base_pos + step_idx
        for sc, seq, tid, kv_c, conv_c in top_next:
            t_in = torch.tensor([[tid]], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                h_n, kv_n, conv_n = model.forward_hidden(t_in, kv_caches=kv_c, conv_states=conv_c, start_pos=pos)
            new_beams.append((seq, sc, kv_n, conv_n, h_n[:, -1, :].float()))
        beams = new_beams

    return []


def prescore_oof_jsonl(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    tok = SongyanTokenizer.load(args.tokenizer)
    model = SongyanLM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    print(f"[oof-score] Loaded Teacher ({cfg.param_count_estimate()/1e6:.2f}M) on {device}", flush=True)

    rows = [json.loads(l) for l in Path(args.in_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_t1_win = 0
    n_t2_win = 0
    n_py = 0
    with out_p.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows, 1):
            cands = [row["target"]] + row["negatives"]
            s_t1 = score_candidates_batch(model, tok, row.get("context", ""), cands, device, dtype, use_self_norm=False)
            row["teacher_scores"] = s_t1
            if s_t1[0] >= max(s_t1[1:]):
                n_t1_win += 1
            if tok.is_pinyin_aware and row.get("syllables"):
                py_ctx = tok.format_pinyin_prompt(row.get("context", ""), row["syllables"])
                s_t2 = score_candidates_batch(model, tok, py_ctx, cands, device, dtype, use_self_norm=False)
                row["teacher_scores_py"] = s_t2
                n_py += 1
                if s_t2[0] >= max(s_t2[1:]):
                    n_t2_win += 1
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 5000 == 0 or i == len(rows):
                print(
                    f"[oof-score] {i:,}/{len(rows):,} | T1_acc={100*n_t1_win/i:.2f}% "
                    f"| T2_acc={100*n_t2_win/max(1,n_py):.2f}% | {time.time()-t0:.0f}s",
                    flush=True,
                )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--in-jsonl", required=True)
    p.add_argument("--out-jsonl", required=True)
    prescore_oof_jsonl(p.parse_args())


if __name__ == "__main__":
    main()
