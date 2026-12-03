"""Stage 2: IME Hard-Negative Ranking & Calibration Fine-Tuning for SongyanLM.

Takes a Stage-1 pretrained SongyanLM checkpoint (with QAT-INT4 enabled) and fine-tunes it
jointly on:
  1. Real homophone (26-key), T9 digit-collision (9-key), and CN-EN code-switching hard
     negatives mined dynamically from fresh Chinese + colloquial + CSW text (via pypinyin).
  2. Standard Causal LM + Self-Normalization regularization to preserve Next-Word Prediction,
     Prefix Completion, and Smart Punctuation with zero catastrophic forgetting.

Never touches eval/benchmark_v2.json during training.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import ModelConfig
from .data import EvalIsolator, iter_mixed_corpus
from .eval_ime import evaluate_ime
from .export import export_sylm
from .kfold_mine import load_oof_samples
from .model import SongyanLM
from .rerank_losses import char_match_ratio, compute_rerank_loss
from .tokenizer import BOS_ID, SongyanTokenizer

def _build_fold_table(groups: list[str]) -> dict[int, str]:
    table: dict[int, str] = {}
    for idx, grp in enumerate(groups):
        code = chr(ord("A") + idx)
        for ch in grp:
            table[ord(ch)] = code
    return table


# Exact folding tables matching Songyan's BuiltinLayouts (phone9, merged14, merged18)
_FOLD_TABLES = {
    "phone9": _build_fold_table(["abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"]),
    "merged14": _build_fold_table(
        ["qw", "er", "ty", "ui", "op", "as", "df", "gh", "jk", "l", "zx", "cv", "bn", "m"]
    ),
    "merged18": _build_fold_table(
        ["q", "we", "rt", "y", "u", "io", "p", "a", "sd", "fg", "h", "jk", "l", "z", "xc", "v", "bn", "m"]
    ),
}
_CJK_WORD_RE = re.compile(r"[\u4e00-\u9fff]{2,4}")
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{1,12}")


def to_pinyin_key(word: str) -> str:
    from pypinyin import lazy_pinyin

    return "".join(lazy_pinyin(word))


def fold_key(py: str, layout: str) -> str:
    return py.lower().translate(_FOLD_TABLES[layout])


def load_verified_pinyin_map(lexicon_json: str | None) -> dict[str, str]:
    """Load verified word -> toneless pinyin key map from lexicon JSON."""
    if not lexicon_json or not Path(lexicon_json).is_file():
        return {}
    data = json.loads(Path(lexicon_json).read_text(encoding="utf-8"))
    best: dict[str, tuple[int, str]] = {}
    for row in data.get("entries", []):
        w, py, f = row[0], row[1], int(row[2])
        if len(w) in (2, 3):
            key = py.replace(" ", "")
            if key.isalpha() and (w not in best or f > best[w][0]):
                best[w] = (f, key)
    out = {w: k for w, (_, k) in best.items()}
    print(f"[stage2] Loaded {len(out):,} verified Qwen+Unihan 2..3-char word readings from {lexicon_json}", flush=True)
    return out


def build_hard_negative_samples(
    max_docs: int = 15_000,
    max_samples: int = 40_000,
    seed: int = 2026,
    lexicon_json: str | None = None,
    eval_blocklist_path: str | None = None,
) -> list[dict]:
    """Mine real 26-key homophone, 18-key/14-key/9-key merged-key collision, and CN-EN CSW triplets."""
    rng = random.Random(seed)
    verified_py = load_verified_pinyin_map(lexicon_json)
    docs: list[str] = []
    py_buckets: dict[str, set[str]] = defaultdict(set)
    fold_buckets: dict[str, dict[str, set[str]]] = {
        k: defaultdict(set) for k in _FOLD_TABLES
    }
    cjk_pool_by_len: dict[int, list[str]] = defaultdict(list)

    if verified_py:
        for w, py in verified_py.items():
            py_buckets[py].add(w)
            for lname in _FOLD_TABLES:
                fold_buckets[lname][fold_key(py, lname)].add(w)

    print(f"[stage2] Mining 26/18/14/9-key collision buckets from {max_docs} fresh docs (verified_lexicon={bool(verified_py)})...", flush=True)
    for doc in iter_mixed_corpus(max_docs_per_source=max_docs, seed=seed, eval_blocklist_path=eval_blocklist_path):
        for seg in re.split(r"[\n。！？]", doc):
            seg = seg.strip()
            if 16 <= len(seg) <= 120:
                docs.append(seg)
                if not verified_py:
                    for m in _CJK_WORD_RE.finditer(seg):
                        w = m.group(0)
                        if len(w) in (2, 3):
                            py = to_pinyin_key(w)
                            if py.isalpha():
                                py_buckets[py].add(w)
                                for lname in _FOLD_TABLES:
                                    fold_buckets[lname][fold_key(py, lname)].add(w)
        if len(docs) >= max_docs * 2:
            break

    for words in py_buckets.values():
        for w in words:
            if len(cjk_pool_by_len[len(w)]) < 5000:
                cjk_pool_by_len[len(w)].append(w)

    py_lists = {k: list(v) for k, v in py_buckets.items() if len(v) >= 2}
    fold_lists = {
        lname: {k: list(v) for k, v in b.items() if len(v) >= 2}
        for lname, b in fold_buckets.items()
    }
    print(
        "[stage2] Mined collision groups: "
        f"26-key={len(py_lists):,}, "
        + ", ".join(f"{ln}={len(fl):,}" for ln, fl in fold_lists.items()),
        flush=True,
    )

    layout_names = list(_FOLD_TABLES.keys())
    samples: list[dict] = []
    rng.shuffle(docs)
    for seg in docs:
        if len(samples) >= max_samples:
            break
        # 1. CN-EN code-switching sample
        en_matches = [m for m in _ASCII_WORD_RE.finditer(seg) if m.start() >= 6]
        if en_matches and rng.random() < 0.35:
            m = rng.choice(en_matches)
            target = m.group(0)
            ctx = seg[: m.start()]
            negs = rng.sample(cjk_pool_by_len[2], min(3, len(cjk_pool_by_len[2])))
            if len(negs) >= 2:
                samples.append({"context": ctx, "target": target, "negatives": negs, "kind": "csw"})
                continue

        # 2. Chinese 26-key homophone + 18-key / 14-key / 9-key merged-key collision sample
        if verified_py:
            # Find verified 2..3-char lexicon words occurring at offset >= 6 in seg
            cands_in_seg = []
            L = len(seg)
            for pos in range(6, L - 1):
                for wl in (3, 2):
                    if pos + wl <= L:
                        sub = seg[pos : pos + wl]
                        if sub in verified_py:
                            cands_in_seg.append((pos, sub, verified_py[sub]))
                            break
            if not cands_in_seg:
                continue
            pos, target, py = rng.choice(cands_in_seg)
            ctx = seg[:pos]
        else:
            cjk_matches = [m for m in _CJK_WORD_RE.finditer(seg) if m.start() >= 6 and len(m.group(0)) in (2, 3)]
            if not cjk_matches:
                continue
            m = rng.choice(cjk_matches)
            target = m.group(0)
            ctx = seg[: m.start()]
            py = to_pinyin_key(target)

        cand_negs: list[str] = []
        # Pick either exact 26-key homophones or one of Songyan's merged-key layouts (18 / 14 / 9)
        if rng.random() < 0.35 and py in py_lists:
            cand_negs.extend([w for w in py_lists[py] if w != target])
        chosen_layout = rng.choice(layout_names)
        fkey = fold_key(py, chosen_layout)
        if len(cand_negs) < 3 and fkey in fold_lists[chosen_layout]:
            cand_negs.extend([w for w in fold_lists[chosen_layout][fkey] if w != target and w not in cand_negs])
        if not cand_negs:
            continue
        rng.shuffle(cand_negs)
        samples.append({"context": ctx, "target": target, "negatives": cand_negs[:3], "kind": chosen_layout})

    print(f"[stage2] Built {len(samples):,} hard-negative ranking samples.", flush=True)
    return samples


def train_stage2(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    tokenizer = SongyanTokenizer.load(args.tokenizer)
    model = SongyanLM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    if cfg.use_qat_int4:
        model.set_qat_enabled(True)

    # Frozen Stage-1 reference model for KL anchoring so ranking fine-tuning preserves
    # long-context next-word/phrase generation fluency.
    ref_model: SongyanLM | None = None
    if args.kl_weight > 0.0:
        ref_model = SongyanLM(cfg).to(device)
        ref_model.load_state_dict(ckpt["state_dict"], strict=False)
        if cfg.use_qat_int4:
            ref_model.set_qat_enabled(True)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    if args.eval_path:
        rep0 = evaluate_ime(model, tokenizer, args.eval_path)
        print(f"[stage2 init eval] {json.dumps(rep0, ensure_ascii=False)}", flush=True)

    isolator = None
    if args.eval_blocklist:
        from .v9_corpus import load_merged_isolator

        isolator = load_merged_isolator(args.eval_blocklist, args.extra_blocklist or None)
    oof_samples: list[dict] = []
    if args.oof_jsonl:
        oof_samples = load_oof_samples(args.oof_jsonl, isolator=isolator)

    anchor_arr = None
    anchor_max_start = 0
    anchor_seq_len = min(128, cfg.max_seq_len)
    if args.anchor_tokens:
        anchor_arr = np.load(args.anchor_tokens, mmap_mode="r")
        anchor_max_start = len(anchor_arr) - anchor_seq_len - 2
        assert anchor_max_start > 1024, f"Anchor token buffer too small: {len(anchor_arr)}"
        print(
            f"[stage2] Loaded punctuated anchor buffer: {len(anchor_arr)/1e6:.2f}M tokens "
            f"(batch={args.anchor_batch}x{anchor_seq_len}) from {args.anchor_tokens}",
            flush=True,
        )
    np_rng = np.random.default_rng(args.seed + 997)
    anchor_offsets = np.arange(anchor_seq_len + 1, dtype=np.int64)[None, :]

    samples = build_hard_negative_samples(
        max_docs=args.mine_docs,
        max_samples=args.max_samples,
        seed=args.seed,
        lexicon_json=args.lexicon_json or None,
        eval_blocklist_path=args.eval_blocklist or None,
    ) if (not oof_samples or args.oof_ratio < 1.0) else []
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    rng = random.Random(args.seed)
    t0 = time.time()
    model.train()

    for step in range(1, args.steps + 1):
        progress = step / max(1, args.steps)
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = []
        for _ in range(args.batch_size):
            if oof_samples and (not samples or rng.random() < args.oof_ratio):
                batch.append(rng.choice(oof_samples))
            else:
                batch.append(rng.choice(samples))
        optimizer.zero_grad(set_to_none=True)

        rank_losses = []
        lm_losses = []
        sn_losses = []
        kl_losses = []

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            for item in batch:
                use_py_ctx = (
                    args.pinyin_prompt_prob > 0.0
                    and tokenizer.is_pinyin_aware
                    and bool(item.get("syllables"))
                    and rng.random() < args.pinyin_prompt_prob
                )
                ctx_str = (
                    tokenizer.format_pinyin_prompt(item["context"], item["syllables"])
                    if use_py_ctx
                    else item["context"]
                )
                ctx_ids = tokenizer.encode(ctx_str, add_bos=True)
                max_ctx = max(1, cfg.max_seq_len - 40)
                if len(ctx_ids) > max_ctx:
                    ctx_ids = ctx_ids[-max_ctx:]
                cands = [item["target"]] + item["negatives"]
                cand_toks = [tokenizer.encode(c, add_bos=False) for c in cands]

                # Score each candidate with exact differentiable self-normalized log-prob
                ctx_t = torch.tensor([ctx_ids], dtype=torch.long, device=device)
                ctx_h, base_cache, base_conv = model.forward_hidden(ctx_t, start_pos=0)
                last_h = ctx_h[:, -1, :]  # [1, D]
                emb_w = model.tok_emb.weight if model.lm_head is None else model.lm_head.weight
                start_pos = len(ctx_ids)

                if ref_model is not None and anchor_arr is None:
                    with torch.no_grad():
                        ref_h, _, _ = ref_model.forward_hidden(ctx_t, start_pos=0)
                        ref_emb = ref_model.tok_emb.weight if ref_model.lm_head is None else ref_model.lm_head.weight
                        ref_logits = F.linear(ref_h[:, -1, :], ref_emb)
                        ref_probs = F.softmax(ref_logits.float(), dim=-1)
                    cur_logits = F.linear(last_h, emb_w)
                    cur_log_probs = F.log_softmax(cur_logits.float(), dim=-1)
                    kl_losses.append(F.kl_div(cur_log_probs, ref_probs, reduction="batchmean"))

                # Batch all multi-token candidate suffixes into a single causal forward pass
                multi_indices = [idx_c for idx_c, cids in enumerate(cand_toks) if len(cids) > 1]
                h_multi = None
                if multi_indices:
                    max_suffix = max(len(cand_toks[idx_c]) - 1 for idx_c in multi_indices)
                    B_m = len(multi_indices)
                    inp_batch = torch.zeros((B_m, max_suffix), dtype=torch.long, device=device)
                    for b_i, idx_c in enumerate(multi_indices):
                        cids = cand_toks[idx_c]
                        inp_batch[b_i, : len(cids) - 1] = torch.tensor(cids[:-1], dtype=torch.long, device=device)
                    exp_cache = [(k.expand(B_m, -1, -1, -1), v.expand(B_m, -1, -1, -1)) for k, v in base_cache]
                    exp_conv = [c.expand(B_m, -1, -1) if c is not None else None for c in base_conv]
                    h_multi, _, _ = model.forward_hidden(
                        inp_batch, kv_caches=exp_cache, conv_states=exp_conv, start_pos=start_pos
                    )
                multi_pos = {idx_c: b_i for b_i, idx_c in enumerate(multi_indices)}

                cand_scores = []
                for idx_c, cids in enumerate(cand_toks):
                    if not cids:
                        cand_scores.append(torch.tensor(-50.0, device=device))
                        continue
                    s = torch.dot(last_h[0], emb_w[cids[0]])
                    if len(cids) > 1:
                        b_i = multi_pos[idx_c]
                        h_r = h_multi[b_i, : len(cids) - 1]
                        target_embs = emb_w[torch.tensor(cids[1:], dtype=torch.long, device=device)]
                        s = s + (h_r * target_embs).sum()
                    cand_scores.append(s)

                    # When no punctuated anchor buffer is provided, use positive targets for LM + SN anchor.
                    if idx_c == 0 and anchor_arr is None:
                        full_ids = ctx_ids + cids
                        ft = torch.tensor([full_ids], dtype=torch.long, device=device)
                        out_lm = model(ft[:, :-1], ft[:, 1:], sn_weight=0.05, mtp_weight=0.1)
                        lm_losses.append(out_lm["ce_loss"])
                        sn_losses.append(out_lm["sn_loss"])

                score_vec = torch.stack(cand_scores)  # [K]
                rels = item.get("relevances")
                if rels is None or len(rels) != len(cands):
                    rels = [1.0] + [char_match_ratio(c, item["target"]) for c in item["negatives"]]
                rel_t = torch.tensor(rels, dtype=torch.float32, device=device)

                pw_t = None
                pr_t = None
                if args.use_decoder_prior and item.get("poet_weights") and len(item["poet_weights"]) == len(cands):
                    pw_t = torch.tensor(item["poet_weights"], dtype=torch.float32, device=device)
                if args.use_decoder_prior and item.get("poet_ranks") and len(item["poet_ranks"]) == len(cands):
                    pr_t = torch.tensor(item["poet_ranks"], dtype=torch.float32, device=device)

                ts_t = None
                t_key = "teacher_scores_py" if (use_py_ctx and item.get("teacher_scores_py")) else "teacher_scores"
                if args.teacher_kl_weight > 0.0 and item.get(t_key) and len(item[t_key]) == len(cands):
                    ts_t = torch.tensor(item[t_key], dtype=torch.float32, device=device)

                rank_losses.append(
                    compute_rerank_loss(
                        score_vec,
                        loss_type=args.loss_type,
                        relevances=rel_t,
                        poet_weights=pw_t,
                        poet_ranks=pr_t,
                        sentence_prior_weight=args.prior_weight if args.use_decoder_prior else 0.0,
                        rank_prior_weight=args.rank_prior_weight if args.use_decoder_prior else 0.0,
                        margin=args.margin,
                        listnet_tau_target=args.listnet_tau,
                        hard_neg_weight=args.hard_neg_weight,
                        teacher_scores=ts_t,
                        teacher_kl_weight=args.teacher_kl_weight,
                        teacher_tau=args.teacher_tau,
                    )
                )

            loss_rank = torch.stack(rank_losses).mean()
            if anchor_arr is not None:
                # Sample real punctuated corpus chunks to protect next-word prediction, smart punctuation,
                # and full-sequence self-normalization against unpunctuated OOF sentence drift.
                starts = np_rng.integers(0, anchor_max_start, size=args.anchor_batch, dtype=np.int64)
                chunk = np.asarray(anchor_arr[starts[:, None] + anchor_offsets], dtype=np.int64)
                ax = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
                ay = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
                out_anc = model(ax, ay, sn_weight=0.05, mtp_weight=0.1)
                loss_lm = out_anc["ce_loss"]
                loss_sn = out_anc["sn_loss"]
                if ref_model is not None:
                    with torch.no_grad():
                        ref_anc_logits = ref_model(ax)["logits"].reshape(-1, cfg.vocab_size).float()
                        ref_anc_probs = F.softmax(ref_anc_logits, dim=-1)
                    cur_anc_logp = F.log_softmax(out_anc["logits"].reshape(-1, cfg.vocab_size).float(), dim=-1)
                    loss_kl = F.kl_div(cur_anc_logp, ref_anc_probs, reduction="batchmean")
                else:
                    loss_kl = torch.tensor(0.0, device=device)
            else:
                loss_lm = torch.stack(lm_losses).mean()
                loss_sn = torch.stack(sn_losses).mean()
                loss_kl = torch.stack(kl_losses).mean() if kl_losses else torch.tensor(0.0, device=device)
            loss = loss_rank + args.lm_weight * loss_lm + args.sn_weight * loss_sn + args.kl_weight * loss_kl

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.log_every == 0 or step == 1:
            print(
                f"[stage2] step {step:4d}/{args.steps} | rank={loss_rank.item():.4f} | "
                f"lm={loss_lm.item():.4f} | kl={loss_kl.item():.4f} | sn={loss_sn.item():.4f} | lr={lr:.2e} | {time.time()-t0:.0f}s",
                flush=True,
            )

        if args.eval_path and (step % args.eval_every == 0 or step == args.steps):
            rep = evaluate_ime(model, tokenizer, args.eval_path)
            print(f"[stage2 eval @ {step}] {json.dumps(rep, ensure_ascii=False)}", flush=True)
            (out_dir / f"eval_stage2_{step}.json").write_text(
                json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if step < args.steps and not args.no_export_sylm:
                tag = "q4" if cfg.use_qat_int4 else "int8"
                export_sylm(model, tokenizer, out_dir / f"songyan_lm_stage2_step{step}_{tag}.sylm")
            model.train()

    ckpt_path = out_dir / "songyan_lm_stage2.pt"
    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": cfg.__dict__, "state_dict": sd_cpu}, ckpt_path)
    if args.no_export_sylm:
        print(f"[stage2 done] Saved {ckpt_path} (--no-export-sylm set)", flush=True)
        return
    tag = "q4" if cfg.use_qat_int4 else "int8"
    sylm_path = out_dir / f"songyan_lm_stage2_{tag}.sylm"
    info = export_sylm(model, tokenizer, sylm_path)
    print(f"[stage2 done] Exported {sylm_path}: {info}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--lexicon-json", default="", help="Qwen+Unihan verified lexicon JSON for clean homophone/T9 negative mining")
    p.add_argument("--eval-blocklist", default="", help="Eval isolation blocklist JSON")
    p.add_argument("--extra-blocklist", default="", help="Optional addendum blocklist JSON (v3_realistic + fresh)")
    p.add_argument("--out-dir", default="artifacts/v4_stage2")
    p.add_argument("--eval-path", default="eval/benchmark_v2.json")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--lm-weight", type=float, default=1.0)
    p.add_argument("--kl-weight", type=float, default=0.35)
    p.add_argument("--sn-weight", type=float, default=0.05)
    p.add_argument("--mine-docs", type=int, default=15000)
    p.add_argument("--max-samples", type=int, default=40000)
    p.add_argument("--oof-jsonl", default="", help="Optional pre-mined K-fold OOF whole-sentence hard negatives JSONL")
    p.add_argument("--oof-ratio", type=float, default=0.70, help="Fraction of batch drawn from --oof-jsonl when provided")
    p.add_argument("--pinyin-prompt-prob", type=float, default=0.0, help="Probability of using Tier-2 <PY>...<HZ> prompt on OOF items with syllables")
    p.add_argument("--loss-type", choices=("ce", "listnet", "margin", "hybrid"), default="ce", help="Candidate reranking loss")
    p.add_argument("--use-decoder-prior", action="store_true", help="Include Poet decoder prior in rerank loss (matches songyan_lm_rime.cc)")
    p.add_argument("--prior-weight", type=float, default=0.25, help="Decoder sentence_prior_weight when --use-decoder-prior is set")
    p.add_argument("--rank-prior-weight", type=float, default=0.15, help="Decoder rank_prior_weight when --use-decoder-prior is set")
    p.add_argument("--margin", type=float, default=1.0, help="Target score margin for pairwise/hybrid loss")
    p.add_argument("--listnet-tau", type=float, default=0.25, help="Target temperature for graded ListNet")
    p.add_argument("--hard-neg-weight", type=float, default=2.0, help="Loss upweight for OOF negatives that beat gold under Poet")
    p.add_argument("--teacher-kl-weight", type=float, default=0.0, help="Candidate-level KL distillation weight from precomputed teacher_scores")
    p.add_argument("--teacher-tau", type=float, default=1.0, help="Temperature for teacher-student candidate KL distillation")
    p.add_argument("--anchor-tokens", default="", help="Optional .npy punctuated corpus buffer for LM/SN/KL anchoring (prevents punctuation forgetting on unpunctuated OOF sets)")
    p.add_argument("--anchor-batch", type=int, default=8, help="Batch size of punctuated anchor chunks per step when --anchor-tokens is set")
    p.add_argument("--no-export-sylm", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    train_stage2(p.parse_args())


if __name__ == "__main__":
    main()
