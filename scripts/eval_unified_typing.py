#!/usr/bin/env python3
"""Measure reranking on the same engine outputs and direct typing from raw keys.

Usage: PYTHONPATH=src python scripts/eval_unified_typing.py --model CKPT --tokenizer FILE \
       --replay candidates.jsonl --reference v9_pack.json --out DIR
"""

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import torch

from songyan_omni.aligned import AlignedModel
from songyan_omni.tokenizer import BOS_ID, SongyanUnifiedTokenizer
from songyan_omni.unified_batches import keyboard_prompt, collate_text
from songyan_omni.data_utils import _levenshtein


def summary(rows, key):
    n = len(rows)
    correct = sum(r[key] == r["ref"] for r in rows)
    edits = sum(_levenshtein(r[key], r["ref"]) for r in rows)
    units = sum(len(r["ref"]) for r in rows)
    return {"n": n, "correct": correct, "top1_pct": 100 * correct/n, "cer_pct": 100 * edits / units}


def prediction(candidates, scores, penalty):
    if not candidates:
        return ""
    i = max(range(len(candidates)), key=lambda j: scores[j] - penalty * j)
    return candidates[i]


@torch.inference_mode()
def rank(model, tok, pairs, batch_size, conditional=False, *, language_strength=0.):
    device = next(model.parameters()).device
    if language_strength:
        from songyan_omni.language_routing import token_languages
        script = token_languages(tok, device)
        columns = [(script == i).nonzero().flatten() for i in range(2)]
    sequences = []
    for ctx, cand in pairs:
        prompt = ctx if conditional else [BOS_ID, *tok.encode(ctx)]
        sequences.append((prompt + tok.encode(cand, add_eos=conditional), len(prompt)))
    order = sorted(range(len(pairs)), key=lambda j: len(sequences[j][0]))
    logz = []
    values = [0.] * len(order)
    approx = values.copy()
    for i in range(0, len(order), batch_size):
        selected = order[i:i+batch_size]
        x, pos, labels = collate_text([sequences[j] for j in selected], device)
        logits = model.supervised(model.embed(x), pos).float()
        raw = logits.gather(1, labels[:, None]).flatten()
        z = torch.logsumexp(logits, 1)
        logz.append(z.cpu())
        if language_strength:
            # The acoustic branch has already made a script decision. Score
            # a proposed word within that script, with no access to the reference.
            lang = script[labels]
            for group, ids in enumerate(columns):
                within = torch.logsumexp(logits.index_select(1, ids), 1)
                z = torch.where(lang == group, torch.lerp(z, within, language_strength), z)
        b = pos // x.size(1)
        scores = torch.zeros(len(selected), 2, device=device).index_add_(0, b, torch.stack([raw-z, raw], dim=1))
        for j, (exact, fast) in zip(selected, scores.tolist(), strict=True):
            values[j] = exact
            approx[j] = fast
    z = torch.cat(logz)
    return values, approx, {"n": z.numel(), "mean": z.mean().item(), "mean_abs": z.abs().mean().item(),
                            "p95_abs": z.abs().quantile(.95).item(), "std": z.std().item()}


@torch.inference_mode()
def type_keys(model, tok, rows, batch_size):
    device = next(model.parameters()).device
    prompts = [keyboard_prompt(tok, r["layout"], r["keys"]) for r in rows]
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
    for offset in range(0, len(rows), batch_size):
        idx = order[offset:offset+batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[0] * (width-len(prompts[i])) + prompts[i] for i in idx], device=device)
        preds = model.generate(model.embed(ids), ids.ne(0).long(), speech=False, max_new=48)
        for i, text in zip(idx, preds, strict=True):
            rows[i]["direct"] = text


def changes(rows, key, baseline="v9"):
    fixes = sum(r[key] == r["ref"] != r[baseline] for r in rows)
    breaks = sum(r[baseline] == r["ref"] != r[key] for r in rows)
    novel = sum(r[key] == r["ref"] and r["ref"] not in r["candidates"] for r in rows)
    return {"fixes": fixes, "regressions": breaks, "outside_candidates": novel}


@torch.inference_mode()
def joint_rank(model, tok, cases, batch_size):
    # The direct proposal competes with the engine on the same noisy keys, including a stop token.
    pairs, options = [], []
    for row in cases:
        prompt = keyboard_prompt(tok, row["layout"], row["keys"])
        candidates = [*row["candidates"]]
        if row["direct"] and row["direct"] not in candidates:
            candidates.append(row["direct"])
        options.append(candidates)
        pairs.extend((prompt, cand) for cand in candidates)
    with_keys, _, _ = rank(model, tok, pairs, batch_size, conditional=True)
    prior, _, _ = rank(model, tok, [("", cand) for _, cand in pairs], batch_size)
    k = 0
    for row, candidates in zip(cases, options, strict=True):
        n = len(candidates)
        if n:
            ll = with_keys[k:k+n]
            language = prior[k:k+n]
            # Keep the same engine prior and compare complete sequences of unequal lengths.
            scores = [(a + .25 * b) / (len(tok.encode(s)) + 1) ** .7
                      for s, a, b in zip(candidates, ll, language, strict=True)]
            row["key_scores"], row["lm_scores"] = ll, language
            row["joint"] = prediction(candidates, scores, .15)
            row["keys_only"] = prediction(candidates, ll, .15)
        else:
            row["joint"] = row["keys_only"] = ""
        k += n


def evaluate(model, tok, replay, reference, out, batch_size=128, direct=True):
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads(reference.read_text())
    prev = {r["id"]: r for k in ("librime_clean", "librime_corr_noisy")
            for rows in ref[k].values() for r in rows}
    cases = [json.loads(line) for line in replay.open()]
    if len(cases) != 1275 or len({r["id"] for r in cases}) != len(cases):
        raise ValueError("Full replay of the 1,275 distinct typo cases is required")
    groups = defaultdict(list)
    for row in cases:
        old = prev.get(row["id"], {"cands": [], "v9_scores": []})
        if row["candidates"] != old["cands"] or (old["cands"] and
                (row["keys"] != old["keys"] or row["ref"] != old["ref"])):
            raise ValueError(f"Replay differs from the reference at {row['id']}")
        row["v9_scores"] = old["v9_scores"]
        row["context"] = ""
        category = "clean" if row["category"] == "clean_guard" else "noisy"
        groups[row["layout"] + "_" + category].append(row)
    if direct:
        type_keys(model, tok, cases, batch_size)
        joint_rank(model, tok, cases, batch_size)
    ctx = {**ref["benchmark_v2"], "slang_rerank": ref["slang_rerank"]}
    for name, rows in ctx.items():
        for row in rows:
            row["ref"] = row["target"]
            groups[name].append(row)
    pairs = [(r["context"], cand) for r in itertools.chain.from_iterable(groups.values()) for cand in r["candidates"]]
    exact, fast, z = rank(model, tok, pairs, batch_size)
    report = {"log_z": z}
    k = 0
    for name, rows in groups.items():
        penalty = 0. if name in ctx else .15
        for r in rows:
            cands = r["candidates"]
            r["v9"] = prediction(cands, r.pop("v9_scores"), penalty)
            r["normalized"] = prediction(cands, exact[k:k+len(cands)], penalty)
            r["unnormalized"] = prediction(cands, fast[k:k+len(cands)], penalty)
            r["first"] = cands[0] if cands else ""
            k += len(cands)
        keys = ["v9", "normalized", "unnormalized"]
        if name not in ctx:
            keys += ["first"] + (["direct", "joint", "keys_only"] if direct else [])
        report[name] = {key: summary(rows, key) for key in keys}
        if name not in ctx:
            report[name]["reachable"] = sum(r["ref"] in r["candidates"] for r in rows)
            for key in keys:
                report[name][key].update(changes(rows, key))
    contexts = list(itertools.chain.from_iterable(ctx.values()))
    report["context_118"] = {key: summary(contexts, key) for key in ["v9", "normalized", "unnormalized"]}
    (out / "typing_predictions.json").write_text(json.dumps(groups, ensure_ascii=False))
    (out / "typing_metrics.json").write_text(json.dumps(report, indent=2))
    print("logZ", z)
    for name, score in report.items():
        if name != "log_z":
            print(name, {k: v["correct"] if isinstance(v, dict) else v for k, v in score.items()})
    return report


def main():
    ap = argparse.ArgumentParser()
    for k in ("model", "tokenizer", "reference", "replay", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--mobile", action="store_true")
    ap.add_argument("--rank-only", action="store_true")
    args = ap.parse_args()
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    load = AlignedModel.from_source if args.model.is_dir() else AlignedModel.from_checkpoint
    if args.mobile:
        from songyan_omni.mobile import MobileModel
        load = MobileModel.from_checkpoint
    model = load(args.model, tok).to("cuda", dtype=torch.bfloat16).eval()
    evaluate(model, tok, args.replay, args.reference, args.out, args.batch, not args.rank_only)


if __name__ == "__main__":
    main()
