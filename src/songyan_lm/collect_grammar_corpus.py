"""
Streaming everyday-first Chinese corpus collector for Songyan Grammar (.sygr).

Produces exact, unscaled integer char 1..4-gram counts (with '^' clause-start marker),
preserving true n1/n2/n3/n4 frequencies for Chen & Goodman Modified Kneser-Ney.

Buckets (100% disjoint sources — zero duplicate streaming across buckets, zero LLM instruct slop):
  1. everyday     : Weibo, Douban movie reviews, Zhihu-KOL Q&A
  2. general_edu  : FineWeb-2 Chinese (slice 0), Baike QA, Chinese-FineWeb-Edu-v2
  3. slang_domain : Xiaohongshu (FreshCrawl notes + CHASM RedNote posts/comments + COIG-CQIA xhs),
                    COIG-CQIA (douban/ruozhiba/segmentfault), Weibo hot search,
                    FineWeb-2 Chinese (disjoint slice after doc 250,000)

Exact unscaled tier budgets (1x streaming pass):
  - 2m (60% everyday / 25% general_edu / 15% slang_domain)
  - 6m (45% everyday / 30% general_edu / 25% slang_domain)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

from datasets import load_dataset

ZH_SEG_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# Source spec: (repo, config_or_data_files, split, fields, skip_docs, cap_chars_override)
BUCKET_SOURCES: dict[str, list[tuple[str, str | dict | None, str, list[str], int, int | None]]] = {
    "everyday": [
        ("dirtycomputer/weibo_senti_100k", None, "train", ["review", "text"], 0, None),
        ("dirtycomputer/douban_movie_review", None, "train", ["Comment"], 0, 75_000_000),
        ("wangrui6/Zhihu-KOL", None, "train", ["INSTRUCTION", "RESPONSE"], 0, None),
    ],
    "general_edu": [
        ("HuggingFaceFW/fineweb-2", "cmn_Hani", "train", ["text"], 0, None),
        ("shaowenchen/baikeqa_zh", None, "train", ["title", "desc", "answer"], 0, None),
        ("opencsg/chinese-fineweb-edu-v2", None, "train", ["text"], 0, None),
    ],
    "slang_domain": [
        ("FreshCrawl/rednote-xiaohongshu-notes", None, "train", ["title", "post_text", "tags"], 0, None),
        (
            "Jingyi77/CHASM-Covert_Advertisement_on_RedNote",
            {"train": ["train_part_1.parquet", "train_part_2.parquet"]},
            "train",
            ["title", "description", "comments"],
            0,
            None,
        ),
        (
            "m-a-p/COIG-CQIA",
            {"train": ["xhs/*.jsonl", "douban/*.jsonl", "ruozhiba/*.jsonl", "segmentfault/*.jsonl"]},
            "train",
            ["instruction", "output"],
            0,
            None,
        ),
        ("LZYFirecn/weibo-hot-search", None, "train", ["话题", "内容"], 0, 2_000_000),
        # Disjoint slice of fineweb-2 (skip first 250,000 docs used by general_edu)
        ("HuggingFaceFW/fineweb-2", "cmn_Hani", "train", ["text"], 250_000, None),
    ],
}


def iter_source(
    repo: str,
    cfg: str | dict | None,
    split: str,
    fields: list[str],
    skip_docs: int = 0,
) -> Iterator[str]:
    try:
        if isinstance(cfg, dict):
            # Use parquet column projection when reading CHASM so image columns are never transferred
            kwargs = {"data_files": cfg, "split": split, "streaming": True}
            if "CHASM" in repo:
                kwargs["columns"] = fields
            ds = load_dataset(repo, **kwargs)
        elif isinstance(cfg, str):
            ds = load_dataset(repo, cfg, split=split, streaming=True)
        else:
            ds = load_dataset(repo, split=split, streaming=True)
    except Exception as e:
        print(f"[warn] skipped {repo} ({cfg}): {e}", flush=True)
        return
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    for row in ds:
        parts: list[str] = []
        for f in fields:
            v = row.get(f)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip()[:1200])
            elif isinstance(v, list):
                for item in v[:30]:
                    if isinstance(item, str) and item.strip():
                        parts.append(item.strip()[:300])
        if parts:
            yield "\n".join(parts)


def collect_bucket_with_checkpoints(
    bucket: str,
    checkpoints: list[int],
    prune_every: int = 35_000_000,
) -> dict[int, list[Counter[str]]]:
    sorted_ckpts = sorted(set(checkpoints))
    max_target = sorted_ckpts[-1]
    remaining_ckpts = list(sorted_ckpts)
    snapshots: dict[int, list[Counter[str]]] = {}

    char_c: list[Counter[str]] = [Counter() for _ in range(5)]  # 1..4-gram
    sources = BUCKET_SOURCES[bucket]
    total_chars = 0
    next_prune = prune_every
    t0 = time.time()

    for idx, (repo, cfg, split, fields, skip_docs, cap_override) in enumerate(sources):
        if total_chars >= max_target:
            break
        left_sources = len(sources) - idx
        remaining_target = max_target - total_chars
        per_src = remaining_target if left_sources == 1 else max(1_000_000, remaining_target // left_sources)
        limit_chars = min(per_src, cap_override) if cap_override is not None else per_src

        src_chars = 0
        for text in iter_source(repo, cfg, split, fields, skip_docs=skip_docs):
            for seg in ZH_SEG_RE.findall(text):
                s = "^" + seg
                L = len(s)
                src_chars += len(seg)
                total_chars += len(seg)
                for n in range(1, min(5, L + 1)):
                    c = char_c[n]
                    for i in range(L - n + 1):
                        c[s[i : i + n]] += 1

            while remaining_ckpts and total_chars >= remaining_ckpts[0]:
                ck = remaining_ckpts.pop(0)
                snapshots[ck] = [Counter(c) for c in char_c]
                print(
                    f"  [{bucket}] checkpoint {ck/1e6:.1f}M reached at {total_chars/1e6:.2f}M "
                    f"| 1..4g={[len(char_c[n]) for n in range(1, 5)]}",
                    flush=True,
                )

            if total_chars >= next_prune:
                if len(char_c[4]) > 10_000_000:
                    char_c[4] = Counter({k: v for k, v in char_c[4].items() if v >= 2})
                next_prune += prune_every

            if src_chars >= limit_chars or total_chars >= max_target:
                break

        print(
            f"  [{bucket}] {repo}: +{src_chars/1e6:.2f}M CJK chars (bucket total {total_chars/1e6:.2f}M) in {time.time()-t0:.1f}s",
            flush=True,
        )

    for ck in remaining_ckpts:
        snapshots[ck] = [Counter(c) for c in char_c]
    return snapshots


def sum_exact_snapshots(snaps: list[list[Counter[str]]]) -> dict:
    char_c = [Counter() for _ in range(5)]
    for s in snaps:
        for n in range(1, 5):
            char_c[n].update(s[n])
    return {str(n): dict(char_c[n]) for n in range(1, 5)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--total-2m", type=int, default=200_000_000, help="Exact CJK chars for 2m tier (60/25/15)")
    p.add_argument("--total-6m", type=int, default=300_000_000, help="Exact CJK chars for 6m tier (45/30/25)")
    p.add_argument("--tiers", default="2m,6m")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    budgets: dict[str, dict[str, int]] = {}
    if "2m" in tiers:
        t2 = args.total_2m
        budgets["2m"] = {
            "everyday": int(round(t2 * 0.60)),
            "general_edu": int(round(t2 * 0.25)),
            "slang_domain": int(round(t2 * 0.15)),
        }
    if "6m" in tiers:
        t6 = args.total_6m
        budgets["6m"] = {
            "everyday": int(round(t6 * 0.45)),
            "general_edu": int(round(t6 * 0.30)),
            "slang_domain": int(round(t6 * 0.25)),
        }

    bucket_snaps: dict[str, dict[int, list[Counter[str]]]] = {}
    for b in ("everyday", "general_edu", "slang_domain"):
        ckpts = sorted({budgets[t][b] for t in tiers})
        print(f"Collecting bucket '{b}' (checkpoints {[round(c/1e6, 1) for c in ckpts]}M CJK chars)...", flush=True)
        bucket_snaps[b] = collect_bucket_with_checkpoints(b, ckpts)

    for t in tiers:
        merged = sum_exact_snapshots([bucket_snaps[b][budgets[t][b]] for b in ("everyday", "general_edu", "slang_domain")])
        out_file = out_dir / f"counts_{t}.json"
        out_file.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
        print(
            f"Saved {t} exact counts -> {out_file} | 1..4g={[len(merged[str(n)]) for n in range(1, 5)]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
