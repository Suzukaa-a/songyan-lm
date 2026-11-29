"""
Build a binary .sygr (Songyan Grammar v1) file from Chinese text corpora or pre-aggregated counts.

Format (single thin v1 binary specification, 96-byte header + 5 bucketed tables):
  - Char 1..3-gram (with Modified Kneser-Ney backoff, 12B/entry)
  - Char 4-gram (leaf, 10B/entry)
  - Qwen3.5-35B-A3B verified signed negative homophone typo penalties (leaf, 10B/entry)

True Chen & Goodman Modified Kneser-Ney (D1, D2, D3+) is computed on UNPRUNED counts
before min_counts pruning, with '^' clause-start boundary reset.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import time
from collections import Counter
from pathlib import Path

SYGR_MAGIC = 0x52475953  # "SYGR"
SYGR_VERSION = 1
NUM_BUCKETS = 65536
SCORE_SCALE = 1000.0
ZH_SEG_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

TIER_RECIPES: dict[str, dict[str, float]] = {
    "2m": {"everyday": 0.60, "general_edu": 0.25, "slang_domain": 0.15},
    "6m": {"everyday": 0.45, "general_edu": 0.30, "slang_domain": 0.25},
}


def hash_codepoints(s: str) -> int:
    """Must match hash_codepoints() in runtime/src/sygr_engine.cc bit-for-bit."""
    raw = s.encode("utf-32-le")
    h = 14695981039346656037
    mask64 = 0xFFFFFFFFFFFFFFFF
    for b in raw:
        h ^= b
        h = (h * 1099511628211) & mask64
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & mask64
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & mask64
    h ^= h >> 33
    return h


def clamp_i16(val: float) -> int:
    q = int(round(val * SCORE_SCALE))
    return max(-32767, min(32767, q))


def load_hotword_shield(paths: list[Path]) -> set[str]:
    words: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            w = line.split("\t", 1)[0].strip()
            if len(w) >= 2:
                words.add(w)
    return words


def extract_ngrams(texts: list[str], max_n: int = 4) -> list[Counter[str]]:
    counts: list[Counter[str]] = [Counter() for _ in range(max_n + 1)]
    for t in texts:
        for seg in ZH_SEG_RE.findall(t):
            s = "^" + seg
            L = len(s)
            for n in range(1, min(max_n, L) + 1):
                c = counts[n]
                for i in range(L - n + 1):
                    c[s[i : i + n]] += 1
    return counts


def compute_mkn_tables(
    counts: list[Counter[str]],
    typos: dict[str, float],
    min_counts: tuple[int, int, int, int] = (1, 4, 8, 12),
):
    """True Chen & Goodman Modified Kneser-Ney (order 1..4) computed on UNPRUNED counts."""
    discounts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for n in range(1, 5):
        n1 = sum(1 for v in counts[n].values() if v == 1)
        n2 = sum(1 for v in counts[n].values() if v == 2)
        n3 = sum(1 for v in counts[n].values() if v == 3)
        n4 = sum(1 for v in counts[n].values() if v == 4)
        if n1 == 0 or n2 == 0:
            discounts.append((0.75, 1.0, 1.25))
            continue
        Y = n1 / max(1.0, n1 + 2.0 * n2)
        D1 = max(0.2, min(0.95, 1.0 - 2.0 * Y * (n2 / max(1.0, n1))))
        D2 = max(0.3, min(1.5, 2.0 - 3.0 * Y * (n3 / max(1.0, n2))))
        D3 = max(0.4, min(1.8, 3.0 - 4.0 * Y * (n4 / max(1.0, n3))))
        discounts.append((D1, D2, D3))

    def disc(order: int, c: int) -> float:
        d1, d2, d3 = discounts[order]
        return d1 if c == 1 else (d2 if c == 2 else d3)

    left_ctx: Counter[str] = Counter()
    for bg in counts[2]:
        if bg not in typos:
            left_ctx[bg[1]] += 1
    tot_left = sum(left_ctx.values()) + 1.0
    tot_uni = sum(counts[1].values()) + 1.0
    v1 = max(1, len(counts[1]))

    logp_full: list[dict[str, float]] = [{} for _ in range(5)]
    logp_out: list[dict[str, float]] = [{} for _ in range(5)]
    backoff_out: list[dict[str, float]] = [{} for _ in range(5)]

    for ch, c in counts[1].items():
        if c < min_counts[0]:
            continue
        p_cont = (left_ctx.get(ch, 0) + 0.5) / (tot_left + 0.5 * v1)
        p_uni = (c + 0.5) / (tot_uni + 0.5 * v1)
        lp = math.log(max(0.65 * p_cont + 0.35 * p_uni, 1e-12))
        logp_full[1][ch] = lp
        logp_out[1][ch] = lp

    for n in range(2, 5):
        prefix_total: Counter[str] = Counter()
        n1_cnt: Counter[str] = Counter()
        n2_cnt: Counter[str] = Counter()
        n3_cnt: Counter[str] = Counter()
        for ng, c in counts[n].items():
            if ng in typos:
                continue
            h = ng[:-1]
            prefix_total[h] += c
            if c == 1:
                n1_cnt[h] += 1
            elif c == 2:
                n2_cnt[h] += 1
            else:
                n3_cnt[h] += 1

        d1, d2, d3 = discounts[n]
        lam_map: dict[str, float] = {}
        for h, tot in prefix_total.items():
            lam = (d1 * n1_cnt[h] + d2 * n2_cnt[h] + d3 * n3_cnt[h]) / max(1.0, float(tot))
            lam = max(0.02, min(0.95, lam))
            lam_map[h] = lam
            if h in logp_out[n - 1]:
                backoff_out[n - 1][h] = math.log(lam)

        mc = min_counts[n - 1]
        for ng, c in counts[n].items():
            if ng in typos:
                continue
            h = ng[:-1]
            w_tail = ng[1:]
            tot = prefix_total.get(h, c)
            lam = lam_map.get(h, 0.25)
            p_lower = math.exp(logp_full[n - 1].get(w_tail, -14.0))
            p = max(c - disc(n, c), 0.0) / max(1.0, float(tot)) + lam * p_lower
            lp = math.log(max(p, 1e-12))
            if n < 4:
                logp_full[n][ng] = lp
            if c >= mc:
                logp_out[n][ng] = lp

        if n >= 3:
            logp_full[n - 1] = {}

    return logp_out, backoff_out


def pack_bucketed_table(items: list[tuple], with_backoff: bool) -> bytes:
    items.sort(key=lambda x: x[0])
    dedup = []
    prev_h = -1
    for it in items:
        if it[0] != prev_h:
            dedup.append(it)
            prev_h = it[0]

    buckets = [0] * (NUM_BUCKETS + 1)
    for it in dedup:
        b = it[0] >> 48
        buckets[b + 1] += 1
    for i in range(1, NUM_BUCKETS + 1):
        buckets[i] += buckets[i - 1]

    out = bytearray(struct.pack(f"<{NUM_BUCKETS + 1}I", *buckets))
    if with_backoff:
        for h, lp, bo in dedup:
            out += struct.pack("<Qhh", h, lp, bo)
    else:
        for h, v in dedup:
            out += struct.pack("<Qh", h, v)
    return bytes(out)


def write_sygr(
    out_path: Path,
    logp: list[dict[str, float]],
    backoff: list[dict[str, float]],
    typos: dict[str, float],
    default_unigram_lp: float = -14.0,
    rear_penalty: float = 0.0,
) -> dict:
    blobs: list[bytes] = []
    counts_out: list[int] = []

    for n in (1, 2, 3):
        rows = [(hash_codepoints(k), clamp_i16(lp), clamp_i16(backoff[n].get(k, 0.0))) for k, lp in logp[n].items()]
        blob = pack_bucketed_table(rows, with_backoff=True)
        blobs.append(blob)
        counts_out.append((len(blob) - (NUM_BUCKETS + 1) * 4) // 12)

    rows_c4 = [(hash_codepoints(k), clamp_i16(lp)) for k, lp in logp[4].items()]
    blob_c4 = pack_bucketed_table(rows_c4, with_backoff=False)
    blobs.append(blob_c4)
    counts_out.append((len(blob_c4) - (NUM_BUCKETS + 1) * 4) // 10)

    rows_t = [(hash_codepoints(k), clamp_i16(pen)) for k, pen in typos.items()]
    blob_t = pack_bucketed_table(rows_t, with_backoff=False)
    blobs.append(blob_t)
    typo_cnt = (len(blob_t) - (NUM_BUCKETS + 1) * 4) // 10

    # 104-byte header: <IIIIff4QQ5Q = 16 + 8 + 32 + 8 + 40 = 104 bytes
    header_fmt = "<IIIIff4QQ5Q"
    header_size = struct.calcsize(header_fmt)
    offsets = []
    cur = header_size
    for b in blobs:
        offsets.append(cur)
        cur += len(b)

    hdr = struct.pack(
        header_fmt,
        SYGR_MAGIC,
        SYGR_VERSION,
        4,
        0,
        default_unigram_lp,
        rear_penalty,
        *counts_out,
        typo_cnt,
        *offsets,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        for b in blobs:
            f.write(b)

    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "counts": counts_out,
        "typo_count": typo_cnt,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--corpus-json", help="JSON list of UTF-8 documents")
    grp.add_argument("--counts-json", help="Pre-aggregated char 1..4-gram counts JSON")
    p.add_argument("--out", required=True, help="Output .sygr binary path")
    p.add_argument("--tier", choices=list(TIER_RECIPES.keys()), default="2m")
    p.add_argument("--hotword-shield", action="append", default=[])
    p.add_argument("--verified-typos", required=True, help="JSON of Qwen-verified typos {bad: penalty}")
    p.add_argument("--min-counts", default="1,4,8,12", help="Min counts for char 1,2,3,4-grams")
    args = p.parse_args()

    t0 = time.time()
    shield = load_hotword_shield([Path(w) for w in args.hotword_shield])
    if args.counts_json:
        raw_c = json.loads(Path(args.counts_json).read_text(encoding="utf-8"))
        counts = [Counter()] + [Counter(raw_c.get(str(n), {})) for n in range(1, 5)]
        print(f"Tier={args.tier} ({TIER_RECIPES[args.tier]}) | char1..4={[len(counts[n]) for n in range(1,5)]}", flush=True)
    else:
        texts = json.loads(Path(args.corpus_json).read_text(encoding="utf-8"))
        counts = extract_ngrams(texts, max_n=4)
        print(f"Tier={args.tier} | docs={len(texts)} | char1..4={[len(counts[n]) for n in range(1,5)]}", flush=True)

    typos = {k: float(v) for k, v in json.loads(Path(args.verified_typos).read_text(encoding="utf-8")).items() if k not in shield}
    print(f"Loaded {len(typos):,} Qwen-verified typos (after hotword shield)", flush=True)

    mc = tuple(int(x) for x in args.min_counts.split(","))
    assert len(mc) == 4
    logp, backoff = compute_mkn_tables(counts, typos, min_counts=mc)
    info = write_sygr(Path(args.out), logp, backoff, typos)
    print(
        f"Built .sygr v1 in {time.time()-t0:.1f}s: {info['bytes']/1048576:.2f} MB | "
        f"counts={info['counts']} | typos={info['typo_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
