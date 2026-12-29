"""Option A (100% Verified-Permissive) Dual-Task + Colloquial Cooldown Corpus Builder for SongyanLM v9.

Strictly uses ONLY the 10 verified-permissive corpora from DATA_SOURCES.lock:
  1. KrisTHL181/zhihu-qa (ODC-By-1.0)
  2. CASIA-LM/ChineseWebText2.0 (Apache-2.0)
  3. HuggingFaceFW/fineweb-2 cmn_Hani (ODC-By-1.0)
  4. thu-coai/lccc (MIT)
  5. TaurenMountain/WenetSpeech-Formal (CC-BY-4.0)
  6. allenai/WildChat-1M (ODC-By-1.0)
  7. zm-hf/dianping-classification (Apache-2.0)
  8. thu-coai/kdconv (Apache-2.0)
  9. Jingyi77/CHASM-Covert_Advertisement_on_RedNote (MIT)
 10. wencan2024/bilibili-masterpieces (CC0-1.0)

Produces:
  - tokenizer.json (8608 vocab = 8192 base + <CTX>/<PY>/<HZ> + 413 Mandarin syllables)
  - train_tokens.npy (70% standard LM + 30% dual-task pinyin-to-Hanzi, small sets <= 2x-3x)
  - cooldown_tokens.npy (final 10% modern colloquial / 2024-2026 annealing buffer)
  - val_tokens.npy (disjoint held-out validation buffer)
  - oof_sentences.jsonl (fold-assigned clean Hanzi sentences for 5-fold OOF mining)

Zero pypinyin dependency: pinyin conversion uses our Qwen3.5+Unihan verified v4 lexicon
with fast Viterbi word segmentation.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import random
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from collections.abc import Iterator

import numpy as np

from .data import (
    EvalIsolator,
    _AD_SPAM_RE,
    _CJK_RE,
    _INSTRUCT_SLOP_RE,
    _TRAD_MARKERS_RE,
    clean_text,
)
from .kfold_mine import doc_fold_id
from .tokenizer import (
    BOS_ID,
    EOS_ID,
    HZ_TOKEN,
    MANDARIN_SYLLABLES_413,
    PINYIN_PREFIX,
    PY_TOKEN,
    SongyanTokenizer,
)

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

_VALID_SYLS = set(MANDARIN_SYLLABLES_413)
_CLAUSE_SPLIT_RE = re.compile(r"[。！？；!?;]+")
_STRIP_INNER_RE = re.compile(r'[，,、：:""\'\'「」『』（）()\s]')
_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def load_merged_isolator(primary: str | Path | None, extra: str | Path | None = None) -> EvalIsolator:
    iso = EvalIsolator(primary)
    if extra and Path(extra).is_file():
        d2 = json.loads(Path(extra).read_text(encoding="utf-8"))
        iso.hashes.update(d2.get("hashes16", []))
        added = 0
        for s in d2.get("long_substrings", []):
            if len(s) >= 12:
                iso.prefix6[s[:6]].append(s)
                added += 1
        print(
            f"[v9-data] Merged extra blocklist {Path(extra).name}: "
            f"hashes={len(iso.hashes):,}, +{added} long_substrings",
            flush=True,
        )
    return iso


class VerifiedLexiconPinyin:
    """Fast Viterbi word-level pinyin converter backed strictly by Qwen+Unihan verified lexicon."""

    def __init__(self, word_py: dict[str, tuple[tuple[str, ...], float]], max_word_len: int = 6) -> None:
        self.word_py = word_py
        self.max_word_len = max_word_len

    @classmethod
    def from_tsv_gz(cls, path: str | Path) -> VerifiedLexiconPinyin:
        word_py: dict[str, tuple[tuple[str, ...], float]] = {}
        max_len = 1
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                w, py_s, logw_s = parts[0], parts[1], parts[2]
                syls = tuple(py_s.split(" "))
                if len(syls) != len(w) or not all(s in _VALID_SYLS for s in syls):
                    continue
                lw = float(logw_s)
                prev = word_py.get(w)
                if prev is None or lw > prev[1]:
                    word_py[w] = (syls, lw)
                    if len(w) > max_len:
                        max_len = len(w)
        print(f"[v9-py] Loaded {len(word_py):,} verified lexicon readings (max_len={max_len}) from {path}", flush=True)
        return cls(word_py, max_word_len=min(6, max_len))

    @classmethod
    def export_tsv_gz_from_lexicon_json(cls, lexicon_json: str | Path, out_tsv_gz: str | Path) -> int:
        """Compact ~2.1M v4 lexicon JSON into a ~25 MB word\\tpinyin\\tlog_freq TSV.GZ for fast transfer."""
        data = json.loads(Path(lexicon_json).read_text(encoding="utf-8"))
        best: dict[str, tuple[str, int]] = {}
        for row in data["entries"]:
            w, py, freq = row[0], row[1], int(row[2])
            if not (1 <= len(w) <= 6):
                continue
            prev = best.get(w)
            if prev is None or freq > prev[1]:
                best[w] = (py, freq)
        tot = sum(f for _, f in best.values()) + len(best)
        log_tot = math.log(max(1.0, float(tot)))
        out = Path(out_tsv_gz)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with gzip.open(out, "wt", encoding="utf-8", compresslevel=6) as fh:
            for w, (py, freq) in best.items():
                syls = py.split(" ")
                if len(syls) != len(w) or not all(s in _VALID_SYLS for s in syls):
                    continue
                # Slight bonus per word length encourages multi-char Qwen-verified polyphone readings over unigrams
                log_p = math.log(max(1.0, float(freq))) - log_tot + 0.35 * (len(w) - 1)
                fh.write(f"{w}\t{py}\t{log_p:.4f}\n")
                n += 1
        print(
            f"[v9-py] Exported {n:,} verified word readings -> {out} ({out.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        return n

    def convert(self, sent: str) -> list[str] | None:
        """Segment pure-Hanzi sentence via Viterbi DP and return verified toneless Mandarin syllables."""
        n = len(sent)
        if n == 0:
            return None
        wp = self.word_py
        max_l = self.max_word_len
        dp = [-1e18] * (n + 1)
        back: list[tuple[int, tuple[str, ...]] | None] = [None] * (n + 1)
        dp[0] = 0.0

        for i in range(n):
            base = dp[i]
            if base <= -1e17:
                continue
            end_lim = min(n, i + max_l)
            for j in range(i + 1, end_lim + 1):
                rec = wp.get(sent[i:j])
                if rec is not None:
                    sc = base + rec[1]
                    if sc > dp[j]:
                        dp[j] = sc
                        back[j] = (i, rec[0])

        if dp[n] <= -1e17:
            return None

        chunks: list[tuple[str, ...]] = []
        pos = n
        while pos > 0:
            step = back[pos]
            if step is None:
                return None
            prev_i, syls = step
            chunks.append(syls)
            pos = prev_i
        chunks.reverse()
        out: list[str] = []
        for c in chunks:
            out.extend(c)
        return out if len(out) == n else None


def _extract_opt_a(grp: str, row: dict) -> list[tuple[str, bool]]:
    """Return list of (text, is_recent_or_colloquial) from Option A source row."""
    if grp == "zhihu_qa":
        q = str(row.get("question_title", "") or "").strip()[:180]
        c = str(row.get("content", "") or "").strip()[:1400]
        c = _MD_IMG_RE.sub("", c)
        c = _MD_LINK_RE.sub(r"\1", c)
        txt = f"{q}\n{c}".strip()
        if not txt:
            return []
        # Detect 2024-2026 posts (Unix timestamp >= 2024-01-01 UTC = 1704067200) for colloquial cooldown
        ct = row.get("created_time")
        is_recent = False
        if isinstance(ct, (int, float)):
            is_recent = float(ct) >= 1704067200.0
        elif isinstance(ct, str) and ct:
            try:
                is_recent = float(ct) >= 1704067200.0
            except ValueError:
                is_recent = any(y in ct for y in ("2024", "2025", "2026"))
        return [(txt, is_recent)]
    if grp == "lccc":
        dlg = row.get("dialog") or row.get("conversation") or row.get("text")
        if isinstance(dlg, list):
            parts = [str(x).replace(" ", "").strip() for x in dlg if isinstance(x, str) and x.strip()]
            return [("\n".join(parts[:16]), True)] if parts else []
        if isinstance(dlg, str) and dlg.strip():
            return [(dlg.replace(" ", "").strip(), True)]
        return []
    if grp == "fineweb2":
        txt = row.get("text", "")
        if isinstance(txt, str) and 40 <= len(txt) <= 10000:
            return [(txt.strip()[:2200], False)]
        return []
    if grp == "cwt2":
        tox = row.get("toxicity") or {}
        if isinstance(tox, dict) and tox.get("label", 0) != 0:
            return []
        qs = row.get("quality_score")
        if qs is not None and float(qs) < 0.65:
            return []
        dom = row.get("domain") or {}
        is_coll = False
        if isinstance(dom, dict):
            sl = str(dom.get("single_label", "")).lower()
            ml = [str(x).lower() for x in (dom.get("multi_label") or [])]
            allowed = ("dialogue", "social", "entertainment", "lifestyle", "culture", "education", "technology", "news", "encyclopedia")
            if sl not in allowed and not any(x in allowed for x in ml):
                return []
            is_coll = sl in ("dialogue", "social", "entertainment", "lifestyle")
        t = row.get("text", "")
        if isinstance(t, str) and 40 <= len(t) <= 8000:
            return [(t.strip()[:2000], is_coll)]
        return []
    if grp == "wildchat":
        lang = row.get("language")
        if lang and lang != "Chinese":
            return []
        conv = row.get("conversation")
        if not isinstance(conv, list):
            return []
        out: list[tuple[str, bool]] = []
        for turn in conv:
            if isinstance(turn, dict) and turn.get("role") == "user":
                c = str(turn.get("content", "") or "").strip()
                if len(c) >= 12 and len(_CJK_RE.findall(c)) >= 8:
                    out.append((c[:600], True))
        return out
    if grp == "wenet":
        out = []
        for k in ("original_text", "target_text"):
            v = row.get(k)
            if isinstance(v, str) and len(v) >= 8:
                out.append((v.strip()[:300], True))
        return out
    if grp == "dianping":
        t = row.get("sentence", "")
        if isinstance(t, str) and len(t.strip()) >= 12:
            return [(t.strip()[:500], True)]
        return []
    if grp == "kdconv":
        msgs = row.get("messages")
        if isinstance(msgs, list):
            parts = [str(m.get("message", "")).strip() for m in msgs if isinstance(m, dict) and m.get("message")]
            return [("\n".join(parts), True)] if parts else []
        return []
    if grp == "xhs_chasm":
        parts = []
        for k in ("title", "description", "comments"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip()[:500])
            elif isinstance(v, list):
                for x in v[:12]:
                    if isinstance(x, str) and x.strip():
                        parts.append(x.strip()[:200])
        return [("\n".join(parts), True)] if parts else []
    if grp == "bilibili":
        parts = [str(row.get(k, "") or "").strip()[:300] for k in ("title", "desc", "dynamic")]
        parts = [p for p in parts if p]
        return [("\n".join(parts), True)] if parts else []
    return []


def _open_hf_stream(repo: str, config: str | None, split: str, data_files: dict | None, revision: str | None, shard: tuple[int, int] | None):
    from datasets import load_dataset

    kw: dict = {"split": split, "streaming": True}
    if revision:
        kw["revision"] = revision
    if data_files:
        ds = load_dataset(repo, data_files=data_files, **kw)
    elif config:
        ds = load_dataset(repo, config, **kw)
    else:
        ds = load_dataset(repo, **kw)
    if shard is not None:
        num_s, idx_s = shard
        n_avail = getattr(ds, "num_shards", 1) or 1
        if n_avail >= num_s:
            ds = ds.shard(num_shards=num_s, index=idx_s)
        elif idx_s > 0:
            return iter(())
    return iter(ds)


def _iter_option_a_docs(
    isolator: EvalIsolator,
    seed: int = 42,
    prefetch_size: int = 512,
) -> Iterator[tuple[str, str, bool]]:
    """Stream (group, doc_text, is_cooldown_eligible) across all 10 Option A corpora.

    Enforces locked sampling rule: small colloquial sets (xhs_chasm, bilibili, dianping,
    kdconv, wildchat, wenet) are repeated at most 2x-3x (never 10x+).
    """
    rng = random.Random(seed)

    # (label, grp, weight, repo, config, split, data_files, revision, shard, max_epochs, cooldown_always)
    specs = [
        # Core large 1x sources (sharded across parallel HTTP streams for >1.5M tok/s)
        ("zhihu-0", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 0), 1, False),
        ("zhihu-1", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 1), 1, False),
        ("zhihu-2", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 2), 1, False),
        ("zhihu-3", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 3), 1, False),
        ("zhihu-4", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 4), 1, False),
        ("zhihu-5", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 5), 1, False),
        ("zhihu-6", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 6), 1, False),
        ("zhihu-7", "zhihu_qa", 0.045, "KrisTHL181/zhihu-qa", None, "train", None, None, (8, 7), 1, False),
        ("cwt2-0", "cwt2", 0.04, "CASIA-LM/ChineseWebText2.0", None, "test", {"test": ["ChineseWebText2.0/part-0001.jsonl.gz", "ChineseWebText2.0/part-0002.jsonl.gz"]}, None, None, 1, False),
        ("cwt2-1", "cwt2", 0.04, "CASIA-LM/ChineseWebText2.0", None, "test", {"test": ["ChineseWebText2.0/part-0003.jsonl.gz", "ChineseWebText2.0/part-0004.jsonl.gz"]}, None, None, 1, False),
        ("cwt2-2", "cwt2", 0.04, "CASIA-LM/ChineseWebText2.0", None, "test", {"test": ["ChineseWebText2.0/part-0005.jsonl.gz", "ChineseWebText2.0/part-0006.jsonl.gz"]}, None, None, 1, False),
        ("cwt2-3", "cwt2", 0.04, "CASIA-LM/ChineseWebText2.0", None, "test", {"test": ["ChineseWebText2.0/part-0007.jsonl.gz", "ChineseWebText2.0/part-0008.jsonl.gz"]}, None, None, 1, False),
        ("cwt2-4", "cwt2", 0.04, "CASIA-LM/ChineseWebText2.0", None, "test", {"test": ["ChineseWebText2.0/part-0009.jsonl.gz", "ChineseWebText2.0/part-0010.jsonl.gz"]}, None, None, 1, False),
        ("fw2-0", "fineweb2", 0.032, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", None, None, (6, 0), 1, False),
        ("fw2-1", "fineweb2", 0.032, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", None, None, (6, 1), 1, False),
        ("fw2-2", "fineweb2", 0.032, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", None, None, (6, 2), 1, False),
        ("fw2-3", "fineweb2", 0.032, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", None, None, (6, 3), 1, False),
        ("fw2-4", "fineweb2", 0.032, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", None, None, (6, 4), 1, False),
        ("fw2-5", "fineweb2", 0.032, "HuggingFaceFW/fineweb-2", "cmn_Hani", "train", None, None, (6, 5), 1, False),
        ("lccc-0", "lccc", 0.045, "thu-coai/lccc", None, "train", None, "refs/convert/parquet", (4, 0), 1, True),
        ("lccc-1", "lccc", 0.045, "thu-coai/lccc", None, "train", None, "refs/convert/parquet", (4, 1), 1, True),
        ("lccc-2", "lccc", 0.045, "thu-coai/lccc", None, "train", None, "refs/convert/parquet", (4, 2), 1, True),
        ("lccc-3", "lccc", 0.045, "thu-coai/lccc", None, "train", None, "refs/convert/parquet", (4, 3), 1, True),
        # High-value smaller colloquial sources (capped strictly at 2x-3x!)
        ("wildchat", "wildchat", 0.03, "allenai/WildChat-1M", None, "train", None, None, None, 2, True),
        ("wenet", "wenet", 0.015, "TaurenMountain/WenetSpeech-Formal", None, "train", None, None, None, 1, True),
        ("dianping", "dianping", 0.015, "zm-hf/dianping-classification", None, "train", None, None, None, 2, True),
        ("kdconv", "kdconv", 0.01, "thu-coai/kdconv", None, "train", None, "refs/convert/parquet", None, 3, True),
        ("xhs-chasm", "xhs_chasm", 0.015, "Jingyi77/CHASM-Covert_Advertisement_on_RedNote", None, "train", {"train": ["train_part_1.parquet", "train_part_2.parquet"]}, None, None, 3, True),
        ("bilibili", "bilibili", 0.015, "wencan2024/bilibili-masterpieces", None, "train", None, None, None, 3, True),
    ]

    stop_ev = threading.Event()
    SENTINEL = object()
    eval_excl = 0
    excl_lock = threading.Lock()

    def producer(spec, q: queue.Queue):
        nonlocal eval_excl
        label, grp, _w, repo, cfg, split, dfiles, rev, shard, max_ep, cool_always = spec
        local_excl = 0
        try:
            for ep in range(max_ep):
                if stop_ev.is_set():
                    break
                try:
                    it = _open_hf_stream(repo, cfg, split, dfiles, rev, shard)
                except Exception as e:
                    if rev is None:
                        try:
                            it = _open_hf_stream(repo, cfg, split, dfiles, "refs/convert/parquet", shard)
                        except Exception as e2:
                            print(f"[v9-data] Skip {label} ({repo}): {e} / {e2}", flush=True)
                            break
                    else:
                        print(f"[v9-data] Skip {label} ({repo}): {e}", flush=True)
                        break

                for row in it:
                    if stop_ev.is_set():
                        break
                    for raw_txt, is_rc in _extract_opt_a(grp, row):
                        txt = clean_text(raw_txt)
                        if len(txt) < 16:
                            continue
                        if _AD_SPAM_RE.search(txt) or _INSTRUCT_SLOP_RE.search(txt[:200]):
                            continue
                        if len(_TRAD_MARKERS_RE.findall(txt[:500])) >= 2:
                            continue
                        if isolator.hits(txt):
                            local_excl += 1
                            continue
                        cool_ok = cool_always or is_rc
                        while not stop_ev.is_set():
                            try:
                                q.put((grp, txt, cool_ok), timeout=0.5)
                                break
                            except queue.Full:
                                continue
        except Exception as e:
            print(f"[v9-data] Producer {label} ended: {e}", flush=True)
        finally:
            if local_excl:
                with excl_lock:
                    eval_excl += local_excl
            while not stop_ev.is_set():
                try:
                    q.put(SENTINEL, timeout=0.5)
                    break
                except queue.Full:
                    continue

    active: list[tuple[str, float, queue.Queue, threading.Thread]] = []
    for sp in specs:
        q: queue.Queue = queue.Queue(maxsize=prefetch_size)
        t = threading.Thread(target=producer, args=(sp, q), daemon=True)
        t.start()
        active.append((sp[0], sp[2], q, t))

    try:
        while active:
            weights = [w for _, w, _, _ in active]
            idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
            label, w, q, _t = active[idx]
            try:
                item = q.get(timeout=8.0)
            except queue.Empty:
                # Don't let one slow stream (e.g. WenetSpeech) stall the other 18 streams
                continue
            if item is SENTINEL:
                print(f"[v9-data] Exhausted '{label}' (eval_excluded={eval_excl:,})", flush=True)
                active.pop(idx)
                continue
            yield item
    finally:
        stop_ev.set()


def build_dual_task_episodes(
    doc: str,
    py_conv: VerifiedLexiconPinyin,
    tok: SongyanTokenizer,
    rng: random.Random,
    max_episodes_per_doc: int = 4,
) -> list[list[int]]:
    """Build [BOS, (optional ctx), <PY>, syl_1..syl_n, <HZ>, hanzi_1..hanzi_n, EOS] episodes."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(doc) if c.strip()]
    episodes: list[list[int]] = []
    prev_ctx = ""
    for cl in clauses:
        clean_cl = _STRIP_INNER_RE.sub("", cl)
        if not (4 <= len(clean_cl) <= 36) or not _PURE_CJK_RE.fullmatch(clean_cl):
            prev_ctx = cl[-48:]
            continue
        syls = py_conv.convert(clean_cl)
        if syls is None:
            prev_ctx = cl[-48:]
            continue
        # 50% empty-context standalone typing (matches standalone sentences & utterance starts),
        # 50% with preceding clause context (up to 40 chars) for multi-sentence typing.
        ctx = prev_ctx[-40:] if (prev_ctx and rng.random() < 0.50) else ""
        prompt = tok.format_pinyin_prompt(ctx, syls)
        ids = tok.encode(prompt + clean_cl, add_bos=True, add_eos=True)
        if len(ids) <= 220:
            episodes.append(ids)
            if len(episodes) >= max_episodes_per_doc:
                break
        prev_ctx = cl[-48:]
    return episodes


_W_TOK: SongyanTokenizer | None = None
_W_PY: VerifiedLexiconPinyin | None = None
_W_DUAL_PROB: float = 0.45


def _encode_doc_chunk(batch: list[tuple[str, str, bool, int]]) -> dict:
    """Worker: encode a batch of (grp, doc, cool_ok, seed) into packed uint16 arrays + OOF sentences."""
    tok = _W_TOK
    py_conv = _W_PY
    assert tok is not None and py_conv is not None

    main_lm: list[int] = []
    main_dual: list[int] = []
    cool_lm: list[int] = []
    cool_dual: list[int] = []
    val_toks: list[int] = []
    oof_rows: list[str] = []
    src_counts: Counter[str] = Counter()

    for grp, doc, cool_ok, s_seed in batch:
        rng = random.Random(s_seed)
        dh = hashlib.blake2b(doc.encode("utf-8"), digest_size=4).digest()
        h_int = int.from_bytes(dh, "little")
        is_val = (h_int % 500) == 0

        if not is_val and (h_int % 10) == 0:
            fid = doc_fold_id(doc, num_folds=5)
            for raw in _CLAUSE_SPLIT_RE.split(doc):
                s = _STRIP_INNER_RE.sub("", raw)
                if 6 <= len(s) <= 36 and _PURE_CJK_RE.fullmatch(s):
                    oof_rows.append(json.dumps({"fold": fid, "grp": grp, "sent": s}, ensure_ascii=False))
                    break

        lm_ids = tok.encode(doc, add_bos=True, add_eos=True)
        if len(lm_ids) < 8:
            continue

        if is_val:
            val_toks.extend(lm_ids)
            for ep in build_dual_task_episodes(doc, py_conv, tok, rng, max_episodes_per_doc=2):
                val_toks.extend(ep)
            continue

        to_cool = cool_ok and ((h_int % 4) == 0)
        do_dual = rng.random() < _W_DUAL_PROB
        eps = build_dual_task_episodes(doc, py_conv, tok, rng, max_episodes_per_doc=12) if do_dual else []

        if to_cool:
            cool_lm.extend(lm_ids)
            for ep in eps:
                cool_dual.extend(ep)
        else:
            main_lm.extend(lm_ids)
            src_counts[grp] += len(lm_ids)
            for ep in eps:
                main_dual.extend(ep)

    return {
        "main_lm": np.asarray(main_lm, dtype=np.uint16),
        "main_dual": np.asarray(main_dual, dtype=np.uint16),
        "cool_lm": np.asarray(cool_lm, dtype=np.uint16),
        "cool_dual": np.asarray(cool_dual, dtype=np.uint16),
        "val": np.asarray(val_toks, dtype=np.uint16),
        "oof": oof_rows,
        "src_counts": dict(src_counts),
        "n_docs": len(batch),
    }


def build_v9_corpus(args: argparse.Namespace) -> None:
    global _W_TOK, _W_PY, _W_DUAL_PROB
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_tok = SongyanTokenizer.load(args.base_tokenizer)
    tok = SongyanTokenizer.extend_with_pinyin(base_tok)
    assert tok.vocab_size == 8608 and tok.is_pinyin_aware
    tok.save(out_dir / "tokenizer.json")
    print(f"[v9-data] Saved v9 pinyin-aware tokenizer (vocab={tok.vocab_size}) -> {out_dir / 'tokenizer.json'}", flush=True)

    py_conv = VerifiedLexiconPinyin.from_tsv_gz(args.word_py_tsv)
    isolator = load_merged_isolator(args.eval_blocklist, args.extra_blocklist or None)

    target_main = int(args.target_tokens)
    target_cool = int(args.cooldown_tokens)
    target_val = int(args.val_tokens)
    dual_ratio = float(args.dual_task_ratio)
    max_oof = int(args.max_oof_sentences)
    workers = max(1, int(args.workers))

    # Fork worker pool BEFORE spawning HF producer threads & allocating multi-GB numpy arrays
    # so workers share py_conv copy-on-write and stay 100% fork-safe!
    _W_TOK = tok
    _W_PY = py_conv
    _W_DUAL_PROB = 1.0
    pool = mp.get_context("fork").Pool(processes=workers) if workers > 1 else None
    print(f"[v9-data] Forked {workers} tokenizer+Viterbi workers (dual_prob={_W_DUAL_PROB:.2f})", flush=True)

    main_arr = np.empty(target_main, dtype=np.uint16)
    cool_arr = np.empty(target_cool, dtype=np.uint16)
    val_arr = np.empty(target_val, dtype=np.uint16)
    main_pos = 0
    cool_pos = 0
    val_pos = 0
    main_lm_toks = 0
    main_dual_toks = 0
    cool_lm_toks = 0
    cool_dual_toks = 0
    oof_count = 0
    doc_count = 0
    next_log = 50_000
    src_tok_counts: Counter[str] = Counter()

    oof_fh = (out_dir / "oof_sentences.jsonl").open("w", encoding="utf-8")

    def append_np(arr: np.ndarray, pos: int, cap: int, chunk: np.ndarray) -> int:
        if pos >= cap or len(chunk) == 0:
            return pos
        n = min(len(chunk), cap - pos)
        arr[pos : pos + n] = chunk[:n]
        return pos + n

    def iter_batches(batch_size: int = 512):
        buf: list[tuple[str, str, bool, int]] = []
        seq = args.seed * 1000003
        for grp, doc, cool_ok in _iter_option_a_docs(isolator, seed=args.seed):
            seq += 1
            buf.append((grp, doc, cool_ok, seq))
            if len(buf) >= batch_size:
                yield buf
                buf = []
        if buf:
            yield buf

    try:
        it_res = (
            pool.imap_unordered(_encode_doc_chunk, iter_batches(512), chunksize=1)
            if pool is not None
            else map(_encode_doc_chunk, iter_batches(512))
        )
        for res in it_res:
            doc_count += res["n_docs"]
            src_tok_counts.update(res["src_counts"])

            if val_pos < target_val:
                val_pos = append_np(val_arr, val_pos, target_val, res["val"])

            if oof_count < max_oof and res["oof"]:
                take = res["oof"][: max_oof - oof_count]
                for line in take:
                    oof_fh.write(line + "\n")
                oof_count += len(take)

            # Enforce exact dual_ratio cap on main and cooldown buffers
            if main_pos < target_main:
                before = main_pos
                main_pos = append_np(main_arr, main_pos, target_main, res["main_lm"])
                main_lm_toks += main_pos - before
                if (main_dual_toks / max(1, main_lm_toks + main_dual_toks)) < dual_ratio:
                    before = main_pos
                    main_pos = append_np(main_arr, main_pos, target_main, res["main_dual"])
                    main_dual_toks += main_pos - before

            if cool_pos < target_cool:
                before = cool_pos
                cool_pos = append_np(cool_arr, cool_pos, target_cool, res["cool_lm"])
                cool_lm_toks += cool_pos - before
                if (cool_dual_toks / max(1, cool_lm_toks + cool_dual_toks)) < dual_ratio:
                    before = cool_pos
                    cool_pos = append_np(cool_arr, cool_pos, target_cool, res["cool_dual"])
                    cool_dual_toks += cool_pos - before

            if doc_count >= next_log:
                dt = time.time() - t0
                tps = (main_pos + cool_pos) / max(1e-6, dt)
                print(
                    f"[v9-data] docs={doc_count:,} | main={main_pos/1e6:.1f}/{target_main/1e6:.0f}M "
                    f"(dual={100*main_dual_toks/max(1,main_pos):.1f}%) | "
                    f"cool={cool_pos/1e6:.1f}/{target_cool/1e6:.0f}M | "
                    f"val={val_pos/1e6:.2f}M | oof={oof_count:,} | {tps/1e6:.2f}M tok/s | {dt:.0f}s",
                    flush=True,
                )
                while next_log <= doc_count:
                    next_log += 50_000

            if main_pos >= target_main and cool_pos >= target_cool and val_pos >= target_val and oof_count >= max_oof:
                break
    finally:
        oof_fh.close()
        if pool is not None:
            pool.terminate()
            pool.join()

    np.save(out_dir / "train_tokens.npy", main_arr[:main_pos])
    np.save(out_dir / "cooldown_tokens.npy", cool_arr[:cool_pos])
    np.save(out_dir / "val_tokens.npy", val_arr[:val_pos])

    meta = {
        "vocab_size": tok.vocab_size,
        "docs_processed": doc_count,
        "main_tokens": main_pos,
        "main_lm_tokens": main_lm_toks,
        "main_dual_tokens": main_dual_toks,
        "cooldown_tokens": cool_pos,
        "cooldown_lm_tokens": cool_lm_toks,
        "cooldown_dual_tokens": cool_dual_toks,
        "val_tokens": val_pos,
        "oof_sentences": oof_count,
        "source_lm_tokens": dict(src_tok_counts.most_common()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "corpus_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v9-data] DONE: {json.dumps(meta, ensure_ascii=False)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-py")
    p_exp.add_argument("--lexicon-json", required=True)
    p_exp.add_argument("--out-tsv-gz", required=True)

    p_bld = sub.add_parser("build")
    p_bld.add_argument("--out-dir", required=True)
    p_bld.add_argument("--base-tokenizer", required=True)
    p_bld.add_argument("--word-py-tsv", required=True)
    p_bld.add_argument("--eval-blocklist", required=True)
    p_bld.add_argument("--extra-blocklist", default="")
    p_bld.add_argument("--target-tokens", type=int, default=2_250_000_000)
    p_bld.add_argument("--cooldown-tokens", type=int, default=250_000_000)
    p_bld.add_argument("--val-tokens", type=int, default=2_000_000)
    p_bld.add_argument("--dual-task-ratio", type=float, default=0.30)
    p_bld.add_argument("--max-oof-sentences", type=int, default=300_000)
    p_bld.add_argument("--workers", type=int, default=24)
    p_bld.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.cmd == "export-py":
        VerifiedLexiconPinyin.export_tsv_gz_from_lexicon_json(args.lexicon_json, args.out_tsv_gz)
    else:
        build_v9_corpus(args)


if __name__ == "__main__":
    main()
