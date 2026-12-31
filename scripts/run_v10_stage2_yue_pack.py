#!/usr/bin/env python3
"""Stage 2 Zero-Forgetting Language Pack Expansion: pack_yue.sylp (Cantonese + 30% Jyutping Dual-Task).

Hard v3.3 invariants:
  1. Loads frozen Stage 1 checkpoint (.sybase + pack_cmn + pack_en) and 100% FREEZES every
     single parameter of .sybase, pack_cmn, and pack_en -> mathematically 0.000000% drift
     under IME Schema static masking!
  2. Adds `pack_yue` (SwiGLU FFN + Cantonese Engram at L2/L6 + 1 FP32 Router column).
  3. Trains ONLY `pack_yue` on ~800M-1.1B tokens of verified commercial zero-NC modern Cantonese:
       - HuggingFaceFW/fineweb-2 (yue_Hani, ODC-By-1.0)
       - Direct HTTP HPLT 3.0 (`https://data.hplt-project.org/three/sorted/yue_Hant.map`, CC0-1.0)
         with automatic HPLT/HPLT2.0_cleaned (yue_Hant) fallback + strict CJK>=35% hygiene
       - HuggingFaceFW/finepdfs (yue_Hani, ODC-By-1.0)
       - cis-lmu/GlotCC-V1 (yue-Hani, CC0-1.0)
       - google/smol (gatitos__en_yue, CC-BY-4.0)
       - facebook/bouquet (yue_Hant, CC-BY-4.0, auto-connected when HF_TOKEN is authorized)
       - raptorkwok/cantonese-chinese-parallel-corpus-base (CC0-1.0, public)
       - fsicoli/common_voice_22_0 (`yue` + `zh-HK` train/validated transcripts, CC0-1.0)
       - CanCLID/zoengjyutgaai (CC0-1.0, STRICT <=5% idiom cap)
       - Optional crawled HK Cantonese open text (`hk_open_yue_text.jsonl`)
  4. 30% Jyutping (`\\t\\x1ej:`) dual-task sequences (`<bos><ime_ctx>...<ime_jp>...<ime_hz>...<eos>`)
     converted via VerifiedPhoneticViterbi (`artifacts/v10/jyutping_lexicon.tsv.gz`, 126k Unicode-3.0
     Unihan + CC-BY-4.0 rime-cantonese readings) using `tok.jyutping_to_id` & `tok.encode_ime_jyutping`!
  5. Interleaved with 20% cmn/en Replay Margin anchors (`P(pack_yue | cmn_replay) < 0.01`).
  6. Progressive QuEST QAT: 80% pure BF16 -> 20% cooldown H_32 Q4_G32 on pack_yue only.

Usage:
  # Local CPU smoke test (verifies 30% Jyutping dual-task + 0.000000% frozen drift in ~3s):
  PYTHONPATH=src .venv/bin/python -u scripts/run_v10_stage2_yue_pack.py --smoke
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
import queue
import random
import re
import shutil
import sys
import threading
import time
import urllib.request
from typing import Any
from collections.abc import Iterator

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.config import SongyanOmniConfig
from songyan_omni.data_utils import (
    VerifiedPhoneticViterbi,
    cjk_char_ratio,
    clean_hk_yue_text,
    resolve_lexicon_path,
)
from songyan_omni.eval_isolator import EvalIsolator, is_blacklisted_source, normalize_for_isolation
from songyan_omni.model import SongyanOmniV10
from songyan_omni.optim import PartitionedMuonAdamW
from songyan_omni.train_utils import (
    OverfitGuardTracker,
    atomic_save_checkpoint,
    cosine_warmup_lr_scale,
    ensure_fp32_critical_params,
    eval_eager_context,
    resolve_existing_checkpoint,
)
from songyan_omni.tokenizer import (
    ASCII_START,
    BOS_ID,
    CHAR_START,
    EOS_ID,
    IME_HZ_ID,
    IME_JP_ID,
    PAD_ID,
    PHONETIC_START,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)

# Verified zero-NC, zero-CC-BY-SA, zero-ancient-text modern Cantonese HF streaming sources (v3.3 Table 3.1A)
# Weights are TOKEN-BUDGET targets (compensated for doc length via token-chunked draws).
STAGE2_YUE_HF_SOURCES: tuple[tuple[str, str | None, str, str, float], ...] = (
    # (repo, subset, split, field, token_weight)
    ("HuggingFaceFW/fineweb-2", "yue_Hani", "train", "text", 0.30),
    ("HuggingFaceFW/finepdfs", "yue_Hani", "train", "text", 0.12),
    ("cis-lmu/GlotCC-V1", "yue-Hani", "train", "content", 0.12),
    ("raptorkwok/cantonese-chinese-parallel-corpus-base", None, "train", "translation.yue", 0.07),
    ("google/smol", "gatitos__en_yue", "train", "trgs", 0.015),
    ("CanCLID/zoengjyutgaai", None, "lukdinggei", "transcription", 0.025),  # Strict <= 3% idiom cap!
)

HPLT3_YUE_MAP_URL = "https://data.hplt-project.org/three/sorted/yue_Hant.map"
_CLAUSE_SPLIT_RE = re.compile(r"[。！？；!?;]+")
_STRIP_INNER_RE = re.compile(r'[，,、：:""\'\'「」『』（）()\s]')
_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")

# Exclusive / high-signal Hong Kong Cantonese markers to filter Mandarin-in-Traditional contamination
# (e.g., HPLT3 yue_Hant Mandarin YouTube subtitles) from web/PDF corpora.
_YUE_CORE_CHARS: frozenset[str] = frozenset(
    "嘅喺唔咗佢啲咁冇嚟睇畀俾咩乜㗎囉喎嘞咧啩啫嗰哋搵諗瞓啱嘢"
)
_YUE_CORE_PHRASES: tuple[str, ...] = (
    "點解", "邊個", "邊度", "唔該", "唔係", "係咪", "而家", "聽日", "琴日", "尋晚",
    "呢個", "呢啲", "返工", "放工", "收工", "搞掂", "傾計", "傾偈", "好正", "仲有",
    "咁樣", "嗰陣", "頭先", "陣間", "屋企", "食飯", "多謝", "幾好", "好耐", "唔使",
)

# Disjoint held-out HK Cantonese + CN-EN CSW validation bank (strictly blocked from training & EvalIsolator-verified!)
STAGE2_YUE_HELD_OUT_VAL: tuple[str, ...] = (
    "今日放工塞車塞咗成個鐘，返到屋企都成九點幾，求其叫個外賣算啦。",
    "唔該幫我睇下份合約有冇錯漏，聽朝十點開會要用。",
    "呢間茶餐廳嘅凍檸茶好正，不過晏晝成日要排隊等位。",
    "我頭先已經將最新嘅 code push 上咗 GitHub，得閒幫我 review 下個 PR 啦。",
    "佢喺屋企寫緊程式，話陣間落樓下買杯咖啡提下神。",
    "落大雨記得帶遮呀，出面風好大唔好冷親。",
    "點解部伺服器啱啱又斷咗線嘅？幫我 check 下個 log 睇下咩事。",
    "禮拜六我哋約咗幾個舊同事去尖沙咀飲茶，你過唔過嚟一齊食呀？",
    "呢個版本嘅介面順咗好多，唔會再好似之前咁成日窒機。",
    "唔好意思我遲咗少少，因為地鐵喺金鐘站有信號故障停咗十分鐘。",
    "你幫我問下供應商嗰批貨幾時送到，客戶聽日下晝就要驗收㗎喇。",
    "偷雞唔到蝕渣米，早知就唔慳嗰少少錢，直接買原廠配件算數啦。",
)

STAGE2_REPLAY_LEAK_VAL: tuple[str, ...] = (
    "今天下午开完会再去拿快递，顺便把报销单的发票一起交给财务。",
    "刚才把线上数据库的连接池参数重新调整了一下，延迟降了一半。",
    "Could you double-check the staging database migration before we cut the release branch?",
    "We benchmarked the ARM64 NEON kernel on a Pixel 9 and latency dropped to 4.1 ms.",
)


def is_authentic_cantonese_text(text: str, *, strict: bool = True) -> bool:
    """Return True if `text` is authentic Cantonese (rejects Traditional Mandarin web/subtitle leaks)."""
    if not text or len(text) < 6:
        return False
    if not strict:
        return True
    sample = text[:800]
    char_hits = sum(1 for ch in sample if ch in _YUE_CORE_CHARS)
    phrase_hits = sum(1 for ph in _YUE_CORE_PHRASES if ph in sample)
    score = char_hits + 2 * phrase_hits
    if len(sample) < 30:
        return score >= 1
    # Reject Traditional Mandarin docs (lots of `的` with near-zero Cantonese markers)
    mandarin_de = sample.count("的")
    yue_ge = sample.count("嘅")
    if mandarin_de >= 4 and mandarin_de > 3 * max(1, yue_ge) and char_hits < 3:
        return False
    return score >= 2


def iter_hplt3_yue_stream() -> Iterator[str]:
    """Stream modern HK/Cantonese web text directly from official HPLT 3.0 HTTP yue_Hant shards (CC0-1.0)."""
    try:
        import zstandard as zstd  # type: ignore

        with urllib.request.urlopen(HPLT3_YUE_MAP_URL, timeout=15) as r:
            shard_urls = [u.strip() for u in r.read().decode("utf-8").splitlines() if u.strip()]
        shard_urls.sort(key=lambda u: (-int(Path(u).name.split("_", 1)[0]) if Path(u).name.split("_", 1)[0].isdigit() else 0, u))
        while shard_urls:
            for url in shard_urls:
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "SongyanOmniV10/1.0"})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        dctx = zstd.ZstdDecompressor()
                        with dctx.stream_reader(resp) as reader:
                            for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                                if not line.strip():
                                    continue
                                try:
                                    txt = str(json.loads(line).get("text", "")).strip()
                                except Exception:
                                    continue
                                if len(txt) >= 16 and cjk_char_ratio(txt[:400]) >= 0.35 and is_authentic_cantonese_text(txt, strict=True):
                                    yield txt[:1500]
                except Exception:
                    continue
    except Exception:
        # Automatic fallback to HF HPLT/HPLT2.0_cleaned (yue_Hant, CC0-1.0)
        from datasets import load_dataset

        ds = load_dataset("HPLT/HPLT2.0_cleaned", "yue_Hant", split="train", streaming=True)
        while True:
            for row in ds:
                txt = str(row.get("text", "")).strip()
                if len(txt) >= 16 and cjk_char_ratio(txt[:400]) >= 0.35 and is_authentic_cantonese_text(txt, strict=True):
                    yield txt[:1500]


def load_cv22_yue_transcripts(isolator: EvalIsolator) -> list[str]:
    """Load verified human HK Cantonese sentences from fsicoli/common_voice_22_0 (yue + zh-HK train/validated)."""
    from huggingface_hub import hf_hub_download

    repo = "fsicoli/common_voice_22_0"
    assert not is_blacklisted_source(repo)
    seen: set[str] = set()
    out: list[str] = []
    for loc in ("yue", "zh-HK"):
        for tsv in ("train.tsv", "validated.tsv"):
            try:
                p = Path(hf_hub_download(repo, f"transcript/{loc}/{tsv}", repo_type="dataset"))
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for row in csv.DictReader(f, delimiter="\t"):
                        s = (row.get("sentence") or "").strip()
                        if len(s) >= 6 and s not in seen:
                            leaked, _ = isolator.is_leaked(s, source_tag=f"{repo}:{loc}")
                            if not leaked:
                                seen.add(s)
                                out.append(s)
            except Exception:
                continue
    return out


def load_bouquet_yue_sentences(isolator: EvalIsolator) -> list[str]:
    """Load facebook/bouquet (CC-BY-4.0) yue_Hant curated spoken/paragraph sentences when HF token is authorized."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    repo = "facebook/bouquet"
    assert not is_blacklisted_source(repo)
    out: list[str] = []
    seen: set[str] = set()
    for rel in (
        "benchmark_data/sentence_level/dev/yue_Hant-eng_Latn.parquet",
        "benchmark_data/sentence_level/dev/yue_Hant-cmn_Hans.parquet",
        "benchmark_data/paragraph_level/dev/yue_Hant-eng_Latn.parquet",
    ):
        try:
            p = Path(hf_hub_download(repo, rel, repo_type="dataset"))
            tbl = pq.read_table(p)
            src_col = next((c for c in ("src_text", "source", "text", "sentence") if c in tbl.column_names), None)
            if not src_col:
                continue
            for i in range(tbl.num_rows):
                s = str(tbl[src_col][i].as_py() or "").strip()
                if len(s) >= 6 and s not in seen and cjk_char_ratio(s) >= 0.35:
                    leaked, _ = isolator.is_leaked(s, source_tag=repo)
                    if not leaked:
                        seen.add(s)
                        out.append(s)
        except Exception:
            # Gated repo if HF_TOKEN not accepted — skip gracefully
            break
    return out


def maybe_jyutping_dual_task(
    text: str,
    tok: SongyanUnifiedTokenizer,
    jp_vit: VerifiedPhoneticViterbi | None,
    rng: random.Random,
    prob: float = 0.30,
) -> list[int]:
    """Encode 30% of Cantonese sequences as `<bos><ime_ctx>ctx<ime_jp>jp_syls...<ime_hz>yue_text<eos>`."""
    if jp_vit is None or rng.random() >= prob or len(text) < 6:
        return tok.encode(text, add_bos=True, add_eos=True)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    prev_ctx = ""
    candidates: list[tuple[str, str, list[str]]] = []
    for cl in clauses:
        clean_cl = _STRIP_INNER_RE.sub("", cl)
        if 3 <= len(clean_cl) <= 24 and _PURE_CJK_RE.fullmatch(clean_cl):
            syls = jp_vit.convert(clean_cl)
            if syls is not None and all(s in tok.jyutping_to_id for s in syls):
                ctx = prev_ctx[-48:] if (prev_ctx and rng.random() < 0.65) else ""
                candidates.append((ctx, clean_cl, syls))
        prev_ctx = cl[-48:]
    if not candidates:
        return tok.encode(text, add_bos=True, add_eos=True)
    ctx, tgt, syls = rng.choice(candidates)
    return tok.encode_ime_jyutping(ctx, syls, tgt, add_bos=True, add_eos=True)


def real_yue_and_replay_stream(
    tok: SongyanUnifiedTokenizer,
    isolator: EvalIsolator,
    jp_vit: VerifiedPhoneticViterbi | None,
    val_blocker: set[str],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    replay_ratio: float = 0.20,
    jyutping_prob: float = 0.30,
    hk_open_yue_jsonl: Path | None = None,
    resume_step: int = 0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Background-prefetched (input_ids [B, T], is_replay_mask [B, T]) with token-budgeted Cantonese (+30% Jyutping) + 20% cmn/en replay."""
    from datasets import load_dataset

    q: queue.Queue[tuple[torch.Tensor, torch.Tensor]] = queue.Queue(maxsize=16)

    def _epoch_list_iter(items: list[str], seed: int) -> Iterator[str]:
        # Finite single-epoch shuffled iterator so repeat-epoch cap counters are exact!
        sh = list(items)
        random.Random(seed).shuffle(sh)
        for s in sh:
            yield s

    def _extract_field(row: object, field: str | None) -> str:
        if isinstance(row, str):
            return row.strip()
        if not isinstance(row, dict):
            return ""
        val: object = row
        if field:
            for part in field.split("."):
                val = val.get(part) if isinstance(val, dict) else None
                if val is None:
                    break
        if val is None:
            val = row.get("text", "")
        if isinstance(val, list):
            parts = [str(x).strip() for x in val if str(x).strip()]
            return "，".join(parts)
        return str(val or "").strip()

    # Per-source max repeat epochs so small spoken/idiom pools never overfit
    _MAX_EPOCHS: dict[str, int] = {
        "raptorkwok/cantonese-chinese-parallel-corpus-base": 6,
        "google/smol": 4,
        "CanCLID/zoengjyutgaai": 3,
        "fsicoli/common_voice_22_0:yue": 8,
        "facebook/bouquet:yue": 8,
        "hk_open_yue_crawl": 4,
    }
    _WEB_STRICT_FILTER_REPOS: frozenset[str] = frozenset({
        "HuggingFaceFW/fineweb-2",
        "HuggingFaceFW/finepdfs",
        "cis-lmu/GlotCC-V1",
        "HPLT/HPLT3.0:yue_Hant",
    })

    def _producer() -> None:
        seed_base = 20261214 + resume_step * 997
        rng = random.Random(seed_base)
        # Entry format: [repo, field, make_iter_fn, current_iter, token_weight, epochs_done, max_epochs, strict_yue_filter]
        yue_sources: list[list] = []

        for s_idx, (repo, subset, split, field, w) in enumerate(STAGE2_YUE_HF_SOURCES):
            assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"
            try:
                ds = (
                    load_dataset(repo, subset, split=split, streaming=True)
                    if subset
                    else load_dataset(repo, split=split, streaming=True)
                )
                ds = ds.shuffle(seed=seed_base + s_idx * 97, buffer_size=64)
                max_ep = _MAX_EPOCHS.get(repo, 999)
                yue_sources.append(
                    [repo, field, (lambda d=ds: iter(d)), iter(ds), float(w), 0, max_ep, repo in _WEB_STRICT_FILTER_REPOS]
                )
                print(
                    f"[stage2-data] Connected Cantonese stream: {repo} ({subset or split}) "
                    f"field={field} tok_w={w} max_ep={max_ep}",
                    flush=True,
                )
            except Exception as e:
                print(f"[stage2-data] Skipping {repo}: {str(e)[:90]}", flush=True)

        # Direct HTTP HPLT 3.0 yue_Hant (CC0-1.0, strictly filtered for authentic Cantonese)
        yue_sources.append(["HPLT/HPLT3.0:yue_Hant", None, iter_hplt3_yue_stream, iter_hplt3_yue_stream(), 0.08, 0, 999, True])
        print("[stage2-data] Connected Cantonese stream: HPLT 3.0 direct HTTP (yue_Hant, strict yue filter) tok_w=0.08", flush=True)

        # CV22 yue + zh-HK human spoken transcripts (CC0-1.0)
        cv_sents = load_cv22_yue_transcripts(isolator)
        if cv_sents:
            ep_cnt = [0]
            def _mk_cv(s=cv_sents, c=ep_cnt):
                c[0] += 1
                return _epoch_list_iter(s, seed_base + 20261 + c[0] * 31)
            yue_sources.append(["fsicoli/common_voice_22_0:yue", None, _mk_cv, _mk_cv(), 0.08, 0, _MAX_EPOCHS["fsicoli/common_voice_22_0:yue"], False])
            print(f"[stage2-data] Mounted {len(cv_sents):,} CV22 yue/zh-HK spoken transcripts tok_w=0.08 max_ep=8", flush=True)

        # facebook/bouquet yue (CC-BY-4.0, auto-connected when gated HF_TOKEN accepted)
        bq_sents = load_bouquet_yue_sentences(isolator)
        if bq_sents:
            ep_cnt_b = [0]
            def _mk_bq(s=bq_sents, c=ep_cnt_b):
                c[0] += 1
                return _epoch_list_iter(s, seed_base + 20262 + c[0] * 31)
            yue_sources.append(["facebook/bouquet:yue", None, _mk_bq, _mk_bq(), 0.03, 0, _MAX_EPOCHS["facebook/bouquet:yue"], False])
            print(f"[stage2-data] Mounted {len(bq_sents):,} facebook/bouquet yue sentences tok_w=0.03 max_ep=8", flush=True)

        # Optional local crawled HK Cantonese open text (with forum vote-counter stripping + repeat cap)
        if hk_open_yue_jsonl is not None and hk_open_yue_jsonl.is_file():
            hk_lines = []
            for l in hk_open_yue_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not l.strip():
                    continue
                try:
                    cleaned = clean_hk_yue_text(str(json.loads(l).get("text", "")))
                except Exception:
                    continue
                if len(cleaned) >= 8 and normalize_for_isolation(cleaned[:512]) not in val_blocker:
                    leaked_h, _ = isolator.is_leaked(cleaned[:512], source_tag="hk_open_yue_crawl")
                    if not leaked_h:
                        hk_lines.append(cleaned)
            if hk_lines:
                ep_cnt_h = [0]
                def _mk_hk(s=hk_lines, c=ep_cnt_h):
                    c[0] += 1
                    return _epoch_list_iter(s, seed_base + 20263 + c[0] * 31)
                yue_sources.append(["hk_open_yue_crawl", None, _mk_hk, _mk_hk(), 0.16, 0, _MAX_EPOCHS["hk_open_yue_crawl"], False])
                print(f"[stage2-data] Mounted {len(hk_lines):,} cleaned HK Cantonese texts tok_w=0.16 max_ep=4", flush=True)

        assert yue_sources
        # Replay anchors: 75% Mandarin (fineweb-2 cmn_Hani) + 25% English (fineweb-edu) so pack_yue
        # hijacks NEITHER Mandarin NOR English during code-switching!
        replay_cmn_ds = load_dataset("HuggingFaceFW/fineweb-2", "cmn_Hani", split="train", streaming=True).shuffle(
            seed=seed_base + 7, buffer_size=64
        )
        replay_cmn_it = iter(replay_cmn_ds)
        replay_en_ds = None
        replay_en_it = None
        try:
            replay_en_ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True).shuffle(
                seed=seed_base + 19, buffer_size=64
            )
            replay_en_it = iter(replay_en_ds)
            print("[stage2-data] Connected dual replay anchors: 75% cmn_Hani + 25% en fineweb-edu", flush=True)
        except Exception as e:
            print(f"[stage2-data] English replay fallback (cmn-only): {str(e)[:80]}", flush=True)

        # Pack full seq_len blocks separately for Cantonese and CMN/EN replay so 0% GPU compute is wasted on PAD_ID!
        yue_buf: list[int] = []
        rep_buf: list[int] = []
        n_rep_rows = max(1, int(round(batch_size * replay_ratio)))
        n_yue_rows = batch_size - n_rep_rows
        src_tok_counts: dict[str, int] = {}
        yue_filter_drops = 0
        batches_emitted = 0
        chunk_tok_target = 192  # Token-chunked draw eliminates 30x doc-length skew against spoken corpora!

        def _fill_yue() -> list[int]:
            nonlocal yue_filter_drops
            while len(yue_buf) < seq_len:
                ws = [ent[4] for ent in yue_sources]
                if sum(ws) <= 0.0:
                    # Fallback if every source somehow exhausted: reopen web streams
                    for ent in yue_sources:
                        if ent[6] >= 100:
                            ent[4] = 0.25
                            ent[3] = ent[2]()
                    ws = [ent[4] for ent in yue_sources]
                idx = rng.choices(range(len(yue_sources)), weights=ws, k=1)[0]
                entry = yue_sources[idx]
                repo, field, make_it, _it, _w, _ep, max_ep, strict_yue = entry
                pulled_toks = 0
                tries = 0
                while pulled_toks < chunk_tok_target and tries < 24 and entry[4] > 0.0:
                    tries += 1
                    try:
                        row = next(entry[3])
                    except StopIteration:
                        entry[5] += 1
                        if entry[5] >= max_ep:
                            entry[4] = 0.0
                            print(f"[stage2-cap] Source '{repo}' hit repeat cap ({entry[5]} epochs) -> muted.", flush=True)
                            break
                        entry[3] = make_it()
                        continue
                    except Exception:
                        try:
                            entry[3] = make_it()
                        except Exception:
                            pass
                        continue
                    txt = _extract_field(row, field)
                    if len(txt) < 8:
                        continue
                    if strict_yue and (not is_authentic_cantonese_text(txt, strict=True)):
                        yue_filter_drops += 1
                        continue
                    if normalize_for_isolation(txt[:512]) in val_blocker:
                        continue
                    leaked, _ = isolator.is_leaked(txt[:512], source_tag=repo)
                    if leaked:
                        continue
                    ids = maybe_jyutping_dual_task(txt[:512], tok, jp_vit, rng, prob=jyutping_prob)
                    if len(ids) >= 6:
                        yue_buf.extend(ids)
                        src_tok_counts[repo] = src_tok_counts.get(repo, 0) + len(ids)
                        pulled_toks += len(ids)
            out = yue_buf[:seq_len]
            del yue_buf[:seq_len]
            return out

        def _fill_rep() -> list[int]:
            nonlocal replay_cmn_it, replay_en_it
            while len(rep_buf) < seq_len:
                use_en = (replay_en_it is not None) and (rng.random() < 0.25)
                try:
                    if use_en:
                        row = next(replay_en_it)
                        src_tag = "HuggingFaceFW/fineweb-edu"
                    else:
                        row = next(replay_cmn_it)
                        src_tag = "HuggingFaceFW/fineweb-2"
                except StopIteration:
                    if use_en and replay_en_ds is not None:
                        replay_en_it = iter(replay_en_ds)
                    else:
                        replay_cmn_it = iter(replay_cmn_ds)
                    continue
                except Exception:
                    try:
                        if use_en and replay_en_ds is not None:
                            replay_en_it = iter(replay_en_ds)
                        else:
                            replay_cmn_it = iter(replay_cmn_ds)
                    except Exception:
                        pass
                    continue
                txt = str(row.get("text", "")).strip()
                if len(txt) < 12:
                    continue
                if normalize_for_isolation(txt[:512]) in val_blocker:
                    continue
                leaked, _ = isolator.is_leaked(txt[:512], source_tag=src_tag)
                if leaked:
                    continue
                ids = tok.encode(txt[:512], add_bos=True, add_eos=True)
                if len(ids) >= 6:
                    rep_buf.extend(ids)
            out = rep_buf[:seq_len]
            del rep_buf[:seq_len]
            return out

        while True:
            rows_ids: list[list[int]] = []
            rows_rep: list[list[bool]] = []
            for _ in range(n_yue_rows):
                rows_ids.append(_fill_yue())
                rows_rep.append([False] * seq_len)
            for _ in range(n_rep_rows):
                rows_ids.append(_fill_rep())
                rows_rep.append([True] * seq_len)
            batches_emitted += 1
            if batches_emitted in (1, 400, 2000, 8000):
                tot_t = max(1, sum(src_tok_counts.values()))
                top_mix = sorted(src_tok_counts.items(), key=lambda kv: -kv[1])[:10]
                mix_s = ", ".join(f"{k.split('/')[-1]}={100.0*v/tot_t:.1f}%" for k, v in top_mix)
                print(
                    f"[stage2-mix] batches={batches_emitted} yue_toks={tot_t:,} yue_filter_drops={yue_filter_drops:,} | {mix_s}",
                    flush=True,
                )
            q.put((torch.tensor(rows_ids, dtype=torch.long), torch.tensor(rows_rep, dtype=torch.bool)))

    threading.Thread(target=_producer, daemon=True).start()
    while True:
        ids_cpu, rep_cpu = q.get()
        yield ids_cpu.to(device, non_blocking=True), rep_cpu.to(device, non_blocking=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage1-ckpt", default="/content/drive/MyDrive/songyan_v10/stage1b/stage1b_final.pt")
    parser.add_argument("--init-pack-yue", default="", help="Optional pack_yue_best.pt to warm-start pure low-LR QAT4 cooldown")
    parser.add_argument("--qat-start-frac", type=float, default=0.80, help="Fraction of total_steps before enabling Q4_G32 QAT (0.0 = step 1)")
    parser.add_argument("--jyutping-tsv", default=str(ROOT / "artifacts" / "v10" / "jyutping_lexicon.tsv.gz"))
    parser.add_argument("--hk-open-yue-jsonl", default="/content/drive/MyDrive/songyan_v10/stage2_data/hk_open_yue_text.jsonl")
    parser.add_argument("--total-steps", type=int, default=6000)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--muon-lr", type=float, default=1e-3)
    parser.add_argument("--adamw-lr", type=float, default=4e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--jyutping-prob", type=float, default=0.30)
    parser.add_argument("--replay-margin", type=float, default=0.01)
    parser.add_argument("--replay-weight", type=float, default=8.0)
    parser.add_argument("--replay-lin-weight", type=float, default=1.5, help="Linear anti-hijack hinge weight so P(yue|rep) drops cleanly < 1%")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--out-dir", default="/content/artifacts_v10/stage2_yue")
    parser.add_argument("--drive-dir", default="/content/drive/MyDrive/songyan_v10/stage2_yue")
    args = parser.parse_args()

    if torch.cuda.is_available() and not args.smoke:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")
    isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    assert tok.vocab_size == VOCAB_SIZE
    for repo, *_ in STAGE2_YUE_HF_SOURCES:
        assert not is_blacklisted_source(repo), f"Blacklisted source: {repo}"

    jp_tsv = resolve_lexicon_path(args.jyutping_tsv, "jyutping_lexicon.tsv.gz")
    jp_vit = VerifiedPhoneticViterbi.from_tsv(jp_tsv, frozenset(tok.jyutping_to_id.keys())) if jp_tsv is not None else None
    if jp_vit is not None:
        print(f"[stage2:yue] Loaded {len(jp_vit.word_syls):,} verified Jyutping Viterbi readings -> {jp_tsv}", flush=True)
    elif not args.smoke:
        raise FileNotFoundError(
            "Missing jyutping_lexicon.tsv.gz! Expected locally or at /content/drive/MyDrive/songyan_v10/artifacts/jyutping_lexicon.tsv.gz"
        )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not args.smoke) else torch.float32

    if args.smoke:
        args.total_steps = 12
        args.grad_accum = 1
        args.batch_size = 4
        args.seq_len = 28
        args.out_dir = str(ROOT / ".scratch" / "stage2_yue_smoke")
        # Verify real Jyutping dual-task encoding using tok.jyutping_to_id!
        assert jp_vit is not None, "Expected artifacts/v10/jyutping_lexicon.tsv.gz for Stage 2 Jyutping dual-task!"
        jp_sample = maybe_jyutping_dual_task("香港職場。佢喺屋企寫緊代碼，唔該幫我睇下。", tok, jp_vit, random.Random(7), prob=1.0)
        assert IME_JP_ID in jp_sample and IME_HZ_ID in jp_sample
        jp_toks = [t for t in jp_sample if t >= PHONETIC_START]
        assert len(jp_toks) >= 4, f"Expected >=4 Jyutping phonetic token IDs, got {jp_toks}"
        # Verify HK Cantonese forum vote-counter line stripping & authentic Cantonese filter
        assert clean_hk_yue_text("1519 Like\n佢喺屋企寫緊代碼\n210 Dislike\n32 讚") == "佢喺屋企寫緊代碼"
        assert is_authentic_cantonese_text("佢喺屋企寫緊代碼，話陣間食完晚飯就會推上 GitHub 等你睇。", strict=True)
        assert not is_authentic_cantonese_text("大家好！歡迎收看我的頻道，最近天氣非常酷熱，今天要跟大家分享的是新的手機開箱。", strict=True)
        print(f"[stage2-smoke] Verified Jyutping dual-task + HK vote hygiene + authentic-Cantonese filter: len={len(jp_sample)}, jp_syl_tokens={len(jp_toks)}", flush=True)

        cfg = SongyanOmniConfig(
            tier="stage2_smoke",
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            shared_ffn_dim=64,
            mhc_streams=4,
            pack_names=("cmn", "en"),
            pack_ffn_dim=96,
            engram_layers=(1, 2),
            engram_num_buckets=256,
            engram_dim=32,
            engram_num_heads=4,
            max_seq_len=128,
        )
        model = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
    else:
        ckpt = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
        cfg_d = dict(ckpt["config"])
        cfg_d["pack_names"] = tuple(cfg_d["pack_names"])
        cfg_d["engram_layers"] = tuple(cfg_d["engram_layers"])
        cfg_d["audio_fusion_layers"] = tuple(cfg_d["audio_fusion_layers"])
        cfg = SongyanOmniConfig(**cfg_d)
        model = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        # Match frozen Stage 1 Q4_G32 QAT state BEFORE adding pack_yue so pack_yue adapts to true Q4 base activations
        if ckpt.get("qat_active", False):
            model.set_qat(enabled=True, bits=cfg.qat_bits)
            print(f"[stage2:yue] Matched frozen Stage 1 QAT state (bits={cfg.qat_bits}) from {args.stage1_ckpt}", flush=True)

    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
    # Snapshot cmn/en reference logits BEFORE adding pack_yue
    probe_cmn = torch.randint(288, 900, (2, 16), device=device)
    probe_cmn[:, 0] = BOS_ID
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        ref_logits_cmn = model(input_ids=probe_cmn, allowed_packs=("cmn", "en"))["logits"].clone()

    # Add pack_yue (conservative init_bias=-1.5) and 100% FREEZE .sybase + pack_cmn + pack_en
    # Keep trainable pack_yue weights in FP32 master precision (with BF16 autocast) so Engram/router/AdamW never underflow!
    model.add_language_pack("yue")
    model.to(device=device, dtype=torch.float32)
    ensure_fp32_critical_params(model)
    with torch.no_grad():
        for layer in model.layers:
            if "yue" in layer.engram_packs and abs(float(layer.engram_packs["yue"].engram_alpha.item())) < 0.02:
                layer.engram_packs["yue"].engram_alpha.data.fill_(0.05)
    model.freeze_base_and_packs(trainable_packs=("yue",), train_speech=False)

    opt = PartitionedMuonAdamW(
        model, muon_lr=args.muon_lr, adamw_lr=5e-3 if args.smoke else args.adamw_lr, weight_decay=0.1
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if (args.drive_dir and not args.smoke) else None
    if drive_dir is not None and drive_dir.parent.is_dir():
        drive_dir.mkdir(parents=True, exist_ok=True)

    val_blocker: set[str] = set()
    for s_v in STAGE2_YUE_HELD_OUT_VAL + STAGE2_REPLAY_LEAK_VAL:
        leaked_v, _ = isolator.is_leaked(s_v, source_tag="stage2_val")
        assert not leaked_v, f"Stage 2 val sentence leaked against EvalIsolator: {s_v}"
        val_blocker.add(normalize_for_isolation(s_v))

    def _extract_yue_sd() -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if (".pack_ffns.yue." in k)
            or (".engram_packs.yue." in k)
            or (".router.router_cols.yue" in k)
            or (".router.router_biases.yue" in k)
        }

    tracker = OverfitGuardTracker(
        metric_name="val_ce_yue",
        lower_is_better=True,
        min_delta=1e-3,
        warn_patience=3,
        stop_patience=args.early_stop_patience,
        history_path=out_dir / "stage2_yue_eval_history.jsonl",
    )

    start_step = 0
    qat_start = int(args.total_steps * args.qat_start_frac)
    qat_active = False
    resume_p = resolve_existing_checkpoint(
        [out_dir / "pack_yue_latest.pt", (drive_dir / "pack_yue_latest.pt") if drive_dir else ""]
    )
    if (not args.smoke) and resume_p is not None:
        rc = torch.load(resume_p, map_location="cpu", weights_only=False)
        model.load_state_dict(rc["state_dict"], strict=False)
        start_step = int(rc.get("step", 0))
        qat_active = bool(rc.get("qat_active", start_step > qat_start))
        if opt.muon is not None and rc.get("muon_state") is not None:
            opt.muon.load_state_dict(rc["muon_state"])
        if opt.adamw is not None and rc.get("adamw_state") is not None:
            opt.adamw.load_state_dict(rc["adamw_state"])
        tracker.load_state_dict(rc.get("overfit_tracker", {}))
        if qat_active:
            for layer in model.layers:
                for m in layer.pack_ffns["yue"].modules():
                    if hasattr(m, "qat_enabled"):
                        m.qat_enabled = True
        ensure_fp32_critical_params(model)
        model.freeze_base_and_packs(trainable_packs=("yue",), train_speech=False)
        print(f"[stage2:yue] Resumed from {resume_p} at step={start_step} (qat={int(qat_active)})", flush=True)
    elif (not args.smoke) and args.init_pack_yue:
        ip = Path(args.init_pack_yue)
        if not ip.is_file():
            raise FileNotFoundError(f"--init-pack-yue not found: {ip}")
        rc = torch.load(ip, map_location="cpu", weights_only=False)
        sd_init = rc.get("state_dict", rc)
        model.load_state_dict(sd_init, strict=False)
        ensure_fp32_critical_params(model)
        model.freeze_base_and_packs(trainable_packs=("yue",), train_speech=False)
        print(f"[stage2:yue] Warm-started pack_yue from {ip} (src_step={rc.get('step', '?')}, qat_start={qat_start})", flush=True)

    if (not args.smoke) and (not args.no_compile) and device.type == "cuda":
        if model.compile_blocks(mode="default"):
            print("[stage2:yue] Enabled in-place torch.compile on all 24 blocks + fused chunked CE + batched Muon NS5!", flush=True)

    stream = (
        None
        if args.smoke
        else real_yue_and_replay_stream(
            tok,
            isolator,
            jp_vit,
            val_blocker,
            args.batch_size,
            args.seq_len,
            device,
            jyutping_prob=args.jyutping_prob,
            hk_open_yue_jsonl=Path(args.hk_open_yue_jsonl) if args.hk_open_yue_jsonl else None,
            resume_step=start_step,
        )
    )

    t0 = time.time()
    smoke_rng = random.Random(20261214)
    smoke_yue_texts = [
        "佢喺屋企寫緊代碼，話陣間push上GitHub。",
        "聽日兩點半開會講下API嘅進度，唔該帶埋份文件。",
        "偷雞唔到蝕渣米，唔該幫我睇下個bug。",
    ]

    @torch.inference_mode()
    def _eval_yue_val() -> dict[str, float]:
        model.eval()
        tot_nll, tot_tok = 0.0, 0
        jp_nll, jp_tok = 0.0, 0
        py_vals_v: list[float] = []
        rep_vals_v: list[float] = []
        val_rng = random.Random(20261215)
        with eval_eager_context():
            for txt in STAGE2_YUE_HELD_OUT_VAL:
                ids_v = tok.encode(txt, add_bos=True, add_eos=True)
                t = torch.tensor([ids_v], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    ov = model(input_ids=t, top_k=len(model.cfg.pack_names), return_logits=True)
                l = ov["logits"][:, :-1, :].float()
                tg = t[:, 1:]
                tot_nll += float(F.cross_entropy(l.reshape(-1, VOCAB_SIZE), tg.reshape(-1), reduction="sum").item())
                tot_tok += int(tg.numel())
                yi = ov["router_stats"][-1]["active_names"].index("yue")
                py_vals_v.append(float(ov["router_stats"][-1]["probs"][..., yi].mean().item()))

                if jp_vit is not None:
                    jp_ids = maybe_jyutping_dual_task(txt, tok, jp_vit, val_rng, prob=1.0)
                    if IME_JP_ID in jp_ids and IME_HZ_ID in jp_ids:
                        hz_pos = jp_ids.index(IME_HZ_ID)
                        if hz_pos < len(jp_ids) - 1:
                            tj = torch.tensor([jp_ids], dtype=torch.long, device=device)
                            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                                oj = model(input_ids=tj, top_k=len(model.cfg.pack_names), return_logits=True)
                            jl = oj["logits"][:, hz_pos:-1, :].float()
                            jtg = tj[:, hz_pos + 1 :]
                            jp_nll += float(F.cross_entropy(jl.reshape(-1, VOCAB_SIZE), jtg.reshape(-1), reduction="sum").item())
                            jp_tok += int(jtg.numel())

            for txt in STAGE2_REPLAY_LEAK_VAL:
                ids_r = tok.encode(txt, add_bos=True, add_eos=True)
                tr = torch.tensor([ids_r], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    orv = model(input_ids=tr, top_k=len(model.cfg.pack_names), return_logits=False)
                yi = orv["router_stats"][-1]["active_names"].index("yue")
                rep_vals_v.append(float(orv["router_stats"][-1]["probs"][..., yi].mean().item()))
        model.train()
        return {
            "val_ce_yue": round(tot_nll / max(1, tot_tok), 4),
            "val_ce_jp": round(jp_nll / max(1, jp_tok), 4) if jp_tok > 0 else 0.0,
            "val_P_yue_on_yue": round(100.0 * sum(py_vals_v) / max(1, len(py_vals_v)), 1),
            "val_P_yue_on_rep": round(100.0 * sum(rep_vals_v) / max(1, len(rep_vals_v)), 2),
        }

    def _yue_payload(st_step: int, metrics: dict[str, Any], *, include_opt: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "pack": "yue",
            "step": st_step,
            "qat_active": qat_active,
            "config": asdict(model.cfg),
            "state_dict": _extract_yue_sd(),
            "metrics": metrics,
            "overfit_tracker": tracker.state_dict(),
        }
        if include_opt:
            d["muon_state"] = opt.muon.state_dict() if opt.muon is not None else None
            d["adamw_state"] = opt.adamw.state_dict() if opt.adamw is not None else None
        return d

    last_metrics: dict[str, Any] = {}
    for step in range(start_step + 1, args.total_steps + 1):
        if (not qat_active) and step > qat_start:
            # Snapshot pre-QAT pack and reset best-val tracker so QAT4 cooldown is never rolled back to BF16!
            if not args.smoke:
                atomic_save_checkpoint(
                    out_dir / "pack_yue_pre_qat.pt",
                    _yue_payload(step - 1, last_metrics),
                    drive_dir=drive_dir,
                    tag="stage2-yue-preqat",
                    async_drive=True,
                )
            tracker.best_val = float("inf")
            tracker.best_step = 0
            tracker.consecutive_worse = 0
            qat_active = True
            for layer in model.layers:
                for m in layer.pack_ffns["yue"].modules():
                    if hasattr(m, "qat_enabled"):
                        m.qat_enabled = True
            print(f"[stage2:yue] Step {step}: ENABLED QuEST H_32 Q4_G32 QAT on pack_yue (reset best-val tracker for QAT phase)!", flush=True)

        lr_s = cosine_warmup_lr_scale(step, args.total_steps, warmup_steps=min(args.warmup_steps, max(1, args.total_steps // 10)), min_scale=0.08)
        opt.set_lr_scale(lr_s, args.muon_lr, 5e-3 if args.smoke else args.adamw_lr)
        opt.zero_grad()
        ce_acc = rm_acc = yue_on_rep_acc = yue_on_yue_acc = 0.0

        for _ in range(args.grad_accum):
            if args.smoke:
                # Real Cantonese + Jyutping dual-task sequences paired with Mandarin replay anchors!
                y_rows = []
                for k in range(args.batch_size // 2):
                    s = smoke_yue_texts[(step + k) % len(smoke_yue_texts)]
                    ids_y = maybe_jyutping_dual_task(s, tok, jp_vit, smoke_rng, prob=0.50)[: args.seq_len]
                    y_rows.append(ids_y + [PAD_ID] * (args.seq_len - len(ids_y)))
                ids_y_t = torch.tensor(y_rows, dtype=torch.long, device=device)
                ids_r_t = torch.randint(288, 900, (args.batch_size // 2, args.seq_len), device=device)
                ids_r_t[:, 0] = BOS_ID
                ids = torch.cat([ids_y_t, ids_r_t], dim=0)
                is_rep = torch.cat(
                    [
                        torch.zeros((args.batch_size // 2, args.seq_len), dtype=torch.bool, device=device),
                        torch.ones((args.batch_size // 2, args.seq_len), dtype=torch.bool, device=device),
                    ],
                    dim=0,
                )
            else:
                ids, is_rep = next(stream)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=ids, top_k=len(model.cfg.pack_names), return_logits=False)
                hidden_shift = out["hidden"][:, :-1, :]
                targets = ids[:, 1:]
                yue_tok_mask = (~is_rep) & (ids != PAD_ID)
                # Keep ASCII/English tokens inside HK CN-EN text free to route to pack_en!
                is_ascii_en = (ids >= ASCII_START) & (ids < CHAR_START)
                yue_route_mask = yue_tok_mask & (~is_ascii_en)
                rep_tok_mask = is_rep & (ids != PAD_ID)
                yue_tgt_mask = (~is_rep[:, 1:]) & (targets != PAD_ID)

                ce_targets = torch.where(yue_tgt_mask, targets, torch.full_like(targets, -100))
                ce, _z = model.fused_chunked_ce_and_z_loss(hidden_shift, ce_targets, ignore_index=-100, chunk_size=2048)
                yf = yue_route_mask.float()
                y_denom = yf.sum().clamp(min=1.0)
                rf = rep_tok_mask.float()
                r_denom = rf.sum().clamp(min=1.0)
                pos_route_losses = []
                lin_rep_losses = []
                for st in out["router_stats"]:
                    yi = st["active_names"].index("yue")
                    p_y = st["probs"][..., yi]
                    pos_route_losses.append(((-torch.log(p_y.clamp(min=1e-6))) * yf).sum() / y_denom)
                    lin_rep_losses.append((F.relu(p_y - args.replay_margin) * rf).sum() / r_denom)
                route_pos = torch.stack(pos_route_losses).mean()
                rm_lin = torch.stack(lin_rep_losses).mean()
                rm = model.compute_replay_margin_loss(
                    out["router_stats"], "yue", replay_mask=rep_tok_mask, margin=args.replay_margin
                )
                loss_micro = (
                    ce + 0.5 * route_pos + args.replay_weight * rm + args.replay_lin_weight * rm_lin
                ) / float(args.grad_accum)
            loss_micro.backward()

            ce_acc += float(ce.item()) / float(args.grad_accum)
            rm_acc += float(rm.item()) / float(args.grad_accum)
            with torch.no_grad():
                pr_vals, py_vals = [], []
                for st in out["router_stats"]:
                    yi = st["active_names"].index("yue")
                    pr_vals.append(float(st["probs"][..., yi][rep_tok_mask].mean().item()))
                    if bool(yue_route_mask.any()):
                        py_vals.append(float(st["probs"][..., yi][yue_route_mask].mean().item()))
                    else:
                        py_vals.append(float(st["probs"][..., yi][yue_tok_mask].mean().item()))
                yue_on_rep_acc += (sum(pr_vals) / max(len(pr_vals), 1)) / float(args.grad_accum)
                yue_on_yue_acc += (sum(py_vals) / max(len(py_vals), 1)) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        train_ema = tracker.update_train_loss(ce_acc)
        last_metrics = {
            "ce": round(ce_acc, 4),
            "train_ce_ema": round(train_ema, 4),
            "rm": round(rm_acc, 5),
            "P_yue_on_yue": round(yue_on_yue_acc * 100.0, 1),
            "P_yue_on_rep": round(yue_on_rep_acc * 100.0, 2),
            "qat_active": float(qat_active),
        }

        if args.smoke or step in (1, 5, 10, 25, 50) or step % 100 == 0 or step == args.total_steps:
            print(
                f"[stage2:yue] step={step}/{args.total_steps} ce={ce_acc:.4f} rm={rm_acc:.5f} "
                f"P(yue|yue)={yue_on_yue_acc*100:.1f}% P(yue|rep)={yue_on_rep_acc*100:.2f}% lr_s={lr_s:.3f} qat={int(qat_active)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % (args.total_steps if args.smoke else args.eval_every) == 0 or step == args.total_steps:
            ev = _eval_yue_val()
            st_ev = tracker.record_eval(step, ev["val_ce_yue"], val_ce_for_gap=ev["val_ce_yue"], metrics=ev, tag="stage2-yue")
            last_metrics.update(ev)
            last_metrics["train_val_gap"] = st_ev["train_val_gap"]
            print(
                f"[stage2:yue-eval] step={step} val_ce_yue={ev['val_ce_yue']:.4f} (best={st_ev['best_val']:.4f}@{st_ev['best_step']}) "
                f"val_ce_jp={ev['val_ce_jp']:.4f} val_P(yue|yue)={ev['val_P_yue_on_yue']:.1f}% "
                f"val_P(yue|rep)={ev['val_P_yue_on_rep']:.2f}% gap={st_ev['train_val_gap']:+.4f}",
                flush=True,
            )
            if st_ev["is_best"]:
                atomic_save_checkpoint(
                    out_dir / "pack_yue_best.pt",
                    _yue_payload(step, last_metrics),
                    drive_dir=drive_dir,
                    tag="stage2-yue-best",
                    async_drive=True,
                )
            if st_ev["should_stop"]:
                print(f"[stage2:yue] Early-stopping at step={step} -> rolling back to pack_yue_best.pt.", flush=True)
                break

        if (not args.smoke) and (step % args.save_every == 0 or step == args.total_steps):
            atomic_save_checkpoint(
                out_dir / "pack_yue_latest.pt",
                _yue_payload(step, last_metrics, include_opt=True),
                drive_dir=drive_dir,
                tag="stage2-yue",
                async_drive=True,
            )

    # Restore best pack_yue checkpoint (from QAT phase when QAT ran) before final export
    final_step = step if "step" in locals() else start_step
    best_p = resolve_existing_checkpoint(
        [out_dir / "pack_yue_best.pt", (drive_dir / "pack_yue_best.pt") if drive_dir else ""]
    )
    if best_p is not None:
        b_ck = torch.load(best_p, map_location="cpu", weights_only=False)
        model.load_state_dict(b_ck["state_dict"], strict=False)
        qat_active = bool(b_ck.get("qat_active", qat_active))
        final_step = int(b_ck.get("step", final_step))
        last_metrics = dict(b_ck.get("metrics", last_metrics))
        for layer in model.layers:
            for m in layer.pack_ffns["yue"].modules():
                if hasattr(m, "qat_enabled"):
                    m.qat_enabled = qat_active
        print(f"[stage2:yue] Exported best checkpoint {best_p.name} (step={final_step}, qat={int(qat_active)})", flush=True)

    # Hard Go/No-Go verification: 0.000000% drift on Mandarin/English under Schema mask!
    model.invalidate_qat_caches()
    with torch.no_grad(), eval_eager_context(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        after_logits_cmn = model(input_ids=probe_cmn, allowed_packs=("cmn", "en"))["logits"]
        drift = float((ref_logits_cmn - after_logits_cmn).abs().max().item())
    assert drift == 0.0, f"Schema-masked typing drift non-zero: {drift}"

    pack_p = out_dir / "pack_yue.pt"
    final_payload = _yue_payload(final_step, last_metrics)
    atomic_save_checkpoint(pack_p, final_payload, drive_dir=drive_dir, tag="stage2-yue-final", async_drive=False)
    print(f"[stage2:yue] DONE! drift_cmn={drift:.6f} | exported {len(final_payload['state_dict'])} tensors -> {pack_p}", flush=True)


if __name__ == "__main__":
    main()
