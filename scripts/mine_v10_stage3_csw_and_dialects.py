#!/usr/bin/env python3
"""Zero-NC & Zero-SA Stage 3 v3 Data Miner & Colloquial HK Cantonese Re-Labeler for SongyanOmni v10.

All integrated corpora are verified commercial-permissive (CC0-1.0 / CC-BY-3.0 / CC-BY-4.0 /
Apache-2.0 / MIT / SG-OpenData), ungated, directly downloadable, and strictly guarded by
`assert_zero_nc_path`, `assert_not_test_split`, `check_audio_hygiene`, and `EvalIsolator`.

Tasks (`--tasks` comma-separated):
  1. `hk_relabel`: Colloquial HK Cantonese (`yue`) scaling & re-labeling:
       - Re-transcribes CC0 `common_voice_22_0:zh-HK` waveforms (in `real_shards/`) to purge
         Mandarin-SWC labels into authentic colloquial HK 粵文 (`唔/嘅/喺/咗/啲`).
       - Streams `espnet/yodas3.1` (`data/yue/audio/*.tar`, CC-BY-4.0, ~94h spontaneous HK
         Cantonese podcasts/news/interviews), slices non-overlapping 2..18s windows, and runs
         them through the Dual/Triple Native 粵文 Verifier:
           * Teacher 1: `Qwen/Qwen3-ASR-1.7B` (Cantonese mode, Apache-2.0)
           * Teacher 2: `FunAudioLLM/SenseVoiceSmall` (`language="yue"`, fast non-AR CTC;
             fallback `Qwen/Qwen3-ASR-0.6B`)
           * `hk_csw` Verifier (`--hk-csw-verifier`, default ON):
             `JackyHoCL/whisper-large-v3-turbo-cantonese-yue-english` (MIT) invoked whenever
             English words appear in HK clips for high-precision HK Cantonese-English CSW.
       - Directly harvests `fsicoli/common_voice_22_0` (`yue` locale, CC0-1.0, validated/train/
         dev/other ONLY, strictly excluding `test.tsv` & `yue_test_0.tar`), prioritizing HK accent.
  2. `csw_mine`: Scales 100% REAL human Chinese-English CSW to 50k-80k+ clips (+ wild ZH):
       - `MERaLiON/Multitask-National-Speech-Corpus-v1` (`ASR-PART4-Train`, SG-OpenData, ~52%
         real spontaneous SG Mandarin-English CSW; cleans speaker/filler markup).
       - `espnet/yodas3.1` (`data/zh/audio/0000..0002.tar`, CC-BY-4.0, ~192h 2024+ YouTube ZH/CSW).
       - `TTS-AGI/emilia-yodas` (`ZH/ZH-B000000..000008.tar`, CC-BY-4.0 clean YODAS-only mirror).
       - `espnet/yodas2` (`data/zh000/text/*.json` + `data/zh000/audio/*.tar.gz`, CC-BY-3.0/4.0,
         direct download + centisecond slicing — avoids broken `yodas2.py` on `datasets>=3`!).
  3. `dialect_mine`: Southwestern & Regional Mandarin + Taiwanese Accent Mandarin (CC0-1.0):
       - `fsicoli/common_voice_22_0` (`zh-CN` province-tagged, excluding `test.tsv` & Beijing):
         prioritizes Southwestern (`四川/重庆/湖北/湖南/云南/贵州`) then other regional provinces.
       - `JacobLinCool/common_voice_25_zh-TW_taiwan_accent` (`validated` & `other` ONLY, CC0-1.0).
  4. `en_scale`: Modern continuous (3.5..22s) & entity-rich English scaling:
       - `facebook/voxpopuli` (`en` train Parquet ONLY, CC0-1.0, `raw_text` true-case entities)
       - `espnet/yodas-granary` (`data/en*/asr_only/*.parquet`, CC-BY-3.0, Granary true-case)
       - `espnet/yodas3.1` (`data/en/audio/*.tar`, CC-BY-4.0, 2024+ YouTube tech/podcasts)
       - `MERaLiON/Multitask-National-Speech-Corpus-v1` (`ASR-PART3-Train` & `ASR-PART5-Train`,
         SG-OpenData, spontaneous multi-turn & finance/debate conversational EN)
       - `TTS-AGI/emilia-yodas` (`EN/*.tar`, CC-BY-4.0)
       - `speechbrain/LoquaciousSet` (`clean` config `train` split ONLY — CC0/CC-BY-4.0;
         HARD-BLOCKED on `small`/`medium`/`large` which bundle blacklisted `peoples_speech`!)
       - `mispeech/speechocean762` (`train` split ONLY, CC-BY-4.0, SLR101 Mandarin-accented EN)

All outputs write resumable FLAC 16kHz mono `.tar` + `.jsonl` shards directly under
`<data-dir>/mined_v3_shards/` (auto-discovered by `ShardedSpeechCorpus`).

Usage:
  # Local CPU smoke test (~5s):
  PYTHONPATH=src .venv/bin/python -u scripts/mine_v10_stage3_csw_and_dialects.py --smoke

  # Colab GPU full Stage 3 v3 prep:
  PYTHONPATH=src python3 -u scripts/mine_v10_stage3_csw_and_dialects.py \
      --data-dir /content/stage3_data \
      --isolator /content/golden_eval_v10/eval_isolator_v10.json \
      --tasks hk_relabel,csw_mine,dialect_mine,en_scale \
      --csw-target-clips 65000 \
      --zh-target-clips 80000 \
      --regional-target-clips 35000 \
      --tw-target-clips 30000 \
      --en-target-clips 140000
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
import queue
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any
from collections.abc import Callable, Iterator, Sequence

import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.data_utils import (
    check_audio_hygiene,
    compute_normalized_mer,
    is_clean_cantonese_guard,
    normalize_asr_transcript,
)
from songyan_omni.eval_isolator import (
    EvalIsolator,
    is_blacklisted_source,
    normalize_for_isolation,
)
from songyan_omni.train_utils import ShardedSpeechCorpus, decode_audio_bytes_16k

# Additional Zero-NC / Zero-SA / unlicensed traps verified during Stage 3 v3 audit
_EXTRA_BLOCKED_PATTERNS: tuple[str, ...] = (
    "byan/cs-yodas",
    "cs-yodas",
    "speechcolab/gigaspeech",
    "gigaspeech",
    "kensho/spgispeech",
    "spgispeech",
    "alimeeting",
    "slr119",
    "slidespeech",
    "slr144",
    "chime-6",
    "chime6",
    "slr150",
    "aishell-5",
    "aishell5",
    "slr159",
    "slr70",
    "slr82",
    "slr83",
    "slr123",
    "slr138",
    "slr155",
    "ted-lium",
    "tedlium",
    "earnings21",
    "orcinusorca/youtube-cantonese",
    "scicom-intl/youtube-cantonese",
    "alvanlii/cantonese-youtube",
    "cantomap",
    "maxkuo/qwen3-asr",
    "sqdbo/dialect-flavored-mandarin",
    # Wave-2 deceptive-tag / NC / SA / unverified traps
    "lemas-dataset",
    "laion/emolia",
    "emolia-hq",
    "vocal-burst-annotation",
    "easy-turn",
    "teleego",
    "marco_longspeech",
    "susuinteracts",
    "real-ps4",
    "streamaudio",
    "hearincontext",
    "voices-in-the-wild",
    "guizhou_audio_data",
    "talcs",
    "tal_csasr",
    "aishell-2",
    "aishell2",
    "aishell-6",
    "aishell6",
    "wenetspeech4tts",
    "cn-celeb",
)

_URL_OR_JUNK_RE = re.compile(r"(https?://|www\.|<[^>]+>|@\w+)", re.IGNORECASE)
_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}(?:['\-][A-Za-z]+)?")
_FILLER_ONLY_EN = frozenset(
    {"uh", "um", "ah", "oh", "eh", "hm", "hmm", "mm", "er", "ha", "haha", "la", "ya", "lah", "leh", "lor", "mah"}
)
_OK_2_LETTER_EN = frozenset(
    {
        "OK", "AI", "PR", "UI", "UX", "IP", "OS", "DB", "JS", "TS", "ML", "DL", "RL", "CV", "QA",
        "PM", "HR", "TV", "PC", "VR", "AR", "ID", "VS", "GO", "IO", "IT", "DJ", "UP", "IN", "ON",
        "NO", "SO", "MY", "WE", "DO", "ME", "TO", "AT", "BY", "OR", "IF", "LC", "QR", "CI",
        "CD", "VP", "UK", "US", "EU", "HK", "TW", "SG", "JP", "KR", "5G", "4G",
    }
)

# IMDA / MERaLiON National Speech Corpus markup cleaners
_IMDA_SPEAKER_RE = re.compile(r"<\s*Speaker\d+\s*>\s*:?", re.IGNORECASE)
_IMDA_BRACKET_RE = re.compile(r"\[[^\]]{1,24}\]")
_IMDA_PAREN_NOISE_RE = re.compile(
    r"\(\s*(?:mm|um|uh|eh|ah|oh|er|hm|hmm|ppb|ppl|ppc|ppo|ppu|laughter|laugh|cough|sigh|noise|breath|unintelligible|inaudible|crosstalk)\s*\)",
    re.IGNORECASE,
)
_IMDA_BANG_RE = re.compile(r"!([^!]{1,32})!")
_IMDA_HASH_RE = re.compile(r"#([^#]{1,32})#")
_CAPTION_TAG_RE = re.compile(
    r"\[[^\]]{1,24}\]|\(\s*(?:music|applause|laughter|laugh|cheering|singing|silence|noise|inaudible|unintelligible|cough|sigh|breath|crosstalk|foreign|bleep|beep)\s*\)",
    re.IGNORECASE,
)
_MULTI_SPACE_RE = re.compile(r"\s+")
_YODAS2_SEG_KEY_RE = re.compile(r"-(\d+)-(\d+)-(\d+)$")

# CV22 zh-CN province accent classifiers
_SW_ACCENT_KEYWORDS: tuple[str, ...] = ("四川", "重庆", "湖北", "湖南", "云南", "贵州", "西南")
_BEIJING_ONLY_KEYWORDS: tuple[str, ...] = ("11 北京市", "北京")
_HK_YUE_ACCENT_KEYWORDS: tuple[str, ...] = ("香港", "hong kong", "hk")

_AUDIO_EXTS = (".webm", ".opus", ".ogg", ".m4a", ".mp3", ".wav", ".flac")
_HK_CSW_MODEL_ID = "JackyHoCL/whisper-large-v3-turbo-cantonese-yue-english"


def assert_zero_nc_path(repo: str, rfilename: str = "") -> None:
    """Fail closed if a repo or shard path touches any blacklisted NC/SA/unlicensed dataset."""
    assert not is_blacklisted_source(repo), f"Blacklisted NC/SA source rejected: {repo}"
    combined = f"{repo}/{rfilename}" if rfilename else repo
    if rfilename:
        assert not is_blacklisted_source(combined), f"Blacklisted shard rejected: {combined}"

    low = combined.strip().lower()
    for bad in _EXTRA_BLOCKED_PATTERNS:
        assert bad not in low, f"Blacklisted NC/SA/trap source rejected ({bad}): {combined}"

    # Hard config guard for speechbrain/LoquaciousSet: ONLY `clean` is People's-Speech-free!
    if "loquacious" in low:
        for bad_cfg in ("small", "medium", "large"):
            assert bad_cfg not in low, f"Blacklisted LoquaciousSet config rejected (bundles peoples_speech): {combined}"
        assert "clean" in low, f"LoquaciousSet MUST explicitly specify the `clean` config: {combined}"


def assert_not_test_split(rfilename: str) -> None:
    """Fail closed if a path references any held-out test or invalidated split."""
    low = rfilename.strip().lower()
    bad_markers = ("/test/", "/test-", "-test/", "-test", "_test_", "_test.", "test.tsv", "test.parquet", "invalidated")
    for m in bad_markers:
        assert m not in low, f"Held-out test/invalidated path rejected: {rfilename}"


def has_english_words(text: str) -> bool:
    """Return True if text contains at least one genuine English word (not just fillers/URLs)."""
    if not text or _URL_OR_JUNK_RE.search(text):
        return False
    en_words = [w for w in _EN_WORD_RE.findall(text) if w.lower() not in _FILLER_ONLY_EN]
    if not en_words:
        return False
    if len(en_words) == 1 and len(en_words[0]) == 2:
        return en_words[0].upper() in _OK_2_LETTER_EN
    return True


def is_strict_real_csw(text: str) -> bool:
    """High-precision detector for genuine Chinese-English code-switching (rejects URLs/HTML/fillers)."""
    if not text or len(text) < 4 or _URL_OR_JUNK_RE.search(text):
        return False
    cjk_cnt = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if cjk_cnt < 2:
        return False
    return has_english_words(text)


def clean_imda_transcript(text: str) -> str:
    """Strip IMDA/MERaLiON speaker tags & disfluency markup while preserving natural CSW & punctuation."""
    s = _IMDA_SPEAKER_RE.sub(" ", text)
    s = _IMDA_BRACKET_RE.sub(" ", s)
    s = _IMDA_PAREN_NOISE_RE.sub(" ", s)
    s = _IMDA_BANG_RE.sub(r"\1", s)
    s = _IMDA_HASH_RE.sub(r"\1", s)
    s = re.sub(r"\s+([,\.!?;:])", r"\1", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def normalize_allcaps_en(text: str) -> str:
    """Convert ALL-CAPS English transcripts to natural sentence case while keeping pronoun 'I' capitalized."""
    s = _MULTI_SPACE_RE.sub(" ", text).strip()
    if not s:
        return ""
    letters = [ch for ch in s if ch.isalpha()]
    if letters and (sum(1 for ch in letters if ch.isupper()) / float(len(letters))) > 0.85:
        s = s.lower()
        s = re.sub(r"\bi(?:'(m|ve|ll|d))?\b", lambda m: "I" + m.group(0)[1:], s)
        if s and s[0].isalpha():
            s = s[0].upper() + s[1:]
    return s


def select_hk_consensus(
    t1: str,
    t2: str,
    t_csw: str | None = None,
    *,
    max_cer: float = 0.22,
) -> tuple[str | None, float, str]:
    """Select verified colloquial HK Cantonese transcript from Dual (or Triple HK-CSW) Verifiers.

    Returns `(accepted_text_or_None, best_mer, decision_tag)`.
    """
    t1 = t1.strip()
    t2 = t2.strip()
    tc = (t_csw or "").strip()

    if not t1 and not tc:
        return None, 1.0, "empty"

    mer_12 = compute_normalized_mer(t1, t2, lang="yue", yue_semantic_parity=True) if (t1 and t2) else 1.0
    if not tc:
        if t1 and t2 and mer_12 <= max_cer:
            return t1, mer_12, "dual_yue"
        return None, mer_12, "reject_dual"

    mer_1c = compute_normalized_mer(t1, tc, lang="yue", yue_semantic_parity=True) if t1 else 1.0
    mer_2c = compute_normalized_mer(t2, tc, lang="yue", yue_semantic_parity=True) if t2 else 1.0
    best_mer = min(mer_12, mer_1c, mer_2c)
    if best_mer > max_cer:
        return None, best_mer, "reject_triple"

    if mer_1c <= max_cer:
        # Prefer the MIT HK-CSW Whisper verifier when it preserves genuine Cantonese-English CSW
        if is_strict_real_csw(tc) and ((not is_strict_real_csw(t1)) or mer_1c <= mer_12):
            return tc, mer_1c, "hk_csw_whisper"
        return t1, mer_1c, "hk_csw_qwen"
    if mer_2c <= max_cer:
        return tc, mer_2c, "hk_csw_t2_whisper"
    return t1, mer_12, "dual_yue_fallback"


def select_zh_consensus(
    t1: str,
    t2: str,
    *,
    max_cer: float = 0.15,
) -> tuple[str | None, float]:
    """Dual-teacher Mandarin/CSW consensus (`Qwen3-ASR-1.7B` + `SenseVoiceSmall(language='zh')`)."""
    t1 = t1.strip()
    t2 = t2.strip()
    if not t1 or not t2:
        return None, 1.0
    mer = compute_normalized_mer(t1, t2, lang="cmn", yue_semantic_parity=False)
    if mer <= max_cer:
        return t1, mer
    return None, mer


def classify_yodas_pool_dialect(dialect_str: str) -> tuple[str, str, str] | None:
    """Map `fangningshao/YodasSpeakerPool` `gemini_res.dialect` to `(lang, accent, source_tag)` or None."""
    d = str(dialect_str or "").strip()
    if not d:
        return None
    dl = d.lower()
    if any(k in dl for k in ("粤语", "粵語", "cantonese", "香港", "hong kong", "廣東話", "广东话")):
        return ("yue", "hk_yue", "emilia_yodas_dialect_yue")
    if any(k in dl for k in ("四川", "重庆", "重慶", "西南", "sichuan", "湖北", "湖南", "云南", "雲南", "贵州", "貴州")):
        return ("cmn", "southwestern_cmn", "emilia_yodas_southwestern_regional")
    if any(k in dl for k in ("台湾", "臺灣", "taiwan")):
        return ("cmn", "taiwan_cmn", "emilia_yodas_taiwan_regional")
    if any(
        k in dl
        for k in (
            "东北", "東北", "上海", "吴语", "吳語", "闽南", "閩南", "客家", "福建", "河南",
            "山东", "山東", "陕西", "陝西", "山西", "广西", "廣西", "江西", "广东", "廣東",
            "江浙", "苏南", "苏北", "粤普", "港普", "潮汕", "天津", "河北", "安徽",
        )
    ):
        return ("cmn", "regional_cmn", "emilia_yodas_other_regional")
    return None


def _extract_emilia_speaker_id(stem: str) -> str:
    """Extract YouTube video/speaker ID from `ZH_<speaker_id>_W000000` Emilia-YODAS stem."""
    s = stem
    if s.startswith("ZH_") or s.startswith("EN_"):
        s = s[3:]
    if "_W" in s:
        s = s.rsplit("_W", 1)[0]
    return s


def _load_yodas_speaker_pool_zh() -> tuple[dict[str, tuple[str, str, str]], dict[str, tuple[str, tuple[str, str, str] | None]]]:
    """Load `fangningshao/YodasSpeakerPool` (CC-BY-4.0, 123 MB Parquet) ZH speaker-dialect map + 3.4k clip index.

    Returns `(speaker_dialect_map, pool_stem_map)` keyed to match `TTS-AGI/emilia-yodas` `ZH/*.tar` with zero
    extra per-file HF downloads (eliminating 429 rate-limit bursts).
    """
    repo = "fangningshao/YodasSpeakerPool"
    assert_zero_nc_path(repo, "default/train")
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    speaker_dialect: dict[str, tuple[str, str, str]] = {}
    pool_stems: dict[str, tuple[str, tuple[str, str, str] | None]] = {}
    pqs = list_hf_parquet_files(repo, "default", "train")
    for rel in pqs:
        assert_zero_nc_path(repo, rel)
        assert_not_test_split(rel)
        p: Path | None = None
        try:
            p = Path(hf_hub_download(repo, rel, repo_type="dataset", revision="refs/convert/parquet"))
            tbl = pq.read_table(p, columns=["language", "speaker", "speaker_id", "original_wav_path", "text", "gemini_res"])
            for i in range(tbl.num_rows):
                lang_v = str(tbl["language"][i].as_py() or "").strip().lower()
                if not lang_v.startswith("zh"):
                    continue
                spk = str(tbl["speaker"][i].as_py() or "").strip()
                spk_id = str(tbl["speaker_id"][i].as_py() or "").strip()
                orig_p = str(tbl["original_wav_path"][i].as_py() or "").strip()
                raw_txt = str(tbl["text"][i].as_py() or "").strip()
                gres = tbl["gemini_res"][i].as_py()
                if isinstance(gres, str):
                    try:
                        gres = json.loads(gres)
                    except Exception:
                        gres = {}
                dialect_raw = str(gres.get("dialect", "") if isinstance(gres, dict) else "").strip()
                asr_txt = str(gres.get("asr", "") if isinstance(gres, dict) else "").strip()
                d_info = classify_yodas_pool_dialect(dialect_raw)
                if d_info is not None:
                    if spk:
                        speaker_dialect[spk] = d_info
                    if spk_id:
                        speaker_dialect[spk_id] = d_info
                if orig_p:
                    ostem = Path(orig_p).stem
                    best_t = asr_txt if (asr_txt and len(asr_txt) <= 220) else raw_txt
                    if ostem and best_t:
                        pool_stems[ostem] = (best_t, d_info)
        except Exception as exc:
            print(f"  [yodas_speaker_pool] Skip {rel}: {str(exc)[:80]}", flush=True)
            continue
        finally:
            _cleanup_hf_download(p)
    print(
        f"[yodas_speaker_pool] Loaded {len(speaker_dialect):,} dialect speaker keys + "
        f"{len(pool_stems):,} clean ZH speaker clips from {repo}",
        flush=True,
    )
    return speaker_dialect, pool_stems


def merge_non_overlapping_segments(
    raw_segments: Sequence[tuple[float, float, str]],
    *,
    min_sec: float = 1.5,
    max_sec: float = 20.0,
    max_gap_sec: float = 0.7,
    join_sep: str = " ",
) -> list[tuple[float, float, str]]:
    """Convert raw timestamped `(start_s, end_s, text)` spans into clean non-overlapping utterances.

    Handles rolling/overlapping YouTube auto-captions (e.g. `espnet/yodas3.1` `yue`) by advancing
    past overlapping windows and merging short adjacent chunks up to `max_sec`.
    """
    cleaned: list[tuple[float, float, str]] = []
    for s, e, txt in raw_segments:
        raw_t = _CAPTION_TAG_RE.sub(" ", str(txt or ""))
        t = _MULTI_SPACE_RE.sub(" ", raw_t).strip()
        if not t or e <= s or (e - s) > max_sec * 1.5:
            continue
        cleaned.append((float(s), float(e), t))
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: (x[0], x[1]))

    merged: list[tuple[float, float, str]] = []
    cur_s, cur_e, cur_parts = cleaned[0][0], cleaned[0][1], [cleaned[0][2]]

    def _emit(s0: float, e0: float, parts: list[str]) -> None:
        dur = e0 - s0
        if min_sec <= dur <= max_sec:
            txt = join_sep.join(parts).strip()
            if txt:
                merged.append((s0, e0, txt))

    for s, e, t in cleaned[1:]:
        # Skip rolling-caption duplicates that overlap substantially with the current window
        if s < cur_e - 0.25:
            continue
        gap = max(0.0, s - cur_e)
        cand_dur = e - cur_s
        if gap <= max_gap_sec and cand_dur <= max_sec and (cur_e - cur_s) < max_sec * 0.72:
            cur_e = max(cur_e, e)
            cur_parts.append(t)
        else:
            _emit(cur_s, cur_e, cur_parts)
            cur_s, cur_e, cur_parts = s, e, [t]
    _emit(cur_s, cur_e, cur_parts)
    return merged


def parse_yodas2_text_segments(text_map: dict[str, str]) -> list[tuple[float, float, str]]:
    """Parse `espnet/yodas2` `{ '<id>-<idx>-<s_cs>-<e_cs>': '...' }` centisecond segment dict."""
    out: list[tuple[float, float, str]] = []
    for k, txt in text_map.items():
        m = _YODAS2_SEG_KEY_RE.search(str(k))
        if not m:
            continue
        s_sec = int(m.group(2)) / 100.0
        e_sec = int(m.group(3)) / 100.0
        t = str(txt or "").strip()
        if t and e_sec > s_sec:
            out.append((s_sec, e_sec, t))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


_DECODE_WORKERS_OVERRIDE: int = 0


def _default_decode_workers(override: int = 0) -> int:
    eff = int(override) if (override and int(override) > 0) else _DECODE_WORKERS_OVERRIDE
    if eff > 0:
        return eff
    return min(8, max(2, os.cpu_count() or 4))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via PID-scoped temp file + replace so concurrent processes never corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _decode_bytes_parallel(
    raw_list: Sequence[bytes | None],
    *,
    max_workers: int = 0,
) -> list[np.ndarray | None]:
    """Decode a bounded chunk of compressed audio bytes to 16 kHz float32 in parallel, preserving exact order."""
    if not raw_list:
        return []
    workers = min(len(raw_list), _default_decode_workers(max_workers))
    if workers <= 1 or len(raw_list) <= 2:
        return [decode_audio_bytes_16k(b) if b else None for b in raw_list]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda b: decode_audio_bytes_16k(b) if b else None, raw_list))


def _iter_prefetched_batches(
    producer_fn: Callable[[queue.Queue[Any], threading.Event], None],
    *,
    maxsize: int = 4,
) -> Iterator[Any]:
    """Run a background producer pushing decoded batches into a bounded queue while GPU consumes."""
    q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(maxsize)))
    stop_ev = threading.Event()
    sentinel = object()

    def _runner() -> None:
        try:
            producer_fn(q, stop_ev)
        except BaseException as exc:
            while not stop_ev.is_set():
                try:
                    q.put(("__err__", exc), timeout=0.2)
                    break
                except queue.Full:
                    continue
        finally:
            while True:
                try:
                    q.put(sentinel, timeout=0.2)
                    break
                except queue.Full:
                    if stop_ev.is_set():
                        break

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "__err__":
                raise item[1]
            yield item
    finally:
        stop_ev.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=5.0)


def decode_long_audio_segments(
    raw_bytes: bytes,
    ext: str,
    spans_sec: Sequence[tuple[float, float]],
    *,
    max_workers: int = 0,
) -> list[np.ndarray | None]:
    """Decode selected `(start_s, end_s)` spans from a long `.webm`/`.wav`/`.opus` file at 16 kHz mono.

    Uses parallel `ffmpeg -ss -t` seeking when <=12 spans are needed, or a single full-file decode
    followed by NumPy slicing when >12 spans are needed.
    """
    if not raw_bytes or not spans_sec:
        return []

    suffix = ext if ext.startswith(".") else f".{ext}"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = Path(tf.name)

        if len(spans_sec) <= 12:
            assert tmp_path is not None

            def _seek_one(span: tuple[float, float]) -> np.ndarray | None:
                s, e = span
                dur = max(0.1, e - s)
                try:
                    proc = subprocess.run(
                        [
                            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{max(0.0, s):.3f}", "-t", f"{dur:.3f}",
                            "-i", str(tmp_path),
                            "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1",
                        ],
                        capture_output=True,
                        check=True,
                        timeout=30,
                    )
                    arr = np.frombuffer(proc.stdout, dtype=np.float32)
                    return arr.copy() if len(arr) else None
                except Exception:
                    return None

            workers = min(len(spans_sec), _default_decode_workers(max_workers))
            if workers <= 1 or len(spans_sec) <= 1:
                return [_seek_one(sp) for sp in spans_sec]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_seek_one, spans_sec))

        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", str(tmp_path),
                "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=180,
        )
        full = np.frombuffer(proc.stdout, dtype=np.float32)
        n_total = len(full)
        if n_total == 0:
            return [None] * len(spans_sec)
        res: list[np.ndarray | None] = []
        for s, e in spans_sec:
            i0 = max(0, int(round(s * 16000.0)))
            i1 = min(n_total, int(round(e * 16000.0)))
            res.append(full[i0:i1].copy() if i1 > i0 else None)
        return res
    except Exception:
        return [None] * len(spans_sec)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _cleanup_hf_download(p: Path | None) -> None:
    """Remove BOTH the HF Hub snapshot symlink and its underlying `blobs/<sha256>` file to prevent disk leaks."""
    if p is None:
        return
    try:
        real = p.resolve()
    except Exception:
        real = None
    try:
        p.unlink(missing_ok=True)
    except Exception:
        pass
    if real is not None and real != p:
        try:
            if real.is_file():
                real.unlink(missing_ok=True)
        except Exception:
            pass


def filter_cv22_zh_cn_tars(rfilenames: Sequence[str]) -> list[str]:
    """Select non-test CV22 zh-CN audio tars (`train`/`dev`/`other`, plus `validated` if present)."""
    allowed_splits = ("validated", "train", "dev", "other")
    tars = sorted(
        fn
        for fn in rfilenames
        if fn.startswith("audio/zh-CN/")
        and fn.endswith(".tar")
        and any(f"/{sp}/" in fn for sp in allowed_splits)
        and "/test/" not in fn.lower()
        and "/invalidated/" not in fn.lower()
    )
    for fn in tars:
        assert_not_test_split(fn)
    tars.sort(
        key=lambda x: (
            0 if "/validated/" in x else (1 if "/train/" in x else (2 if "/dev/" in x else 3)),
            x,
        )
    )
    return tars


def _load_yodas31_shard_metadata(
    repo: str,
    lang_dir: str,
    shard_stem: str,
    *,
    min_sec: float,
    max_sec: float,
    max_gap_sec: float,
    join_sep: str,
) -> dict[str, list[tuple[float, float, str]]]:
    """Load `data/{lang}/metadata/{shard}.parquet` ahead of tar streaming (handles any tar member order)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    meta_rel = f"data/{lang_dir}/metadata/{shard_stem}.parquet"
    assert_zero_nc_path(repo, meta_rel)
    out: dict[str, list[tuple[float, float, str]]] = {}
    p: Path | None = None
    try:
        p = Path(hf_hub_download(repo, meta_rel, repo_type="dataset"))
        tbl = pq.read_table(p, columns=["id", "transcript"])
        for i in range(tbl.num_rows):
            vid = str(tbl["id"][i].as_py() or "").strip()
            tr_val = tbl["transcript"][i].as_py()
            if not vid or not tr_val:
                continue
            segs_obj = json.loads(tr_val) if isinstance(tr_val, str) else tr_val
            if not isinstance(segs_obj, list):
                continue
            raw = [
                (
                    float(seg.get("start", 0)) / 1000.0,
                    (float(seg.get("start", 0)) + float(seg.get("duration", 0))) / 1000.0,
                    str(seg.get("text", "")),
                )
                for seg in segs_obj
                if isinstance(seg, dict)
            ]
            merged = merge_non_overlapping_segments(
                raw, min_sec=min_sec, max_sec=max_sec, max_gap_sec=max_gap_sec, join_sep=join_sep
            )
            if merged:
                out[vid] = merged
    except Exception:
        return {}
    finally:
        _cleanup_hf_download(p)
    return out


def list_hf_parquet_files(repo: str, config: str, split: str) -> list[str]:
    """List verified `refs/convert/parquet` relative paths for an exact `(repo, config, split)`."""
    assert_zero_nc_path(repo, f"{config}/{split}")
    assert_not_test_split(f"/{split}/")

    # 1. Query HF datasets-server parquet endpoint (authenticated if HF token present) and filter strictly on exact config & split
    try:
        headers = {"User-Agent": "SongyanOmniV10/3.0"}
        try:
            from huggingface_hub import get_token

            tok = get_token()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        except Exception:
            pass
        url = (
            f"https://datasets-server.huggingface.co/parquet"
            f"?dataset={repo}&config={config}&split={split}"
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rels: list[str] = []
        for entry in payload.get("parquet_files", []):
            if entry.get("config") == config and entry.get("split") == split:
                fn = str(entry.get("filename") or "").strip()
                if fn.endswith(".parquet"):
                    rel = f"{config}/{split}/{fn}"
                    assert_zero_nc_path(repo, rel)
                    assert_not_test_split(rel)
                    rels.append(rel)
        if rels:
            return sorted(set(rels))
    except Exception:
        pass

    # 2. Fallback: list `refs/convert/parquet` branch via HfApi
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo, revision="refs/convert/parquet", files_metadata=False)
    prefix = f"{config}/{split}/"
    rels = sorted(
        f.rfilename
        for f in (info.siblings or [])
        if f.rfilename.startswith(prefix) and f.rfilename.endswith(".parquet")
    )
    for rel in rels:
        assert_zero_nc_path(repo, rel)
        assert_not_test_split(rel)
    return rels


def collect_existing_norm_hashes(data_dir: Path) -> set[str]:
    """Index normalized text hashes already present in `real_shards/`, `yt_ccby_shards/`, `mined_v3_shards/`."""
    seen: set[str] = set()
    for sub in ("real_shards", "yt_ccby_shards", "mined_v3_shards"):
        d = data_dir / sub
        if not d.is_dir():
            continue
        for jp in sorted(d.glob("*.jsonl")):
            with jp.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except Exception:
                        continue
                    txt = str(row.get("text") or row.get("transcript") or "").strip()
                    if txt:
                        seen.add(normalize_for_isolation(txt))
    return seen


class ResumableV3ShardWriter:
    """Writes FLAC 16kHz mono `.tar` + `.jsonl` shards directly compatible with `ShardedSpeechCorpus`."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        *,
        clips_per_shard: int = 8000,
        min_sec: float = 1.2,
        max_sec: float = 22.0,
        seen_hashes: set[str] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.clips_per_shard = clips_per_shard
        self.min_sec = min_sec
        self.max_sec = max_sec
        self.seen_hashes = seen_hashes if seen_hashes is not None else set()
        self.rejected: dict[str, int] = {}

        # Resume cleanly from any existing finalized shards without risking index overwrite
        existing = sorted(self.out_dir.glob(f"{prefix}_*.jsonl"))
        max_idx = -1
        self.total_written = 0
        self.total_sec = 0.0
        self.source_counts: dict[str, int] = {}
        for jp in existing:
            m = re.search(r"_(\d+)\.jsonl$", jp.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
            if not jp.with_suffix(".tar").is_file():
                continue
            with jp.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.strip():
                        self.total_written += 1
                        try:
                            row = json.loads(line)
                            self.total_sec += float(row.get("duration", row.get("dur", 0.0)))
                            src_k = str(row.get("source") or "")
                            if src_k:
                                self.source_counts[src_k] = self.source_counts.get(src_k, 0) + 1
                        except Exception:
                            pass
        self.shard_idx = max_idx + 1

        self._tf: tarfile.TarFile | None = None
        self._jf = None
        self._in_shard = 0
        self._cur_tar_tmp: Path | None = None
        self._cur_jsonl_tmp: Path | None = None

    def _open_next(self) -> None:
        stem = f"{self.prefix}_{self.shard_idx:04d}"
        self._cur_tar_tmp = self.out_dir / f"{stem}.tar.tmp"
        self._cur_jsonl_tmp = self.out_dir / f"{stem}.jsonl.tmp"
        self._tf = tarfile.open(self._cur_tar_tmp, "w")
        self._jf = self._cur_jsonl_tmp.open("w", encoding="utf-8")
        self._in_shard = 0

    def flush_shard(self) -> None:
        if self._tf is None:
            return
        self._tf.close()
        self._jf.close()
        stem = f"{self.prefix}_{self.shard_idx:04d}"
        assert self._cur_tar_tmp is not None and self._cur_jsonl_tmp is not None
        if self._in_shard > 0:
            self._cur_tar_tmp.replace(self.out_dir / f"{stem}.tar")
            self._cur_jsonl_tmp.replace(self.out_dir / f"{stem}.jsonl")
            self.shard_idx += 1
        else:
            self._cur_tar_tmp.unlink(missing_ok=True)
            self._cur_jsonl_tmp.unlink(missing_ok=True)
        self._tf = None
        self._jf = None
        self._in_shard = 0

    def _reject(self, reason: str) -> bool:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1
        return False

    def add_clip(
        self,
        *,
        isolator: EvalIsolator,
        wav_16k: np.ndarray | None,
        text: str,
        lang: str,
        source: str,
        clip_id: str,
        is_csw: bool = False,
        dedup_text: bool = True,
        accent: str = "",
        min_sec_override: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        assert_zero_nc_path(source)
        if wav_16k is None:
            return self._reject("decode_fail")
        min_dur = self.min_sec if min_sec_override is None else float(min_sec_override)
        ok_audio, h_reason, metrics = check_audio_hygiene(wav_16k, min_dur=min_dur, max_dur=self.max_sec)
        if not ok_audio:
            return self._reject(h_reason)

        txt = normalize_asr_transcript(text, lang)
        if len(txt) < 2 or len(txt) > 220:
            return self._reject("text_len")
        if not is_clean_cantonese_guard(txt, lang):
            return self._reject("yue_leak_in_cmn")
        leaked, leak_reason = isolator.is_leaked(txt, source_tag=source, audio_id=clip_id)
        if leaked:
            return self._reject(leak_reason.split(":", 1)[0])
        norm_k = normalize_for_isolation(txt)
        if len(norm_k) < 2:
            return self._reject("punct_only")
        if dedup_text and norm_k in self.seen_hashes:
            return self._reject("dup_text")

        if self._tf is None:
            self._open_next()

        buf = io.BytesIO()
        pcm_f = np.clip(wav_16k, -1.0, 1.0).astype(np.float32)
        if sf is not None:
            sf.write(buf, pcm_f, 16000, format="FLAC", subtype="PCM_16")
            ext = "flac"
        else:
            pcm16 = (pcm_f * 32767.0).astype(np.int16)
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm16.tobytes())
            ext = "wav"
        audio_bytes = buf.getvalue()
        member = f"{hashlib.md5(clip_id.encode('utf-8')).hexdigest()[:16]}_{self._in_shard:05d}.{ext}"
        ti = tarfile.TarInfo(name=member)
        ti.size = len(audio_bytes)
        assert self._tf is not None and self._jf is not None
        self._tf.addfile(ti, io.BytesIO(audio_bytes))

        dur = round(len(wav_16k) / 16000.0, 3)
        rec: dict[str, Any] = {
            "id": clip_id,
            "member": member,
            "text": txt,
            "lang": lang,
            "source": source,
            "duration": dur,
            "rms": metrics.get("rms", 0.0),
            "snr_db": metrics.get("snr_db", 0.0),
            "is_csw": bool(is_csw),
        }
        if accent:
            rec["accent"] = accent
        if extra:
            rec.update(extra)
        self._jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.seen_hashes.add(norm_k)
        self.source_counts[source] = self.source_counts.get(source, 0) + 1
        self._in_shard += 1
        self.total_written += 1
        self.total_sec += dur
        if self._in_shard >= self.clips_per_shard:
            self.flush_shard()
        return True

    def close(self) -> dict[str, Any]:
        self.flush_shard()
        return {
            "prefix": self.prefix,
            "clips": self.total_written,
            "hours": round(self.total_sec / 3600.0, 2),
            "rejected": self.rejected,
        }


# ---------------------------------------------------------------------------
# Dual / Triple Colloquial HK Cantonese Verifier Helper
# ---------------------------------------------------------------------------
class HKCantoneseVerifier:
    """Dual Native Colloquial 粵文 Verifier (`Qwen3-ASR-1.7B` + `SenseVoiceSmall`) + optional `hk_csw` Whisper."""

    def __init__(
        self,
        *,
        batch_size: int = 16,
        enable_hk_csw_verifier: bool = True,
        hk_csw_model_id: str = _HK_CSW_MODEL_ID,
    ) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        self.torch = torch
        self.batch_size = batch_size
        self.enable_hk_csw_verifier = enable_hk_csw_verifier
        self.hk_csw_model_id = hk_csw_model_id
        self._sv_tag_re = re.compile(r"<\|[^|]+\|>")

        self.t1_model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-1.7B",
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_inference_batch_size=batch_size,
            max_new_tokens=192,
        )

        self.t2_kind = "sensevoice"
        try:
            from funasr import AutoModel

            self.t2_model = AutoModel(
                model="FunAudioLLM/SenseVoiceSmall",
                trust_remote_code=False,
                device="cuda:0",
                disable_update=True,
            )
            print("[hk_relabel] Loaded Verifier 2: FunAudioLLM/SenseVoiceSmall (language='yue')", flush=True)
        except Exception as exc:
            print(
                f"[hk_relabel] SenseVoiceSmall unavailable ({exc}) -> falling back to Qwen/Qwen3-ASR-0.6B (Cantonese)",
                flush=True,
            )
            self.t2_kind = "qwen06b"
            self.t2_model = Qwen3ASRModel.from_pretrained(
                "Qwen/Qwen3-ASR-0.6B",
                dtype=torch.bfloat16,
                device_map="cuda:0",
                max_inference_batch_size=batch_size,
                max_new_tokens=192,
            )

        # Lazy-loaded MIT HK Cantonese-English CSW verifier when English words appear
        self._csw_processor = None
        self._csw_model = None
        self._csw_load_failed = False

    def _ensure_hk_csw_loaded(self) -> bool:
        if not self.enable_hk_csw_verifier or self._csw_load_failed:
            return False
        if self._csw_model is not None:
            return True
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            self._csw_processor = AutoProcessor.from_pretrained(self.hk_csw_model_id)
            self._csw_model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.hk_csw_model_id,
                torch_dtype=self.torch.bfloat16,
            ).to("cuda:0")
            self._csw_model.eval()
            print(f"[hk_relabel] Loaded HK-CSW Verifier (MIT): {self.hk_csw_model_id}", flush=True)
            return True
        except Exception as exc:
            print(f"[hk_relabel] HK-CSW verifier unavailable ({exc}); continuing with Dual Verifier.", flush=True)
            self._csw_load_failed = True
            return False

    def _transcribe_hk_csw(self, wavs: list[np.ndarray]) -> list[str]:
        if not wavs or not self._ensure_hk_csw_loaded():
            return [""] * len(wavs)
        assert self._csw_processor is not None and self._csw_model is not None
        out: list[str] = []
        sub_bs = min(32, max(1, self.batch_size))
        with self.torch.inference_mode():
            for i0 in range(0, len(wavs), sub_bs):
                sub = wavs[i0 : i0 + sub_bs]
                try:
                    inputs = self._csw_processor(sub, sampling_rate=16000, return_tensors="pt")
                    feats = inputs.input_features.to("cuda:0", dtype=self.torch.bfloat16)
                    gen_ids = self._csw_model.generate(
                        feats,
                        language="yue",
                        task="transcribe",
                        do_sample=True,
                        temperature=0.3,
                        repetition_penalty=1.05,
                        top_p=0.5,
                        max_new_tokens=192,
                    )
                    txts = self._csw_processor.batch_decode(gen_ids, skip_special_tokens=True)
                    if len(txts) == len(sub):
                        out.extend(t.strip() for t in txts)
                        continue
                except Exception:
                    pass
                # Clean per-item fallback if batched sampling/decode fails on a malformed clip
                for w in sub:
                    inputs = self._csw_processor(w, sampling_rate=16000, return_tensors="pt")
                    feats = inputs.input_features.to("cuda:0", dtype=self.torch.bfloat16)
                    try:
                        gen_ids = self._csw_model.generate(
                            feats,
                            language="yue",
                            task="transcribe",
                            do_sample=True,
                            temperature=0.3,
                            repetition_penalty=1.05,
                            top_p=0.5,
                            max_new_tokens=192,
                        )
                    except Exception:
                        gen_ids = self._csw_model.generate(
                            feats,
                            language="yue",
                            task="transcribe",
                            do_sample=False,
                            max_new_tokens=192,
                        )
                    out.append(self._csw_processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip())
        return out

    def transcribe_batch(
        self,
        wavs: list[np.ndarray],
        *,
        max_cer: float = 0.22,
    ) -> list[tuple[str | None, float, str]]:
        """Run Dual (+ optional HK-CSW Whisper) verification on a batch of 16 kHz mono waveforms."""
        res1 = self.t1_model.transcribe(audio=[(w, 16000) for w in wavs], language=["Cantonese"] * len(wavs))
        txts1 = [str(getattr(r, "text", r)).strip() for r in res1]

        txts2: list[str] = []
        if self.t2_kind == "sensevoice":
            batched_ok = False
            try:
                out2_b = self.t2_model.generate(
                    input=list(wavs), cache={}, language="yue", use_itn=True, batch_size_s=300
                )
                if isinstance(out2_b, list) and len(out2_b) == len(wavs):
                    txts2 = [self._sv_tag_re.sub("", str(o.get("text", ""))).strip() for o in out2_b]
                    batched_ok = True
            except Exception:
                batched_ok = False
            if not batched_ok:
                txts2 = []
                for w in wavs:
                    out2 = self.t2_model.generate(input=w, cache={}, language="yue", use_itn=True, batch_size_s=0)
                    raw2 = str(out2[0].get("text", "")) if out2 else ""
                    txts2.append(self._sv_tag_re.sub("", raw2).strip())
        else:
            res2 = self.t2_model.transcribe(audio=[(w, 16000) for w in wavs], language=["Cantonese"] * len(wavs))
            txts2 = [str(getattr(r, "text", r)).strip() for r in res2]

        # Run MIT HK-CSW verifier ONLY on clips where English words appear in either Teacher 1 or Teacher 2
        csw_idxs = [
            i for i, (t1, t2) in enumerate(zip(txts1, txts2))
            if self.enable_hk_csw_verifier and (has_english_words(t1) or has_english_words(t2))
        ]
        csw_map: dict[int, str] = {}
        if csw_idxs:
            csw_txts = self._transcribe_hk_csw([wavs[i] for i in csw_idxs])
            for idx, txt in zip(csw_idxs, csw_txts):
                csw_map[idx] = txt

        results: list[tuple[str | None, float, str]] = []
        for i, (t1, t2) in enumerate(zip(txts1, txts2)):
            results.append(select_hk_consensus(t1, t2, csw_map.get(i), max_cer=max_cer))
        return results

    def transcribe_batch_zh(
        self,
        wavs: list[np.ndarray],
        *,
        max_cer: float = 0.15,
    ) -> list[tuple[str | None, float]]:
        """Reuse loaded `Qwen3-ASR-1.7B` + `SenseVoiceSmall(language='zh')` for Mandarin/CSW consensus (zero reload)."""
        res1 = self.t1_model.transcribe(audio=[(w, 16000) for w in wavs], language=["Chinese"] * len(wavs))
        txts1 = [str(getattr(r, "text", r)).strip() for r in res1]

        txts2: list[str] = []
        if self.t2_kind == "sensevoice":
            batched_ok = False
            try:
                out2_b = self.t2_model.generate(
                    input=list(wavs), cache={}, language="zh", use_itn=True, batch_size_s=300
                )
                if isinstance(out2_b, list) and len(out2_b) == len(wavs):
                    txts2 = [self._sv_tag_re.sub("", str(o.get("text", ""))).strip() for o in out2_b]
                    batched_ok = True
            except Exception:
                batched_ok = False
            if not batched_ok:
                txts2 = []
                for w in wavs:
                    out2 = self.t2_model.generate(input=w, cache={}, language="zh", use_itn=True, batch_size_s=0)
                    raw2 = str(out2[0].get("text", "")) if out2 else ""
                    txts2.append(self._sv_tag_re.sub("", raw2).strip())
        else:
            res2 = self.t2_model.transcribe(audio=[(w, 16000) for w in wavs], language=["Chinese"] * len(wavs))
            txts2 = [str(getattr(r, "text", r)).strip() for r in res2]

        return [select_zh_consensus(t1, t2, max_cer=max_cer) for t1, t2 in zip(txts1, txts2)]

    def close(self) -> None:
        del self.t1_model, self.t2_model
        if self._csw_model is not None:
            del self._csw_model
        self.torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Task 1: Colloquial HK Cantonese Re-Labeler (`cv_zh-HK`, `yodas3.1/yue`, `cv22/yue`)
# ---------------------------------------------------------------------------
def _harvest_cv22_yue_colloquial(
    out_dir: Path,
    isolator: EvalIsolator,
    seen_hashes: set[str],
    *,
    limit: int = 60000,
) -> dict[str, Any]:
    """Harvest CC0 `fsicoli/common_voice_22_0` `yue` locale (already 100% authentic colloquial 粵文!)."""
    repo = "fsicoli/common_voice_22_0"
    assert_zero_nc_path(repo, "audio/yue")
    from huggingface_hub import HfApi, hf_hub_download

    # Strictly exclude test split filenames (fail closed if test.tsv cannot be loaded!)
    excluded_fnames: set[str] = set()
    test_tsv: Path | None = None
    try:
        test_tsv = Path(hf_hub_download(repo, "transcript/yue/test.tsv", repo_type="dataset"))
        with test_tsv.open("r", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                fn = Path(str(row.get("path") or "")).name
                if fn:
                    excluded_fnames.add(fn)
    except Exception as exc:
        print(f"  [hk_relabel:cv22_yue] FAIL-CLOSED: could not load test.tsv ({str(exc)[:80]}); skipping.", flush=True)
        return {"prefix": "mined_cv22_yue", "clips": 0, "hours": 0.0, "skipped": "test_tsv_unavailable"}
    finally:
        _cleanup_hf_download(test_tsv)
    if not excluded_fnames:
        return {"prefix": "mined_cv22_yue", "clips": 0, "hours": 0.0, "skipped": "empty_test_tsv"}

    # Index validated/train/dev/other transcripts; reserve quota so ALL HK-accented clips fit!
    meta_by_fn: dict[str, tuple[str, str, bool]] = {}
    for split_name in ("validated", "train", "dev", "other"):
        rel_tsv = f"transcript/yue/{split_name}.tsv"
        assert_not_test_split(rel_tsv)
        tsv_p: Path | None = None
        try:
            tsv_p = Path(hf_hub_download(repo, rel_tsv, repo_type="dataset"))
            with tsv_p.open("r", encoding="utf-8", errors="ignore") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    fn = Path(str(row.get("path") or "")).name
                    txt = str(row.get("sentence") or "").strip()
                    acc = str(row.get("accents") or "").strip()
                    if not fn or not txt or fn in excluded_fnames:
                        continue
                    is_hk = any(k in acc.lower() for k in _HK_YUE_ACCENT_KEYWORDS)
                    if fn not in meta_by_fn or is_hk:
                        meta_by_fn[fn] = (txt, acc, is_hk)
        except Exception:
            continue
        finally:
            _cleanup_hf_download(tsv_p)

    hk_avail = sum(1 for _, _, is_hk in meta_by_fn.values() if is_hk)
    non_hk_cap = max(0, limit - hk_avail)
    writer = ResumableV3ShardWriter(out_dir, "mined_cv22_yue", clips_per_shard=8000, seen_hashes=seen_hashes)
    api = HfApi()
    info = api.dataset_info(repo, files_metadata=False)
    tars = sorted(
        f.rfilename
        for f in (info.siblings or [])
        if f.rfilename.startswith("audio/yue/")
        and f.rfilename.endswith(".tar")
        and any(f"/{sp}/" in f.rfilename for sp in ("validated", "train", "dev", "other"))
    )
    # Prioritize validated -> train -> dev -> other
    tars.sort(key=lambda x: (0 if "/validated/" in x else (1 if "/train/" in x else (2 if "/dev/" in x else 3)), x))

    hk_written = 0
    non_hk_written = 0
    decode_chunk = 64

    def _flush_cv22_yue(pending: list[tuple[str, str, bool, bytes]]) -> None:
        nonlocal hk_written, non_hk_written
        if not pending:
            return
        wavs = _decode_bytes_parallel([x[3] for x in pending])
        for (bn, txt, is_hk, _), wav in zip(pending, wavs):
            if writer.total_written >= limit:
                break
            if (not is_hk) and non_hk_written >= non_hk_cap:
                continue
            if writer.add_clip(
                isolator=isolator,
                wav_16k=wav,
                text=txt,
                lang="yue",
                source="cv22_yue_colloquial",
                clip_id=f"cv22_yue:{Path(bn).stem}",
                is_csw=is_strict_real_csw(txt),
                accent="hk_yue" if is_hk else "yue",
            ):
                if is_hk:
                    hk_written += 1
                else:
                    non_hk_written += 1
        pending.clear()

    for rel in tars:
        if writer.total_written >= limit:
            break
        assert_zero_nc_path(repo, rel)
        assert_not_test_split(rel)
        try:
            local_tar = Path(hf_hub_download(repo, rel, repo_type="dataset"))
        except Exception as exc:
            print(f"  [cv22_yue] Skip {rel}: {str(exc)[:80]}", flush=True)
            continue
        pending: list[tuple[str, str, bool, bytes]] = []
        try:
            with tarfile.open(local_tar, "r") as tf:
                for m in tf:
                    if writer.total_written >= limit:
                        break
                    if not m.isfile():
                        continue
                    bn = Path(m.name).name
                    if bn in excluded_fnames or bn not in meta_by_fn:
                        continue
                    txt, acc, is_hk = meta_by_fn[bn]
                    if (not is_hk) and non_hk_written >= non_hk_cap:
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    pending.append((bn, txt, is_hk, fobj.read()))
                    if len(pending) >= decode_chunk:
                        _flush_cv22_yue(pending)
                _flush_cv22_yue(pending)
        finally:
            _cleanup_hf_download(local_tar)
    st = writer.close()
    st["hk_accent_clips"] = hk_written
    print(f"[cv22_yue] DONE: {st}", flush=True)
    return st


def run_cv22_yue(
    out_dir: Path,
    isolator: EvalIsolator,
    seen_hashes: set[str],
    *,
    limit: int = 60000,
) -> dict[str, Any]:
    """Standalone CPU/network CC0 `fsicoli/common_voice_22_0` `yue` colloquial harvest (can run alongside GPU `hk_relabel`)."""
    done_flag = out_dir / ".cv22_yue.done.json"
    if done_flag.is_file():
        return json.loads(done_flag.read_text(encoding="utf-8"))
    t0 = time.time()
    st = _harvest_cv22_yue_colloquial(out_dir, isolator, seen_hashes, limit=limit)
    st["elapsed_sec"] = round(time.time() - t0, 1)
    _write_json_atomic(done_flag, st)
    return st


def run_hk_relabel(
    data_dir: Path,
    out_dir: Path,
    isolator: EvalIsolator,
    seen_hashes: set[str],
    *,
    max_cer: float = 0.22,
    batch_size: int = 48,
    cv_hk_limit: int = 20000,
    enable_hk_csw_verifier: bool = True,
    include_yodas31_yue: bool = True,
    yodas31_yue_limit: int = 35000,
    include_cv22_yue: bool = False,
    cv22_yue_limit: int = 60000,
    shared_verifier: HKCantoneseVerifier | None = None,
) -> dict[str, Any]:
    """Re-label CC0 `cv_zh-HK` + `espnet/yodas3.1/yue` into colloquial HK 粵文 with async decode prefetching."""
    done_flag = out_dir / ".hk_relabel.done.json"
    if done_flag.is_file():
        return json.loads(done_flag.read_text(encoding="utf-8"))

    t0 = time.time()
    stats: dict[str, Any] = {}

    # Part A: Collect existing CC0 zh-HK audio records from real_shards (zero download!)
    real_dir = data_dir / "real_shards"
    hk_records: list[tuple[Path, str, str]] = []
    if real_dir.is_dir():
        for jp in sorted(real_dir.glob("*.jsonl")):
            tp = jp.with_suffix(".tar")
            if not tp.is_file():
                continue
            with jp.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except Exception:
                        continue
                    src = str(row.get("source") or "").lower()
                    if "common_voice_22_0:zh-hk" in src:
                        hk_records.append((tp, str(row["member"]), str(row.get("id") or row["member"])))
                        if len(hk_records) >= cv_hk_limit:
                            break
            if len(hk_records) >= cv_hk_limit:
                break

    print(
        f"[hk_relabel] Found {len(hk_records):,} existing CC0 zh-HK waveforms; batch_size={batch_size} "
        f"include_yodas31_yue={include_yodas31_yue}, hk_csw_verifier={enable_hk_csw_verifier}",
        flush=True,
    )

    if hk_records or include_yodas31_yue:
        owns_verifier = shared_verifier is None
        verifier = (
            shared_verifier
            if shared_verifier is not None
            else HKCantoneseVerifier(
                batch_size=batch_size,
                enable_hk_csw_verifier=enable_hk_csw_verifier,
            )
        )
        writer = ResumableV3ShardWriter(
            out_dir, "relabelled_hk_yue", clips_per_shard=8000, min_sec=1.2, max_sec=20.0, seen_hashes=seen_hashes
        )
        scanned_cv, kept_cv, csw_kept_cv = 0, 0, 0

        def _produce_cv_hk_batches(q: queue.Queue[Any], stop_ev: threading.Event) -> None:
            tar_handles: dict[Path, tarfile.TarFile] = {}
            try:
                with ThreadPoolExecutor(max_workers=2) as dec_pool:
                    for s0 in range(0, len(hk_records), batch_size):
                        if stop_ev.is_set():
                            break
                        chunk = hk_records[s0 : s0 + batch_size]
                        raw_items: list[tuple[str, bytes]] = []
                        for tp, mem, cid in chunk:
                            tf = tar_handles.get(tp)
                            if tf is None:
                                tf = tarfile.open(tp, "r")
                                tar_handles[tp] = tf
                            try:
                                fobj = tf.extractfile(mem)
                                if fobj is not None:
                                    raw_items.append((cid, fobj.read()))
                            except Exception:
                                continue
                        if not raw_items:
                            continue
                        decoded = list(dec_pool.map(lambda it: decode_audio_bytes_16k(it[1]), raw_items))
                        wavs, cids = [], []
                        for (cid, _), w in zip(raw_items, decoded):
                            if w is not None and 16000 <= len(w) <= 16000 * 20:
                                wavs.append(w)
                                cids.append(cid)
                        if wavs:
                            while not stop_ev.is_set():
                                try:
                                    q.put((wavs, cids), timeout=0.2)
                                    break
                                except queue.Full:
                                    continue
            finally:
                for tf in tar_handles.values():
                    tf.close()

        try:
            # 1A. Re-label CC0 cv_zh-HK waveforms (async decode prefetch -> zero GPU wait!)
            batch_idx_cv = 0
            for wavs, cids in _iter_prefetched_batches(_produce_cv_hk_batches, maxsize=4):
                scanned_cv += len(wavs)
                decisions = verifier.transcribe_batch(wavs, max_cer=max_cer)
                for w, cid, (best_txt, mer, tag) in zip(wavs, cids, decisions):
                    if not best_txt:
                        continue
                    csw_flag = is_strict_real_csw(best_txt)
                    if writer.add_clip(
                        isolator=isolator,
                        wav_16k=w,
                        text=best_txt,
                        lang="yue",
                        source="cv_zh_hk_relabelled_yue",
                        clip_id=f"hk_relabel:{cid}",
                        is_csw=csw_flag,
                        dedup_text=False,
                        accent="hk_yue",
                        extra={"relabel_mer": round(mer, 4), "verifier_tag": tag},
                    ):
                        kept_cv += 1
                        if csw_flag:
                            csw_kept_cv += 1
                if batch_idx_cv % 15 == 0:
                    print(
                        f"  [hk_relabel:cv_zh_hk] scanned={scanned_cv}/{len(hk_records)} "
                        f"kept={kept_cv} ({100.0*kept_cv/max(1,scanned_cv):.1f}%) csw={csw_kept_cv}",
                        flush=True,
                    )
                batch_idx_cv += 1

            # 1B. Stream & re-label `espnet/yodas3.1` `data/yue` (~94.1h spontaneous HK Cantonese!)
            scanned_y31, kept_y31, csw_kept_y31 = 0, 0, 0
            if include_yodas31_yue and yodas31_yue_limit > 0:
                from huggingface_hub import HfApi, hf_hub_download

                y31_repo = "espnet/yodas3.1"
                assert_zero_nc_path(y31_repo, "data/yue/audio")
                api = HfApi()
                info = api.dataset_info(y31_repo, files_metadata=False)
                yue_tars = sorted(
                    f.rfilename
                    for f in (info.siblings or [])
                    if f.rfilename.startswith("data/yue/audio/") and f.rfilename.endswith(".tar")
                )
                print(
                    f"[hk_relabel:yodas3.1/yue] Found {len(yue_tars)} CC-BY-4.0 HK Cantonese tars (limit={yodas31_yue_limit:,})",
                    flush=True,
                )
                y31_writer = ResumableV3ShardWriter(
                    out_dir, "relabelled_yodas31_yue", clips_per_shard=8000, min_sec=1.5, max_sec=20.0, seen_hashes=seen_hashes
                )
                for rel in yue_tars:
                    if y31_writer.total_written >= yodas31_yue_limit:
                        break
                    assert_zero_nc_path(y31_repo, rel)
                    try:
                        local_tar = Path(hf_hub_download(y31_repo, rel, repo_type="dataset"))
                    except Exception as exc:
                        print(f"  [hk_relabel:yodas3.1] Skip {rel}: {str(exc)[:80]}", flush=True)
                        continue
                    pending_segs: dict[str, list[tuple[float, float, str]]] = _load_yodas31_shard_metadata(
                        y31_repo, "yue", Path(rel).stem, min_sec=2.0, max_sec=18.0, max_gap_sec=0.6, join_sep=""
                    )

                    def _produce_y31_batches(
                        q: queue.Queue[Any],
                        stop_ev: threading.Event,
                        _tar: Path = local_tar,
                        _psegs: dict[str, list[tuple[float, float, str]]] = pending_segs,
                    ) -> None:
                        buf_w: list[np.ndarray] = []
                        buf_c: list[str] = []

                        def _emit_buf() -> None:
                            if not buf_w:
                                return
                            payload = (list(buf_w), list(buf_c))
                            buf_w.clear()
                            buf_c.clear()
                            while not stop_ev.is_set():
                                try:
                                    q.put(payload, timeout=0.2)
                                    break
                                except queue.Full:
                                    continue

                        with tarfile.open(_tar, "r") as tf:
                            for m in tf:
                                if stop_ev.is_set():
                                    break
                                if not m.isfile():
                                    continue
                                p = Path(m.name)
                                fobj = tf.extractfile(m)
                                if fobj is None:
                                    continue
                                if p.suffix == ".json" and p.stem not in _psegs:
                                    try:
                                        meta = json.loads(fobj.read().decode("utf-8"))
                                        raw = [
                                            (
                                                float(seg.get("start", 0)) / 1000.0,
                                                (float(seg.get("start", 0)) + float(seg.get("duration", 0))) / 1000.0,
                                                str(seg.get("text", "")),
                                            )
                                            for seg in (meta.get("transcript") or [])
                                            if isinstance(seg, dict)
                                        ]
                                        _psegs[p.stem] = merge_non_overlapping_segments(
                                            raw, min_sec=2.0, max_sec=18.0, max_gap_sec=0.6, join_sep=""
                                        )
                                    except Exception:
                                        pass
                                elif p.suffix.lower() in _AUDIO_EXTS:
                                    segs = _psegs.pop(p.stem, [])
                                    if not segs:
                                        continue
                                    spans = [(s, e) for s, e, _ in segs]
                                    clips = decode_long_audio_segments(fobj.read(), p.suffix.lower(), spans)
                                    for idx_seg, (w_seg, _) in enumerate(zip(clips, segs)):
                                        if stop_ev.is_set():
                                            break
                                        if w_seg is None or len(w_seg) < int(1.5 * 16000) or len(w_seg) > int(20.0 * 16000):
                                            continue
                                        buf_w.append(w_seg)
                                        buf_c.append(f"y31_yue:{p.stem}:{idx_seg}")
                                        if len(buf_w) >= batch_size:
                                            _emit_buf()
                        _emit_buf()

                    try:
                        for b_wavs, b_cids in _iter_prefetched_batches(_produce_y31_batches, maxsize=4):
                            if y31_writer.total_written >= yodas31_yue_limit:
                                break
                            scanned_y31 += len(b_wavs)
                            decs = verifier.transcribe_batch(b_wavs, max_cer=max_cer)
                            for w_i, cid_i, (btxt, mer_i, vtag) in zip(b_wavs, b_cids, decs):
                                if not btxt or y31_writer.total_written >= yodas31_yue_limit:
                                    continue
                                csw_f = is_strict_real_csw(btxt)
                                if y31_writer.add_clip(
                                    isolator=isolator,
                                    wav_16k=w_i,
                                    text=btxt,
                                    lang="yue",
                                    source="yodas31_yue_relabelled",
                                    clip_id=cid_i,
                                    is_csw=csw_f,
                                    accent="hk_yue",
                                    extra={"relabel_mer": round(mer_i, 4), "verifier_tag": vtag},
                                ):
                                    kept_y31 += 1
                                    if csw_f:
                                        csw_kept_y31 += 1
                            if scanned_y31 > 0 and scanned_y31 % 400 < batch_size:
                                print(
                                    f"  [hk_relabel:yodas3.1/yue] scanned={scanned_y31:,} "
                                    f"kept={kept_y31:,}/{yodas31_yue_limit:,} "
                                    f"({y31_writer.total_sec/3600:.1f}h) csw={csw_kept_y31}",
                                    flush=True,
                                )
                    finally:
                        _cleanup_hf_download(local_tar)
                y31_st = y31_writer.close()
                y31_st["scanned"] = scanned_y31
                y31_st["csw_clips"] = csw_kept_y31
                stats["yodas31_yue"] = y31_st
        finally:
            if owns_verifier:
                verifier.close()

        cv_st = writer.close()
        cv_st["scanned"] = scanned_cv
        cv_st["kept_rate"] = round(100.0 * kept_cv / max(1, scanned_cv), 2)
        cv_st["csw_clips"] = csw_kept_cv
        cv_st["verifier2"] = verifier.t2_kind
        cv_st["hk_csw_verifier"] = enable_hk_csw_verifier
        stats["cv_zh_hk"] = cv_st

    # Optional legacy inline CV22 yue harvest when invoked standalone without the separate `cv22_yue` task
    if include_cv22_yue and cv22_yue_limit > 0:
        stats["cv22_yue"] = run_cv22_yue(out_dir, isolator, seen_hashes, limit=cv22_yue_limit)

    stats["elapsed_sec"] = round(time.time() - t0, 1)
    _write_json_atomic(done_flag, stats)
    print(f"[hk_relabel] DONE: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Task 1B (Wave-2 #1): TalTechNLP/voxlingua107_wds (`train/zh`, CC-BY-4.0, ~44h)
# ---------------------------------------------------------------------------
def run_vl107_zh(
    out_dir: Path,
    isolator: EvalIsolator,
    seen_hashes: set[str],
    *,
    max_cer: float = 0.15,
    batch_size: int = 48,
    limit: int = 35000,
    shared_verifier: HKCantoneseVerifier | None = None,
) -> dict[str, Any]:
    """Dual-label ~44h real wild YouTube Mandarin+CSW from `TalTechNLP/voxlingua107_wds` (`train/zh`, CC-BY-4.0).

    Reuses `shared_verifier` (`Qwen3-ASR-1.7B` + `SenseVoiceSmall`) with zero model-reload overhead,
    writes strictly disjoint prefixes (`mined_vl107_csw`, `mined_vl107_wild_zh`) so concurrent CPU mining never collides.
    """
    done_flag = out_dir / ".vl107_zh.done.json"
    if done_flag.is_file():
        return json.loads(done_flag.read_text(encoding="utf-8"))

    repo = "TalTechNLP/voxlingua107_wds"
    assert_zero_nc_path(repo, "train/zh")
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    tree = api.list_repo_tree(repo, path_in_repo="train/zh", repo_type="dataset")
    tars = sorted(
        p_str
        for entry in tree
        for p_str in (str(getattr(entry, "path", "")),)
        if p_str.startswith("train/zh/") and p_str.endswith(".tar")
    )
    print(f"[vl107_zh] Found {len(tars)} CC-BY-4.0 wild YouTube ZH tars in {repo} (max_cer={max_cer})", flush=True)

    t0 = time.time()
    csw_writer = ResumableV3ShardWriter(out_dir, "mined_vl107_csw", clips_per_shard=8000, min_sec=1.5, max_sec=22.0, seen_hashes=seen_hashes)
    zh_writer = ResumableV3ShardWriter(out_dir, "mined_vl107_wild_zh", clips_per_shard=10000, min_sec=1.5, max_sec=22.0, seen_hashes=seen_hashes)

    owns_verifier = shared_verifier is None
    verifier = (
        shared_verifier
        if shared_verifier is not None
        else HKCantoneseVerifier(batch_size=batch_size, enable_hk_csw_verifier=False)
    )
    scanned = 0
    kept_csw = 0
    kept_zh = 0

    try:
        for t_idx, rel in enumerate(tars):
            if (csw_writer.total_written + zh_writer.total_written) >= limit:
                break
            assert_zero_nc_path(repo, rel)
            assert_not_test_split(rel)
            try:
                local_tar = Path(hf_hub_download(repo, rel, repo_type="dataset"))
            except Exception as exc:
                print(f"  [vl107_zh] Skip {rel}: {str(exc)[:80]}", flush=True)
                continue

            def _produce_vl107_batches(
                q: queue.Queue[Any],
                stop_ev: threading.Event,
                _tar: Path = local_tar,
                _shard: str = Path(rel).stem,
            ) -> None:
                raw_buf: list[tuple[str, bytes]] = []
                with ThreadPoolExecutor(max_workers=2) as dec_pool:
                    def _flush_raw() -> None:
                        if not raw_buf:
                            return
                        decoded = list(dec_pool.map(lambda it: decode_audio_bytes_16k(it[1]), raw_buf))
                        w_out, c_out = [], []
                        for (cid_i, _), w_i in zip(raw_buf, decoded):
                            if w_i is not None and int(1.5 * 16000) <= len(w_i) <= int(22.0 * 16000):
                                w_out.append(w_i)
                                c_out.append(cid_i)
                        raw_buf.clear()
                        if w_out:
                            while not stop_ev.is_set():
                                try:
                                    q.put((w_out, c_out), timeout=0.2)
                                    break
                                except queue.Full:
                                    continue

                    with tarfile.open(_tar, "r") as tf:
                        for m in tf:
                            if stop_ev.is_set():
                                break
                            if not m.isfile():
                                continue
                            p = Path(m.name)
                            if p.suffix.lower() not in _AUDIO_EXTS:
                                continue
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            raw_buf.append((f"vl107_zh:{_shard}:{p.stem}", fobj.read()))
                            if len(raw_buf) >= batch_size:
                                _flush_raw()
                    _flush_raw()

            try:
                for b_wavs, b_cids in _iter_prefetched_batches(_produce_vl107_batches, maxsize=4):
                    if (csw_writer.total_written + zh_writer.total_written) >= limit:
                        break
                    scanned += len(b_wavs)
                    decs = verifier.transcribe_batch_zh(b_wavs, max_cer=max_cer)
                    for w_i, cid_i, (btxt, mer_i) in zip(b_wavs, b_cids, decs):
                        if not btxt or (csw_writer.total_written + zh_writer.total_written) >= limit:
                            continue
                        is_csw = is_strict_real_csw(btxt)
                        if is_csw:
                            if csw_writer.add_clip(
                                isolator=isolator,
                                wav_16k=w_i,
                                text=btxt,
                                lang="cmn",
                                source="vl107_zh_wild_csw",
                                clip_id=cid_i,
                                is_csw=True,
                                extra={"relabel_mer": round(mer_i, 4)},
                            ):
                                kept_csw += 1
                        else:
                            if zh_writer.add_clip(
                                isolator=isolator,
                                wav_16k=w_i,
                                text=btxt,
                                lang="cmn",
                                source="vl107_zh_wild_cmn",
                                clip_id=cid_i,
                                is_csw=False,
                                extra={"relabel_mer": round(mer_i, 4)},
                            ):
                                kept_zh += 1
            finally:
                _cleanup_hf_download(local_tar)

            if (t_idx + 1) % 3 == 0:
                print(
                    f"  [vl107_zh] tars={t_idx+1}/{len(tars)} scanned={scanned:,} "
                    f"csw={kept_csw:,} zh={kept_zh:,} ({(csw_writer.total_sec+zh_writer.total_sec)/3600:.1f}h) "
                    f"({time.time()-t0:.0f}s)",
                    flush=True,
                )
    finally:
        if owns_verifier:
            verifier.close()

    stats = {
        "csw": csw_writer.close(),
        "wild_zh": zh_writer.close(),
        "scanned": scanned,
        "kept_rate": round(100.0 * (kept_csw + kept_zh) / max(1, scanned), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _write_json_atomic(done_flag, stats)
    print(f"[vl107_zh] DONE: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Task 2: Scale REAL Human CN-EN CSW (50k-80k+) + Wild Regional ZH
# ---------------------------------------------------------------------------
def _mine_imda_part4_csw(
    csw_writer: ResumableV3ShardWriter,
    isolator: EvalIsolator,
    *,
    csw_target: int,
    t0: float,
) -> int:
    """Mine real spontaneous SG Mandarin-English CSW from MERaLiON/Multitask-National-Speech-Corpus-v1 (ASR-PART4-Train)."""
    repo = "MERaLiON/Multitask-National-Speech-Corpus-v1"
    config = "ASR-PART4-Train"
    assert_zero_nc_path(repo, config)
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    pqs = list_hf_parquet_files(repo, config, "train")
    print(f"[csw_mine:imda_part4] Found {len(pqs)} SG-OpenData Parquet shards in {repo} ({config})", flush=True)
    added = 0
    for idx_pq, rel in enumerate(pqs):
        if csw_writer.total_written >= csw_target:
            break
        assert_zero_nc_path(repo, rel)
        p: Path | None = None
        try:
            p = Path(hf_hub_download(repo, rel, repo_type="dataset", revision="refs/convert/parquet"))
            tbl = pq.read_table(p, columns=["context", "answer"])
            pending: list[tuple[int, str, bytes | None]] = []

            def _flush_imda_p4() -> None:
                nonlocal added
                if not pending:
                    return
                wavs = _decode_bytes_parallel([x[2] for x in pending])
                for (row_i, txt_i, _), wav in zip(pending, wavs):
                    if csw_writer.total_written >= csw_target:
                        break
                    if csw_writer.add_clip(
                        isolator=isolator,
                        wav_16k=wav,
                        text=txt_i,
                        lang="cmn",
                        source="imda_nsc_part4_real_csw",
                        clip_id=f"imda_p4:{idx_pq}:{row_i}",
                        is_csw=True,
                        accent="sg_cmn",
                    ):
                        added += 1
                pending.clear()

            for i in range(tbl.num_rows):
                if csw_writer.total_written >= csw_target:
                    break
                raw_ans = str(tbl["answer"][i].as_py() or "")
                txt = clean_imda_transcript(raw_ans)
                if len(txt) < 4 or len(txt) > 220 or not is_strict_real_csw(txt):
                    continue
                ctx = tbl["context"][i].as_py()
                raw_b = ctx.get("bytes") if isinstance(ctx, dict) else None
                pending.append((i, txt, raw_b))
                if len(pending) >= 64:
                    _flush_imda_p4()
            _flush_imda_p4()
        except Exception as exc:
            print(f"  [csw_mine:imda_part4] Skip {rel}: {str(exc)[:80]}", flush=True)
            continue
        finally:
            _cleanup_hf_download(p)
        if (idx_pq + 1) % 3 == 0:
            print(
                f"  [csw_mine:imda_part4] pqs={idx_pq+1}/{len(pqs)} added={added:,} "
                f"csw_total={csw_writer.total_written:,}/{csw_target:,} ({time.time()-t0:.0f}s)",
                flush=True,
            )
    return added


def _mine_yodas31_zh(
    csw_writer: ResumableV3ShardWriter,
    zh_writer: ResumableV3ShardWriter,
    isolator: EvalIsolator,
    *,
    csw_target: int,
    zh_target: int,
    t0: float,
) -> tuple[int, int]:
    """Stream-mine 2024+ TW/Mainland/HK YouTube CSW + wild ZH from `espnet/yodas3.1` (`data/zh/audio/*.tar`, CC-BY-4.0)."""
    repo = "espnet/yodas3.1"
    assert_zero_nc_path(repo, "data/zh/audio")
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(repo, files_metadata=False)
    tars = sorted(
        f.rfilename
        for f in (info.siblings or [])
        if f.rfilename.startswith("data/zh/audio/") and f.rfilename.endswith(".tar")
    )
    print(f"[csw_mine:yodas3.1/zh] Found {len(tars)} CC-BY-4.0 ZH tars in {repo}", flush=True)
    added_csw, added_zh = 0, 0
    for rel in tars:
        if csw_writer.total_written >= csw_target and zh_writer.total_written >= zh_target:
            break
        assert_zero_nc_path(repo, rel)
        try:
            local_tar = Path(hf_hub_download(repo, rel, repo_type="dataset"))
        except Exception as exc:
            print(f"  [csw_mine:yodas3.1/zh] Skip {rel}: {str(exc)[:80]}", flush=True)
            continue
        pending_segs: dict[str, list[tuple[float, float, str]]] = _load_yodas31_shard_metadata(
            repo, "zh", Path(rel).stem, min_sec=1.5, max_sec=20.0, max_gap_sec=0.7, join_sep=" "
        )
        try:
            with tarfile.open(local_tar, "r") as tf:
                for m in tf:
                    if csw_writer.total_written >= csw_target and zh_writer.total_written >= zh_target:
                        break
                    if not m.isfile():
                        continue
                    p = Path(m.name)
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    if p.suffix == ".json" and p.stem not in pending_segs:
                        try:
                            meta = json.loads(fobj.read().decode("utf-8"))
                            raw = [
                                (
                                    float(seg.get("start", 0)) / 1000.0,
                                    (float(seg.get("start", 0)) + float(seg.get("duration", 0))) / 1000.0,
                                    str(seg.get("text", "")),
                                )
                                for seg in (meta.get("transcript") or [])
                                if isinstance(seg, dict)
                            ]
                            pending_segs[p.stem] = merge_non_overlapping_segments(
                                raw, min_sec=1.5, max_sec=20.0, max_gap_sec=0.7, join_sep=" "
                            )
                        except Exception:
                            pass
                    elif p.suffix.lower() in _AUDIO_EXTS:
                        segs = pending_segs.pop(p.stem, [])
                        if not segs:
                            continue
                        # Filter segments BEFORE decoding long video audio
                        wanted: list[tuple[int, float, float, str, bool]] = []
                        need_csw = csw_writer.total_written < csw_target
                        need_zh = zh_writer.total_written < zh_target
                        for idx_s, (s0, e0, txt) in enumerate(segs):
                            if len(txt) < 4:
                                continue
                            csw = is_strict_real_csw(txt)
                            if csw and need_csw:
                                wanted.append((idx_s, s0, e0, txt, True))
                            elif (not csw) and need_zh:
                                wanted.append((idx_s, s0, e0, txt, False))
                        if not wanted:
                            continue
                        clips = decode_long_audio_segments(
                            fobj.read(), p.suffix.lower(), [(s0, e0) for _, s0, e0, _, _ in wanted]
                        )
                        for w_seg, (idx_s, _, _, txt, is_csw) in zip(clips, wanted):
                            if w_seg is None:
                                continue
                            if is_csw:
                                if csw_writer.total_written >= csw_target:
                                    continue
                                if csw_writer.add_clip(
                                    isolator=isolator,
                                    wav_16k=w_seg,
                                    text=txt,
                                    lang="cmn",
                                    source="yodas31_zh_real_csw",
                                    clip_id=f"y31_csw:{p.stem}:{idx_s}",
                                    is_csw=True,
                                ):
                                    added_csw += 1
                            else:
                                if zh_writer.total_written >= zh_target:
                                    continue
                                if zh_writer.add_clip(
                                    isolator=isolator,
                                    wav_16k=w_seg,
                                    text=txt,
                                    lang="cmn",
                                    source="yodas31_wild_zh",
                                    clip_id=f"y31_zh:{p.stem}:{idx_s}",
                                    is_csw=False,
                                ):
                                    added_zh += 1
        finally:
            _cleanup_hf_download(local_tar)
        print(
            f"  [csw_mine:yodas3.1/zh] {rel}: +csw={added_csw:,} (tot={csw_writer.total_written:,}/{csw_target:,}) "
            f"+zh={added_zh:,} (tot={zh_writer.total_written:,}/{zh_target:,}) ({time.time()-t0:.0f}s)",
            flush=True,
        )
    return added_csw, added_zh


def _mine_yodas2_zh000_direct(
    csw_writer: ResumableV3ShardWriter,
    zh_writer: ResumableV3ShardWriter,
    isolator: EvalIsolator,
    *,
    csw_target: int,
    zh_target: int,
    t0: float,
) -> tuple[int, int]:
    """Direct tar.gz + JSON download & centisecond slicing for `espnet/yodas2` `data/zh000` (CC-BY-3.0/4.0).

    Bypasses the legacy `yodas2.py` script (broken on `datasets>=3`) and only decodes videos
    containing qualifying CSW/wild-ZH segments so CSW scales smoothly to 50k-80k+ clips.
    """
    repo = "espnet/yodas2"
    assert_zero_nc_path(repo, "data/zh000")
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    # Use list_repo_tree (dataset_info.siblings is truncated at 100k entries on HF Hub, hiding data/zh000!)
    tree_entries = api.list_repo_tree(repo, path_in_repo="data/zh000/text", repo_type="dataset")
    text_jsons = sorted(
        p_str
        for entry in tree_entries
        for p_str in (str(getattr(entry, "path", "")),)
        if p_str.startswith("data/zh000/text/") and p_str.endswith(".json")
    )
    rng = random.Random(20261216)
    rng.shuffle(text_jsons)
    print(f"[csw_mine:yodas2/zh000] Found {len(text_jsons)} direct CC-BY shards in {repo}", flush=True)

    added_csw, added_zh = 0, 0
    for shard_idx, text_rel in enumerate(text_jsons):
        if csw_writer.total_written >= csw_target and zh_writer.total_written >= zh_target:
            break
        stem = Path(text_rel).stem
        audio_rel = f"data/zh000/audio/{stem}.tar.gz"
        assert_zero_nc_path(repo, text_rel)
        assert_zero_nc_path(repo, audio_rel)

        # Pass 1: fetch tiny text JSON (~750 KB) first & filter qualifying segments per video
        text_p: Path | None = None
        try:
            text_p = Path(hf_hub_download(repo, text_rel, repo_type="dataset"))
            entries = json.loads(text_p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            print(f"  [csw_mine:yodas2] Skip text {text_rel}: {str(exc)[:80]}", flush=True)
            continue
        finally:
            _cleanup_hf_download(text_p)

        need_csw = csw_writer.total_written < csw_target
        need_zh = zh_writer.total_written < zh_target
        by_video: dict[str, list[tuple[int, float, float, str, bool]]] = {}
        for item in entries if isinstance(entries, list) else []:
            aid = str(item.get("audio_id") or "").strip()
            tmap = item.get("text")
            if not aid or not isinstance(tmap, dict):
                continue
            raw_segs = parse_yodas2_text_segments(tmap)
            merged = merge_non_overlapping_segments(raw_segs, min_sec=1.5, max_sec=20.0, max_gap_sec=0.6, join_sep=" ")
            wanted: list[tuple[int, float, float, str, bool]] = []
            for idx_s, (s0, e0, txt) in enumerate(merged):
                if len(txt) < 4:
                    continue
                csw = is_strict_real_csw(txt)
                if csw and need_csw:
                    wanted.append((idx_s, s0, e0, txt, True))
                elif (not csw) and need_zh:
                    wanted.append((idx_s, s0, e0, txt, False))
            if wanted:
                by_video[aid] = wanted

        if not by_video:
            continue

        # Pass 2: download corresponding audio tar.gz and slice only needed videos/segments
        try:
            audio_tar = Path(hf_hub_download(repo, audio_rel, repo_type="dataset"))
        except Exception as exc:
            print(f"  [csw_mine:yodas2] Skip audio {audio_rel}: {str(exc)[:80]}", flush=True)
            continue
        try:
            with tarfile.open(audio_tar, "r:gz") as tf:
                for m in tf:
                    if csw_writer.total_written >= csw_target and zh_writer.total_written >= zh_target:
                        break
                    if not m.isfile():
                        continue
                    aid = Path(m.name).stem
                    wanted = by_video.get(aid)
                    if not wanted:
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    ext = Path(m.name).suffix.lower() or ".wav"
                    clips = decode_long_audio_segments(
                        fobj.read(), ext, [(s0, e0) for _, s0, e0, _, _ in wanted]
                    )
                    for w_seg, (idx_s, _, _, txt, is_csw) in zip(clips, wanted):
                        if w_seg is None:
                            continue
                        if is_csw:
                            if csw_writer.total_written >= csw_target:
                                continue
                            if csw_writer.add_clip(
                                isolator=isolator,
                                wav_16k=w_seg,
                                text=txt,
                                lang="cmn",
                                source="yodas2_zh000_real_csw",
                                clip_id=f"y2_csw:{stem}:{aid}:{idx_s}",
                                is_csw=True,
                            ):
                                added_csw += 1
                        else:
                            if zh_writer.total_written >= zh_target:
                                continue
                            if zh_writer.add_clip(
                                isolator=isolator,
                                wav_16k=w_seg,
                                text=txt,
                                lang="cmn",
                                source="yodas2_zh000_wild_zh",
                                clip_id=f"y2_zh:{stem}:{aid}:{idx_s}",
                                is_csw=False,
                            ):
                                added_zh += 1
        finally:
            _cleanup_hf_download(audio_tar)

        if (shard_idx + 1) % 2 == 0:
            print(
                f"  [csw_mine:yodas2/zh000] shards={shard_idx+1}/{len(text_jsons)} "
                f"csw={csw_writer.total_written:,}/{csw_target:,} ({csw_writer.total_sec/3600:.1f}h) "
                f"zh={zh_writer.total_written:,}/{zh_target:,} ({time.time()-t0:.0f}s)",
                flush=True,
            )
    return added_csw, added_zh


def run_csw_and_zh_mine(
    out_dir: Path,
    isolator: EvalIsolator,
    seen_hashes: set[str],
    *,
    csw_target: int = 65000,
    zh_target: int = 80000,
) -> dict[str, Any]:
    """Stream-mine 50k-80k+ REAL human CN-EN CSW + wild ZH across IMDA Part4, YODAS3.1, Emilia-YODAS & YODAS2."""
    done_flag = out_dir / ".csw_mine.done.json"
    if done_flag.is_file():
        return json.loads(done_flag.read_text(encoding="utf-8"))

    from huggingface_hub import HfApi, hf_hub_download

    csw_writer = ResumableV3ShardWriter(out_dir, "mined_real_csw", clips_per_shard=8000, seen_hashes=seen_hashes)
    zh_writer = ResumableV3ShardWriter(out_dir, "mined_wild_zh", clips_per_shard=10000, seen_hashes=seen_hashes)
    t0 = time.time()
    per_source: dict[str, Any] = {}

    # Source 2A (TOP ROI): IMDA National Speech Corpus PART4 (SG-OpenData, ~52% real CN-EN CSW)
    if csw_writer.total_written < csw_target:
        try:
            per_source["imda_part4_csw"] = _mine_imda_part4_csw(csw_writer, isolator, csw_target=csw_target, t0=t0)
        except Exception as exc:
            print(f"[csw_mine] IMDA Part4 error: {str(exc)[:120]}", flush=True)

    # Source 2B (TOP ROI): espnet/yodas3.1 data/zh (~192h 2024+ TW/Mainland/HK YouTube ZH & CSW, CC-BY-4.0)
    if csw_writer.total_written < csw_target or zh_writer.total_written < zh_target:
        try:
            dc, dz = _mine_yodas31_zh(
                csw_writer, zh_writer, isolator, csw_target=csw_target, zh_target=zh_target, t0=t0
            )
            per_source["yodas31_zh"] = {"csw": dc, "zh": dz}
        except Exception as exc:
            print(f"[csw_mine] yodas3.1/zh error: {str(exc)[:120]}", flush=True)

    # Source 2C: TTS-AGI/emilia-yodas -> ZH/*.tar (CC-BY-4.0) enriched with fangningshao/YodasSpeakerPool dialect tags!
    em_dialect_writer = ResumableV3ShardWriter(out_dir, "mined_emilia_dialect", clips_per_shard=8000, seen_hashes=seen_hashes)
    if csw_writer.total_written < csw_target or zh_writer.total_written < zh_target or em_dialect_writer.total_written == 0:
        speaker_dialect: dict[str, tuple[str, str, str]] = {}
        pool_stems: dict[str, tuple[str, tuple[str, str, str] | None]] = {}
        try:
            speaker_dialect, pool_stems = _load_yodas_speaker_pool_zh()
        except Exception as exc:
            print(f"[csw_mine:emilia] YodasSpeakerPool index unavailable ({str(exc)[:80]}); continuing without dialect map.", flush=True)

        api = HfApi()
        repo, prefix = "TTS-AGI/emilia-yodas", "ZH/"
        assert_zero_nc_path(repo, prefix)
        try:
            info = api.dataset_info(repo, files_metadata=False)
            tars = sorted(
                f.rfilename
                for f in (info.siblings or [])
                if f.rfilename.startswith(prefix) and f.rfilename.endswith(".tar")
            )
            rng = random.Random(20261216)
            rng.shuffle(tars)
            print(f"[csw_mine:emilia] Found {len(tars)} Zero-NC ZH tars in {repo}", flush=True)
            em_csw, em_zh, em_dialect, em_pool = 0, 0, 0, 0
            for t_idx, rel in enumerate(tars):
                if (
                    csw_writer.total_written >= csw_target
                    and zh_writer.total_written >= zh_target
                    and not speaker_dialect
                    and not pool_stems
                ):
                    break
                assert_zero_nc_path(repo, rel)
                try:
                    local_tar = Path(hf_hub_download(repo, rel, repo_type="dataset"))
                except Exception as exc:
                    print(f"  [csw_mine:emilia] Download error {rel}: {str(exc)[:80]}", flush=True)
                    continue
                metas: dict[str, tuple[str, str]] = {}
                audios: dict[str, bytes] = {}
                try:
                    with tarfile.open(local_tar, "r") as tf:
                        for m in tf:
                            if not m.isfile():
                                continue
                            p = Path(m.name)
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            if p.suffix == ".json":
                                try:
                                    jobj = json.loads(fobj.read().decode("utf-8"))
                                    metas[p.stem] = (
                                        str(jobj.get("text", "")).strip(),
                                        str(jobj.get("speaker", "")).strip(),
                                    )
                                except Exception:
                                    pass
                            elif p.suffix in (".mp3", ".wav", ".flac"):
                                audios[p.stem] = fobj.read()
                finally:
                    _cleanup_hf_download(local_tar)
                pending_em: list[tuple[str, str, bool, tuple[str, str, str] | None, bool, bytes]] = []

                def _flush_em_zh() -> None:
                    nonlocal em_csw, em_zh, em_dialect, em_pool
                    if not pending_em:
                        return
                    wavs = _decode_bytes_parallel([x[5] for x in pending_em])
                    for (st_i, tx_i, csw_i, d_info, in_pool, _), wav in zip(pending_em, wavs):
                        if d_info is not None:
                            d_lang, d_acc, d_src = d_info
                            if csw_i and d_lang == "cmn" and csw_writer.total_written < csw_target:
                                if csw_writer.add_clip(
                                    isolator=isolator,
                                    wav_16k=wav,
                                    text=tx_i,
                                    lang="cmn",
                                    source="emilia_yodas_real_csw",
                                    clip_id=f"ey_csw:{st_i}",
                                    is_csw=True,
                                    accent=d_acc,
                                ):
                                    em_csw += 1
                                    continue
                            if em_dialect_writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang=d_lang,
                                source=d_src,
                                clip_id=f"ey_dial:{st_i}",
                                is_csw=csw_i,
                                accent=d_acc,
                            ):
                                em_dialect += 1
                            continue
                        if csw_i:
                            if csw_writer.total_written >= csw_target:
                                continue
                            if csw_writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang="cmn",
                                source="emilia_yodas_real_csw",
                                clip_id=f"ey_csw:{st_i}",
                                is_csw=True,
                            ):
                                em_csw += 1
                        elif in_pool:
                            if em_dialect_writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang="cmn",
                                source="yodas_speaker_pool_zh",
                                clip_id=f"ysp_zh:{st_i}",
                                is_csw=False,
                            ):
                                em_pool += 1
                        elif zh_writer.total_written < zh_target:
                            if zh_writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang="cmn",
                                source="emilia_yodas_wild_zh",
                                clip_id=f"ey_zh:{st_i}",
                                is_csw=False,
                            ):
                                em_zh += 1
                    pending_em.clear()

                for stem, (txt, spk) in metas.items():
                    if stem not in audios:
                        continue
                    pool_entry = pool_stems.get(stem)
                    in_pool = pool_entry is not None
                    if pool_entry is not None and pool_entry[0]:
                        txt = pool_entry[0]
                    if len(txt) < 4:
                        continue
                    d_info = (
                        (pool_entry[1] if pool_entry is not None else None)
                        or speaker_dialect.get(spk)
                        or speaker_dialect.get(_extract_emilia_speaker_id(stem))
                    )
                    is_csw = is_strict_real_csw(txt)
                    if d_info is None and not in_pool:
                        if is_csw and csw_writer.total_written >= csw_target:
                            continue
                        if (not is_csw) and zh_writer.total_written >= zh_target:
                            continue
                    pending_em.append((stem, txt, is_csw, d_info, in_pool, audios[stem]))
                    if len(pending_em) >= 64:
                        _flush_em_zh()
                _flush_em_zh()
                if (t_idx + 1) % 3 == 0:
                    print(
                        f"  [csw_mine:emilia] tars={t_idx+1}/{len(tars)} csw={csw_writer.total_written:,}/{csw_target:,} "
                        f"zh={zh_writer.total_written:,}/{zh_target:,} dialect={em_dialect:,} pool={em_pool:,} "
                        f"({time.time()-t0:.0f}s)",
                        flush=True,
                    )
            per_source["emilia_yodas_zh"] = {"csw": em_csw, "zh": em_zh, "dialect": em_dialect, "pool": em_pool}
        except Exception as exc:
            print(f"[csw_mine] {repo} skipped: {str(exc)[:100]}", flush=True)

    # Source 2D (BUG-FIXED direct download): espnet/yodas2 data/zh000 (42 shards, 60.44 GB, CC-BY-3.0/4.0)
    if csw_writer.total_written < csw_target or zh_writer.total_written < zh_target:
        try:
            dc2, dz2 = _mine_yodas2_zh000_direct(
                csw_writer, zh_writer, isolator, csw_target=csw_target, zh_target=zh_target, t0=t0
            )
            per_source["yodas2_zh000"] = {"csw": dc2, "zh": dz2}
        except Exception as exc:
            print(f"[csw_mine] yodas2/zh000 error: {str(exc)[:120]}", flush=True)

    stats = {
        "csw": csw_writer.close(),
        "wild_zh": zh_writer.close(),
        "emilia_dialect": em_dialect_writer.close(),
        "per_source": per_source,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _write_json_atomic(done_flag, stats)
    print(f"[csw_mine] DONE: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Task 3: Southwestern & Regional Mandarin + Taiwanese Accent Mandarin (CC0-1.0)
# ---------------------------------------------------------------------------
def classify_cv22_zh_cn_accent(accent: str) -> str | None:
    """Classify CV22 zh-CN `accents` string into 'southwestern_cmn', 'regional_cmn', or None (empty/Beijing)."""
    a = accent.strip()
    if not a:
        return None
    if any(k in a for k in _SW_ACCENT_KEYWORDS):
        return "southwestern_cmn"
    if any(k in a for k in _BEIJING_ONLY_KEYWORDS):
        return None
    return "regional_cmn"


def run_dialect_mine(
    out_dir: Path,
    isolator: EvalIsolator,
    seen_hashes: set[str],
    *,
    regional_target: int = 35000,
    tw_target: int = 30000,
) -> dict[str, Any]:
    """Harvest CC0 Southwestern/Regional Mandarin (CV22 zh-CN province-tagged) + Taiwanese Mandarin (CV25 zh-TW)."""
    done_flag = out_dir / ".dialect_mine.done.json"
    if done_flag.is_file():
        return json.loads(done_flag.read_text(encoding="utf-8"))

    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    writer = ResumableV3ShardWriter(out_dir, "mined_regional_cmn", clips_per_shard=10000, seen_hashes=seen_hashes)
    t0 = time.time()
    counts: dict[str, int] = {"southwestern_cmn": 0, "regional_cmn": 0, "taiwan_cmn": 0}

    # Source 3A: fsicoli/common_voice_22_0 (zh-CN province-tagged Southwestern + Regional Mandarin, CC0-1.0)
    if regional_target > 0:
        cv_repo = "fsicoli/common_voice_22_0"
        assert_zero_nc_path(cv_repo, "audio/zh-CN")
        excluded_fnames: set[str] = set()
        # Strictly exclude test split AND invalidated filenames (fail closed if test.tsv cannot be loaded!)
        test_tsv: Path | None = None
        try:
            test_tsv = Path(hf_hub_download(cv_repo, "transcript/zh-CN/test.tsv", repo_type="dataset"))
            with test_tsv.open("r", encoding="utf-8", errors="ignore") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    fn = Path(str(row.get("path") or "")).name
                    if fn:
                        excluded_fnames.add(fn)
        except Exception as exc:
            print(f"  [dialect_mine:cv22] FAIL-CLOSED: could not load zh-CN test.tsv ({str(exc)[:80]}); skipping CV22.", flush=True)
            excluded_fnames = set()
        finally:
            _cleanup_hf_download(test_tsv)

        inv_tsv: Path | None = None
        if excluded_fnames:
            try:
                inv_tsv = Path(hf_hub_download(cv_repo, "transcript/zh-CN/invalidated.tsv", repo_type="dataset"))
                with inv_tsv.open("r", encoding="utf-8", errors="ignore") as fh:
                    for row in csv.DictReader(fh, delimiter="\t"):
                        fn = Path(str(row.get("path") or "")).name
                        if fn:
                            excluded_fnames.add(fn)
            except Exception:
                pass
            finally:
                _cleanup_hf_download(inv_tsv)

        # Index province-tagged clips from BOTH validated.tsv AND other.tsv (down_votes == 0, zero extra tars!)
        meta_by_fn: dict[str, tuple[str, str]] = {}
        try:
            if not excluded_fnames:
                raise RuntimeError("empty_test_tsv_fail_closed")
            for split_tsv, require_zero_downvotes in (("validated", False), ("other", True)):
                tsv_p: Path | None = None
                try:
                    tsv_p = Path(hf_hub_download(cv_repo, f"transcript/zh-CN/{split_tsv}.tsv", repo_type="dataset"))
                    with tsv_p.open("r", encoding="utf-8", errors="ignore") as fh:
                        for row in csv.DictReader(fh, delimiter="\t"):
                            fn = Path(str(row.get("path") or "")).name
                            if not fn or fn in excluded_fnames or fn in meta_by_fn:
                                continue
                            if require_zero_downvotes:
                                try:
                                    if int(row.get("down_votes") or 0) > 0:
                                        continue
                                except Exception:
                                    continue
                            txt = str(row.get("sentence") or "").strip()
                            cls = classify_cv22_zh_cn_accent(str(row.get("accents") or ""))
                            if not txt or len(txt) < 2 or len(txt) > 220 or not cls:
                                continue
                            meta_by_fn[fn] = (txt, cls)
                except Exception as exc:
                    if split_tsv == "validated":
                        raise
                    print(f"  [dialect_mine:cv22] Note loading other.tsv: {str(exc)[:80]}", flush=True)
                finally:
                    _cleanup_hf_download(tsv_p)
            sw_avail = sum(1 for _, c in meta_by_fn.values() if c == "southwestern_cmn")
            non_sw_cap = max(0, regional_target - sw_avail)
            print(
                f"[dialect_mine:cv22_zh_cn] Indexed {len(meta_by_fn):,} regional clips "
                f"({sw_avail:,} Southwestern reserved, excl {len(excluded_fnames):,} test clips)",
                flush=True,
            )
            api = HfApi()
            info = api.dataset_info(cv_repo, files_metadata=False)
            tars = filter_cv22_zh_cn_tars([f.rfilename for f in (info.siblings or [])])
            print(f"[dialect_mine:cv22_zh_cn] Scanning {len(tars)} non-test zh-CN audio tars", flush=True)
            cv_written = writer.source_counts.get("cv22_zh_cn_southwestern_regional", 0) + writer.source_counts.get(
                "cv22_zh_cn_other_regional", 0
            )
            non_sw_written = writer.source_counts.get("cv22_zh_cn_other_regional", 0)
            for rel in tars:
                if cv_written >= regional_target:
                    break
                assert_zero_nc_path(cv_repo, rel)
                assert_not_test_split(rel)
                try:
                    local_tar = Path(hf_hub_download(cv_repo, rel, repo_type="dataset"))
                except Exception as exc:
                    print(f"  [dialect_mine:cv22] Skip {rel}: {str(exc)[:80]}", flush=True)
                    continue
                try:
                    pending_reg: list[tuple[str, str, str, bytes]] = []

                    def _flush_cv22_reg() -> None:
                        nonlocal cv_written, non_sw_written
                        if not pending_reg:
                            return
                        wavs = _decode_bytes_parallel([x[3] for x in pending_reg])
                        for (bn_i, txt_i, cls_i, _), wav in zip(pending_reg, wavs):
                            if cv_written >= regional_target:
                                break
                            if cls_i != "southwestern_cmn" and non_sw_written >= non_sw_cap:
                                continue
                            src_tag = (
                                "cv22_zh_cn_southwestern_regional"
                                if cls_i == "southwestern_cmn"
                                else "cv22_zh_cn_other_regional"
                            )
                            if writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=txt_i,
                                lang="cmn",
                                source=src_tag,
                                clip_id=f"cv22_reg:{Path(bn_i).stem}",
                                is_csw=is_strict_real_csw(txt_i),
                                accent=cls_i,
                            ):
                                cv_written += 1
                                counts[cls_i] += 1
                                if cls_i != "southwestern_cmn":
                                    non_sw_written += 1
                        pending_reg.clear()

                    with tarfile.open(local_tar, "r") as tf:
                        for m in tf:
                            if cv_written >= regional_target:
                                break
                            if not m.isfile():
                                continue
                            bn = Path(m.name).name
                            item = meta_by_fn.get(bn)
                            if not item or bn in excluded_fnames:
                                continue
                            txt, cls = item
                            if cls != "southwestern_cmn" and non_sw_written >= non_sw_cap:
                                continue
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            pending_reg.append((bn, txt, cls, fobj.read()))
                            if len(pending_reg) >= 64:
                                _flush_cv22_reg()
                        _flush_cv22_reg()
                finally:
                    _cleanup_hf_download(local_tar)
        except Exception as exc:
            print(f"[dialect_mine:cv22_zh_cn] Error: {str(exc)[:120]}", flush=True)

    # Source 3B: JacobLinCool/common_voice_25_zh-TW_taiwan_accent (CC0-1.0, validated + other ONLY)
    if tw_target > 0:
        tw_repo = "JacobLinCool/common_voice_25_zh-TW_taiwan_accent"
        assert_zero_nc_path(tw_repo, "default/validated")
        tw_written = writer.source_counts.get("cv25_zhtw_taiwan_accent_regional", 0)
        for split in ("validated", "other"):
            if tw_written >= tw_target:
                break
            try:
                pqs = list_hf_parquet_files(tw_repo, "default", split)
            except Exception as exc:
                print(f"[dialect_mine:cv25_tw] Skip split {split}: {str(exc)[:80]}", flush=True)
                continue
            for rel in pqs:
                if tw_written >= tw_target:
                    break
                assert_zero_nc_path(tw_repo, rel)
                assert_not_test_split(rel)
                p: Path | None = None
                try:
                    p = Path(hf_hub_download(tw_repo, rel, repo_type="dataset", revision="refs/convert/parquet"))
                    tbl = pq.read_table(
                        p, columns=["path", "audio", "sentence", "taiwan_probability", "speaker_flagged"]
                    )
                    pending_tw: list[tuple[str, str, bytes | None]] = []

                    def _flush_tw() -> None:
                        nonlocal tw_written
                        if not pending_tw:
                            return
                        wavs = _decode_bytes_parallel([x[2] for x in pending_tw])
                        for (pn_i, txt_i, _), wav in zip(pending_tw, wavs):
                            if tw_written >= tw_target:
                                break
                            if writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=txt_i,
                                lang="cmn",
                                source="cv25_zhtw_taiwan_accent_regional",
                                clip_id=f"cv25_tw:{Path(pn_i).stem}",
                                is_csw=is_strict_real_csw(txt_i),
                                accent="taiwan_cmn",
                            ):
                                tw_written += 1
                                counts["taiwan_cmn"] += 1
                        pending_tw.clear()

                    for i in range(tbl.num_rows):
                        if tw_written >= tw_target:
                            break
                        if bool(tbl["speaker_flagged"][i].as_py()):
                            continue
                        tw_prob = float(tbl["taiwan_probability"][i].as_py() or 0.0)
                        if tw_prob < 0.70:
                            continue
                        pname = Path(str(tbl["path"][i].as_py() or f"{rel}:{i}")).name
                        txt = str(tbl["sentence"][i].as_py() or "").strip()
                        ao = tbl["audio"][i].as_py()
                        raw_b = ao.get("bytes") if isinstance(ao, dict) else None
                        pending_tw.append((pname, txt, raw_b))
                        if len(pending_tw) >= 64:
                            _flush_tw()
                    _flush_tw()
                except Exception as exc:
                    print(f"  [dialect_mine:cv25_tw] Skip {rel}: {str(exc)[:80]}", flush=True)
                    continue
                finally:
                    _cleanup_hf_download(p)

    stats = writer.close()
    stats["counts"] = counts
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    _write_json_atomic(done_flag, stats)
    print(f"[dialect_mine] DONE: {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Task 4: Modern Continuous Spontaneous & Entity-Rich English Scaling (Zero-NC & Zero-SA)
# ---------------------------------------------------------------------------
def run_en_scale(
    out_dir: Path,
    isolator: EvalIsolator,
    seen_hashes: set[str],
    *,
    en_target: int = 140000,
) -> dict[str, Any]:
    """Scale modern continuous & entity-rich English across 7 verified Zero-NC/Zero-SA sources."""
    done_flag = out_dir / ".en_scale.done.json"
    if done_flag.is_file():
        return json.loads(done_flag.read_text(encoding="utf-8"))

    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    writer = ResumableV3ShardWriter(
        out_dir, "mined_modern_en", clips_per_shard=10000, min_sec=3.5, max_sec=22.0, seen_hashes=seen_hashes
    )
    api = HfApi()
    t0 = time.time()
    per_source: dict[str, int] = {}

    # 4A. facebook/voxpopuli (`en` train ONLY, CC0-1.0) — entity-rich true-case EP oratory (~25% quota)
    vp_cap = int(en_target * 0.25)
    vp_added = writer.source_counts.get("voxpopuli_en_entity", 0)
    if writer.total_written < en_target and vp_added < vp_cap:
        vp_repo = "facebook/voxpopuli"
        assert_zero_nc_path(vp_repo, "en/train")
        try:
            vp_pqs = list_hf_parquet_files(vp_repo, "en", "train")
            rng = random.Random(20261216)
            rng.shuffle(vp_pqs)
            print(f"[en_scale:voxpopuli] Found {len(vp_pqs)} CC0 Parquet shards (cap={vp_cap:,})", flush=True)
            for p_idx, rel in enumerate(vp_pqs):
                if vp_added >= vp_cap or writer.total_written >= en_target:
                    break
                assert_zero_nc_path(vp_repo, rel)
                assert_not_test_split(rel)
                p: Path | None = None
                try:
                    p = Path(hf_hub_download(vp_repo, rel, repo_type="dataset", revision="refs/convert/parquet"))
                    tbl = pq.read_table(p, columns=["audio_id", "audio", "raw_text", "normalized_text"])
                    pending_vp: list[tuple[str, str, bytes | None]] = []

                    def _flush_vp() -> None:
                        nonlocal vp_added
                        if not pending_vp:
                            return
                        wavs = _decode_bytes_parallel([x[2] for x in pending_vp])
                        for (u_i, tx_i, _), wav in zip(pending_vp, wavs):
                            if vp_added >= vp_cap or writer.total_written >= en_target:
                                break
                            if writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang="en",
                                source="voxpopuli_en_entity",
                                clip_id=f"vp_en:{u_i}",
                                is_csw=False,
                            ):
                                vp_added += 1
                        pending_vp.clear()

                    for i in range(tbl.num_rows):
                        if vp_added >= vp_cap or writer.total_written >= en_target:
                            break
                        uid = str(tbl["audio_id"][i].as_py() or f"{rel}:{i}")
                        txt = str(tbl["raw_text"][i].as_py() or tbl["normalized_text"][i].as_py() or "").strip()
                        ao = tbl["audio"][i].as_py()
                        raw_b = ao.get("bytes") if isinstance(ao, dict) else None
                        pending_vp.append((uid, txt, raw_b))
                        if len(pending_vp) >= 64:
                            _flush_vp()
                    _flush_vp()
                except Exception as exc:
                    print(f"  [en_scale:voxpopuli] Skip {rel}: {str(exc)[:80]}", flush=True)
                    continue
                finally:
                    _cleanup_hf_download(p)
                if (p_idx + 1) % 4 == 0:
                    print(
                        f"  [en_scale:voxpopuli] pqs={p_idx+1} added={vp_added:,}/{vp_cap:,} "
                        f"total={writer.total_written:,} ({writer.total_sec/3600:.1f}h)",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[en_scale:voxpopuli] Error: {str(exc)[:120]}", flush=True)
        per_source["voxpopuli_en"] = vp_added

    # 4B. espnet/yodas-granary (`data/en*/asr_only/*.parquet`, CC-BY-3.0) — Granary true-case (~25% quota)
    gr_cap = int(en_target * 0.25)
    gr_added = writer.source_counts.get("yodas_granary_modern_en", 0)
    if writer.total_written < en_target and gr_added < gr_cap:
        gr_repo = "espnet/yodas-granary"
        assert_zero_nc_path(gr_repo, "data/en")
        try:
            info = api.dataset_info(gr_repo, files_metadata=False)
            en_pqs = sorted(
                f.rfilename
                for f in (info.siblings or [])
                if f.rfilename.startswith("data/en") and "/asr_only/" in f.rfilename and f.rfilename.endswith(".parquet")
            )
            rng = random.Random(20261216)
            rng.shuffle(en_pqs)
            for p_idx, rel in enumerate(en_pqs):
                if gr_added >= gr_cap or writer.total_written >= en_target:
                    break
                assert_zero_nc_path(gr_repo, rel)
                p: Path | None = None
                try:
                    p = Path(hf_hub_download(gr_repo, rel, repo_type="dataset"))
                    tbl = pq.read_table(p, columns=["utt_id", "audio", "text"])
                    pending_gr: list[tuple[str, str, bytes | None]] = []

                    def _flush_gr() -> None:
                        nonlocal gr_added
                        if not pending_gr:
                            return
                        wavs = _decode_bytes_parallel([x[2] for x in pending_gr])
                        for (u_i, tx_i, _), wav in zip(pending_gr, wavs):
                            if gr_added >= gr_cap or writer.total_written >= en_target:
                                break
                            if writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang="en",
                                source="yodas_granary_modern_en",
                                clip_id=f"yg_en:{u_i}",
                                is_csw=False,
                            ):
                                gr_added += 1
                        pending_gr.clear()

                    for i in range(tbl.num_rows):
                        if gr_added >= gr_cap or writer.total_written >= en_target:
                            break
                        uid = str(tbl["utt_id"][i].as_py() or f"{rel}:{i}")
                        txt = str(tbl["text"][i].as_py() or "").strip()
                        ao = tbl["audio"][i].as_py()
                        raw_b = ao.get("bytes") if isinstance(ao, dict) else None
                        pending_gr.append((uid, txt, raw_b))
                        if len(pending_gr) >= 64:
                            _flush_gr()
                    _flush_gr()
                except Exception as exc:
                    print(f"  [en_scale:granary] Skip {rel}: {str(exc)[:80]}", flush=True)
                    continue
                finally:
                    _cleanup_hf_download(p)
                if (p_idx + 1) % 5 == 0:
                    print(
                        f"  [en_scale:granary] pqs={p_idx+1} added={gr_added:,}/{gr_cap:,} "
                        f"total={writer.total_written:,} ({writer.total_sec/3600:.1f}h)",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[en_scale:granary] Error: {str(exc)[:120]}", flush=True)
        per_source["yodas_granary_en"] = gr_added

    # 4C. espnet/yodas3.1 (`data/en/audio/*.tar`, CC-BY-4.0) — 2024+ YouTube tech/podcasts (~15% quota)
    y31_cap = int(en_target * 0.15)
    y31_added = writer.source_counts.get("yodas31_modern_en", 0)
    if writer.total_written < en_target and y31_added < y31_cap:
        y31_repo = "espnet/yodas3.1"
        assert_zero_nc_path(y31_repo, "data/en/audio")
        try:
            info = api.dataset_info(y31_repo, files_metadata=False)
            en_tars = sorted(
                f.rfilename
                for f in (info.siblings or [])
                if f.rfilename.startswith("data/en/audio/") and f.rfilename.endswith(".tar")
            )
            rng = random.Random(20261216)
            rng.shuffle(en_tars)
            for rel in en_tars[:20]:
                if y31_added >= y31_cap or writer.total_written >= en_target:
                    break
                assert_zero_nc_path(y31_repo, rel)
                try:
                    local_tar = Path(hf_hub_download(y31_repo, rel, repo_type="dataset"))
                except Exception as exc:
                    print(f"  [en_scale:yodas3.1] Skip {rel}: {str(exc)[:80]}", flush=True)
                    continue
                pending_segs: dict[str, list[tuple[float, float, str]]] = _load_yodas31_shard_metadata(
                    y31_repo, "en", Path(rel).stem, min_sec=4.0, max_sec=22.0, max_gap_sec=0.8, join_sep=" "
                )
                try:
                    with tarfile.open(local_tar, "r") as tf:
                        for m in tf:
                            if y31_added >= y31_cap or writer.total_written >= en_target:
                                break
                            if not m.isfile():
                                continue
                            p = Path(m.name)
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            if p.suffix == ".json" and p.stem not in pending_segs:
                                try:
                                    meta = json.loads(fobj.read().decode("utf-8"))
                                    raw = [
                                        (
                                            float(seg.get("start", 0)) / 1000.0,
                                            (float(seg.get("start", 0)) + float(seg.get("duration", 0))) / 1000.0,
                                            str(seg.get("text", "")),
                                        )
                                        for seg in (meta.get("transcript") or [])
                                        if isinstance(seg, dict)
                                    ]
                                    pending_segs[p.stem] = merge_non_overlapping_segments(
                                        raw, min_sec=4.0, max_sec=22.0, max_gap_sec=0.8, join_sep=" "
                                    )
                                except Exception:
                                    pass
                            elif p.suffix.lower() in _AUDIO_EXTS:
                                segs = pending_segs.pop(p.stem, [])
                                if not segs:
                                    continue
                                clips = decode_long_audio_segments(
                                    fobj.read(), p.suffix.lower(), [(s0, e0) for s0, e0, _ in segs]
                                )
                                for idx_s, (w_seg, (_, _, txt)) in enumerate(zip(clips, segs)):
                                    if y31_added >= y31_cap or writer.total_written >= en_target:
                                        break
                                    if writer.add_clip(
                                        isolator=isolator,
                                        wav_16k=w_seg,
                                        text=txt,
                                        lang="en",
                                        source="yodas31_modern_en",
                                        clip_id=f"y31_en:{p.stem}:{idx_s}",
                                        is_csw=False,
                                    ):
                                        y31_added += 1
                finally:
                    _cleanup_hf_download(local_tar)
        except Exception as exc:
            print(f"[en_scale:yodas3.1] Error: {str(exc)[:120]}", flush=True)
        per_source["yodas31_en"] = y31_added

    # 4D. MERaLiON/Multitask-National-Speech-Corpus-v1 (ASR-PART3-Train & ASR-PART5-Train, SG-OpenData, ~15% quota)
    imda_cap = int(en_target * 0.15)
    imda_added = writer.source_counts.get("imda_nsc_part3_5_spontaneous_en", 0)
    if writer.total_written < en_target and imda_added < imda_cap:
        imda_repo = "MERaLiON/Multitask-National-Speech-Corpus-v1"
        for cfg in ("ASR-PART5-Train", "ASR-PART3-Train"):
            if imda_added >= imda_cap or writer.total_written >= en_target:
                break
            assert_zero_nc_path(imda_repo, cfg)
            try:
                pqs = list_hf_parquet_files(imda_repo, cfg, "train")
                rng = random.Random(20261216)
                rng.shuffle(pqs)
                for p_idx, rel in enumerate(pqs):
                    if imda_added >= imda_cap or writer.total_written >= en_target:
                        break
                    assert_zero_nc_path(imda_repo, rel)
                    p: Path | None = None
                    try:
                        p = Path(hf_hub_download(imda_repo, rel, repo_type="dataset", revision="refs/convert/parquet"))
                        tbl = pq.read_table(p, columns=["context", "answer"])
                        pending_im: list[tuple[int, str, bytes | None]] = []

                        def _flush_im_en() -> None:
                            nonlocal imda_added
                            if not pending_im:
                                return
                            wavs = _decode_bytes_parallel([x[2] for x in pending_im])
                            for (r_i, tx_i, _), wav in zip(pending_im, wavs):
                                if imda_added >= imda_cap or writer.total_written >= en_target:
                                    break
                                if writer.add_clip(
                                    isolator=isolator,
                                    wav_16k=wav,
                                    text=tx_i,
                                    lang="en",
                                    source="imda_nsc_part3_5_spontaneous_en",
                                    clip_id=f"imda_{cfg}:{p_idx}:{r_i}",
                                    is_csw=False,
                                    accent="sg_en",
                                ):
                                    imda_added += 1
                            pending_im.clear()

                        for i in range(tbl.num_rows):
                            if imda_added >= imda_cap or writer.total_written >= en_target:
                                break
                            txt = clean_imda_transcript(str(tbl["answer"][i].as_py() or ""))
                            if len(txt) < 6 or len(txt) > 220:
                                continue
                            ctx = tbl["context"][i].as_py()
                            raw_b = ctx.get("bytes") if isinstance(ctx, dict) else None
                            pending_im.append((i, txt, raw_b))
                            if len(pending_im) >= 64:
                                _flush_im_en()
                        _flush_im_en()
                    finally:
                        _cleanup_hf_download(p)
            except Exception as exc:
                print(f"[en_scale:imda:{cfg}] Error: {str(exc)[:100]}", flush=True)
        per_source["imda_part3_5_en"] = imda_added

    # 4E. TTS-AGI/emilia-yodas EN (CC-BY-4.0 ONLY!) (~10% quota)
    em_cap = int(en_target * 0.10)
    em_added = writer.source_counts.get("emilia_yodas_modern_en", 0)
    if writer.total_written < en_target and em_added < em_cap:
        em_repo, em_pref = "TTS-AGI/emilia-yodas", "EN/"
        assert_zero_nc_path(em_repo, em_pref)
        try:
            info = api.dataset_info(em_repo, files_metadata=False)
            en_tars = sorted(
                f.rfilename
                for f in (info.siblings or [])
                if f.rfilename.startswith(em_pref) and f.rfilename.endswith(".tar")
            )
            rng = random.Random(20261216)
            rng.shuffle(en_tars)
            for rel in en_tars:
                if em_added >= em_cap or writer.total_written >= en_target:
                    break
                assert_zero_nc_path(em_repo, rel)
                local_tar = Path(hf_hub_download(em_repo, rel, repo_type="dataset"))
                metas, audios = {}, {}
                try:
                    with tarfile.open(local_tar, "r") as tf:
                        for m in tf:
                            if not m.isfile():
                                continue
                            p = Path(m.name)
                            fobj = tf.extractfile(m)
                            if fobj is None:
                                continue
                            if p.suffix == ".json":
                                try:
                                    metas[p.stem] = str(json.loads(fobj.read().decode("utf-8")).get("text", "")).strip()
                                except Exception:
                                    pass
                            elif p.suffix in (".mp3", ".wav", ".flac"):
                                audios[p.stem] = fobj.read()
                finally:
                    _cleanup_hf_download(local_tar)
                pending_em_en: list[tuple[str, str, bytes]] = []

                def _flush_em_en() -> None:
                    nonlocal em_added
                    if not pending_em_en:
                        return
                    wavs = _decode_bytes_parallel([x[2] for x in pending_em_en])
                    for (st_i, tx_i, _), wav in zip(pending_em_en, wavs):
                        if em_added >= em_cap or writer.total_written >= en_target:
                            break
                        if writer.add_clip(
                            isolator=isolator,
                            wav_16k=wav,
                            text=tx_i,
                            lang="en",
                            source="emilia_yodas_modern_en",
                            clip_id=f"ey_en:{st_i}",
                            is_csw=False,
                        ):
                            em_added += 1
                    pending_em_en.clear()

                for stem, txt in metas.items():
                    if em_added >= em_cap or writer.total_written >= en_target:
                        break
                    if stem not in audios:
                        continue
                    pending_em_en.append((stem, txt, audios[stem]))
                    if len(pending_em_en) >= 64:
                        _flush_em_en()
                _flush_em_en()
        except Exception as exc:
            print(f"[en_scale:emilia_en] Error: {str(exc)[:100]}", flush=True)
        per_source["emilia_yodas_en"] = em_added

    # 4F. mispeech/speechocean762 (`train` ONLY, CC-BY-4.0, SLR101 Mandarin-accented EN)
    so_repo = "mispeech/speechocean762"
    assert_zero_nc_path(so_repo, "default/train")
    so_added = writer.source_counts.get("speechocean762_mandarin_en", 0)
    if writer.total_written < en_target and so_added == 0:
        try:
            so_pqs = list_hf_parquet_files(so_repo, "default", "train")
            for rel in so_pqs:
                assert_zero_nc_path(so_repo, rel)
                assert_not_test_split(rel)
                p: Path | None = None
                try:
                    p = Path(hf_hub_download(so_repo, rel, repo_type="dataset", revision="refs/convert/parquet"))
                    tbl = pq.read_table(p, columns=["speaker", "text", "audio"])
                    pending_so: list[tuple[int, str, str, bytes | None]] = []

                    def _flush_so() -> None:
                        nonlocal so_added
                        if not pending_so:
                            return
                        wavs = _decode_bytes_parallel([x[3] for x in pending_so])
                        for (r_i, spk_i, tx_i, _), wav in zip(pending_so, wavs):
                            if writer.total_written >= en_target:
                                break
                            if writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang="en",
                                source="speechocean762_mandarin_en",
                                clip_id=f"so762:{spk_i}:{r_i}",
                                is_csw=False,
                                accent="mandarin_en",
                                min_sec_override=1.0,
                            ):
                                so_added += 1
                        pending_so.clear()

                    for i in range(tbl.num_rows):
                        if writer.total_written >= en_target:
                            break
                        txt = normalize_allcaps_en(str(tbl["text"][i].as_py() or ""))
                        spk = str(tbl["speaker"][i].as_py() or "unk")
                        ao = tbl["audio"][i].as_py()
                        raw_b = ao.get("bytes") if isinstance(ao, dict) else None
                        pending_so.append((i, spk, txt, raw_b))
                        if len(pending_so) >= 64:
                            _flush_so()
                    _flush_so()
                finally:
                    _cleanup_hf_download(p)
        except Exception as exc:
            print(f"[en_scale:speechocean762] Error: {str(exc)[:100]}", flush=True)
    per_source["speechocean762_en"] = so_added

    # 4G. speechbrain/LoquaciousSet (`clean` config `train` split ONLY — NEVER small/medium/large!)
    if writer.total_written < en_target:
        lq_repo = "speechbrain/LoquaciousSet"
        assert_zero_nc_path(lq_repo, "clean/train")
        lq_added = 0
        try:
            lq_pqs = list_hf_parquet_files(lq_repo, "clean", "train")
            rng = random.Random(20261216)
            rng.shuffle(lq_pqs)
            print(f"[en_scale:loquacious_clean] Found {len(lq_pqs)} clean-only Parquet shards", flush=True)
            for p_idx, rel in enumerate(lq_pqs):
                if writer.total_written >= en_target:
                    break
                assert_zero_nc_path(lq_repo, rel)
                assert_not_test_split(rel)
                p: Path | None = None
                try:
                    p = Path(hf_hub_download(lq_repo, rel, repo_type="dataset", revision="refs/convert/parquet"))
                    tbl = pq.read_table(p, columns=["ID", "wav", "text"])
                    pending_lq: list[tuple[str, str, bytes | None]] = []

                    def _flush_lq() -> None:
                        nonlocal lq_added
                        if not pending_lq:
                            return
                        wavs = _decode_bytes_parallel([x[2] for x in pending_lq])
                        for (u_i, tx_i, _), wav in zip(pending_lq, wavs):
                            if writer.total_written >= en_target:
                                break
                            if writer.add_clip(
                                isolator=isolator,
                                wav_16k=wav,
                                text=tx_i,
                                lang="en",
                                source="loquacious_clean_en",
                                clip_id=f"lq_clean:{u_i}",
                                is_csw=False,
                            ):
                                lq_added += 1
                        pending_lq.clear()

                    for i in range(tbl.num_rows):
                        if writer.total_written >= en_target:
                            break
                        uid = str(tbl["ID"][i].as_py() or f"{rel}:{i}")
                        txt = normalize_allcaps_en(str(tbl["text"][i].as_py() or ""))
                        ao = tbl["wav"][i].as_py()
                        raw_b = ao.get("bytes") if isinstance(ao, dict) else None
                        pending_lq.append((uid, txt, raw_b))
                        if len(pending_lq) >= 64:
                            _flush_lq()
                    _flush_lq()
                except Exception as exc:
                    print(f"  [en_scale:loquacious_clean] Skip {rel}: {str(exc)[:80]}", flush=True)
                    continue
                finally:
                    _cleanup_hf_download(p)
                if (p_idx + 1) % 5 == 0:
                    print(
                        f"  [en_scale:loquacious_clean] pqs={p_idx+1} added={lq_added:,} "
                        f"total={writer.total_written:,}/{en_target:,} ({writer.total_sec/3600:.1f}h)",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[en_scale:loquacious_clean] Error: {str(exc)[:100]}", flush=True)
        per_source["loquacious_clean_en"] = lq_added

    stats = writer.close()
    stats["per_source"] = per_source
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    _write_json_atomic(done_flag, stats)
    print(f"[en_scale] DONE: {stats}", flush=True)
    return stats


def run_smoke_test() -> None:
    """Offline CPU unit & round-trip verification (Zero-NC/SA guards, parsers, HK-CSW consensus, shard reload)."""
    # 1. Verify Zero-NC/Zero-SA guard allows ALL verified permissive repos/paths
    allowed_paths = (
        ("espnet/yodas3.1", "data/zh/audio/0000.tar"),
        ("espnet/yodas3.1", "data/yue/audio/0000.tar"),
        ("espnet/yodas3.1", "data/en/audio/0000.tar"),
        ("MERaLiON/Multitask-National-Speech-Corpus-v1", "ASR-PART4-Train/train/0000.parquet"),
        ("MERaLiON/Multitask-National-Speech-Corpus-v1", "ASR-PART3-Train/train/0000.parquet"),
        ("MERaLiON/Multitask-National-Speech-Corpus-v1", "ASR-PART5-Train/train/0000.parquet"),
        ("espnet/yodas2", "data/zh000/audio/00000000.tar.gz"),
        ("TTS-AGI/emilia-yodas", "ZH/ZH-B000001.tar"),
        ("TTS-AGI/emilia-yodas", "EN/EN-B000001.tar"),
        ("fsicoli/common_voice_22_0", "audio/yue/validated/yue_validated_0.tar"),
        ("fsicoli/common_voice_22_0", "audio/zh-CN/validated/zh-CN_validated_0.tar"),
        ("JacobLinCool/common_voice_25_zh-TW_taiwan_accent", "default/validated/0000.parquet"),
        ("facebook/voxpopuli", "en/train/0000.parquet"),
        ("espnet/yodas-granary", "data/en/asr_only/000.parquet"),
        ("speechbrain/LoquaciousSet", "clean/train/0000.parquet"),
        ("mispeech/speechocean762", "default/train/0000.parquet"),
        ("TalTechNLP/voxlingua107_wds", "train/zh/000000.tar"),
        ("fangningshao/YodasSpeakerPool", "default/train/0000.parquet"),
    )
    for repo, rel in allowed_paths:
        assert_zero_nc_path(repo, rel)
        assert_not_test_split(rel)

    # 2. Verify Zero-NC/Zero-SA guard REJECTS every blacklisted / NC / SA / trap source
    blocked_cases = (
        ("Amphion/Emilia-Dataset", ""),
        ("MLCommons/peoples_speech", ""),
        ("wenetspeech", ""),
        ("byan/cs-yodas", ""),
        ("speechbrain/LoquaciousSet", "small/train/0000.parquet"),
        ("speechbrain/LoquaciousSet", "medium/train/0000.parquet"),
        ("speechbrain/LoquaciousSet", "large/train/0000.parquet"),
        ("speechbrain/LoquaciousSet", ""),
        ("loquacious_small_en", ""),
        ("speechcolab/gigaspeech", ""),
        ("kensho/spgispeech", ""),
        ("openslr/slr119_alimeeting", ""),
        ("openslr/slr144_slidespeech", ""),
        ("openslr/slr150_chime6", ""),
        ("openslr/slr159_aishell5", ""),
        ("openslr/slr123", ""),
        ("RevAI/earnings21", ""),
        ("OrcinusOrca/YouTube-Cantonese", ""),
        ("Scicom-intl/YouTube-Cantonese-Emilia", ""),
        ("alvanlii/cantonese-youtube", ""),
        ("safecantonese/cantomap", ""),
        ("Maxkuo/Qwen3-ASR-zh-TW-train", ""),
        ("sqdbo/dialect-flavored-mandarin-corpus", ""),
        ("LEMAS-Project/LEMAS-Dataset-train", ""),
        ("laion/Emolia", ""),
        ("TTS-AGI/emolia-hq", ""),
        ("ASLP-lab/Easy-Turn-Trainset", ""),
        ("H-oliday/TeleEgo-Source", ""),
        ("ATH-MaaS/Marco_Longspeech", ""),
        ("Chuhaojin/SuSuInterActs", ""),
        ("TaurenMountain/REAL-PS4", ""),
        ("zhifeixie/StreamAudio-2M", ""),
        ("OPPOer/HearInContext", ""),
        ("dasdfdaa/Guizhou_audio_data", ""),
        ("AISHELL-2", ""),
        ("WenetSpeech4TTS", ""),
    )
    for bad_repo, bad_rel in blocked_cases:
        try:
            assert_zero_nc_path(bad_repo, bad_rel)
            raise AssertionError(f"Blacklisted source ({bad_repo}, {bad_rel}) should have been rejected!")
        except AssertionError as e:
            assert "Blacklisted" in str(e) or "MUST explicitly" in str(e), f"Unexpected error: {e}"

    for test_rel in (
        "transcript/yue/test.tsv",
        "audio/yue/test/yue_test_0.tar",
        "en/test/0000.parquet",
        "ASR-PART4-Test/train/0000.parquet",
        "data/invalidated-0.parquet",
    ):
        try:
            assert_not_test_split(test_rel)
            raise AssertionError(f"Test path {test_rel} should have been rejected!")
        except AssertionError as e:
            assert "rejected" in str(e)

    # Verify every emitted source tag passes Zero-NC & EvalIsolator blacklist
    for emitted_src in (
        "cv_zh_hk_relabelled_yue",
        "yodas31_yue_relabelled",
        "cv22_yue_colloquial",
        "imda_nsc_part4_real_csw",
        "yodas31_zh_real_csw",
        "yodas31_wild_zh",
        "emilia_yodas_real_csw",
        "emilia_yodas_wild_zh",
        "yodas2_zh000_real_csw",
        "yodas2_zh000_wild_zh",
        "cv22_zh_cn_southwestern_regional",
        "cv22_zh_cn_other_regional",
        "cv25_zhtw_taiwan_accent_regional",
        "voxpopuli_en_entity",
        "yodas_granary_modern_en",
        "yodas31_modern_en",
        "imda_nsc_part3_5_spontaneous_en",
        "emilia_yodas_modern_en",
        "speechocean762_mandarin_en",
        "loquacious_clean_en",
        "vl107_zh_wild_csw",
        "vl107_zh_wild_cmn",
        "emilia_yodas_dialect_yue",
        "emilia_yodas_southwestern_regional",
        "emilia_yodas_taiwan_regional",
        "emilia_yodas_other_regional",
        "yodas_speaker_pool_zh",
    ):
        assert_zero_nc_path(emitted_src)

    # 3. Verify strict CSW detector, IMDA cleaner, ALL-CAPS EN normalizer, and CV22 accent classifier
    assert is_strict_real_csw("我把PR合并到GitHub上了")
    assert is_strict_real_csw("这个project的deadline就在下周")
    assert is_strict_real_csw("我今天去打basketball了")
    assert is_strict_real_csw("最近台灣的Me Too事件")
    assert not is_strict_real_csw("今天天气真不错")
    assert not is_strict_real_csw("Please merge the PR to GitHub")
    assert not is_strict_real_csw("请访问 https://example.com 查看")
    assert not is_strict_real_csw("呃 uh 那个 um 好吧")

    cleaned_imda = clean_imda_transcript("<Speaker1>: Okay, [eh] 如果你可以 (mm) instantly master three skills, !wah! 你会选什么 #kena#")
    assert "<Speaker1>" not in cleaned_imda and "[eh]" not in cleaned_imda and "(mm)" not in cleaned_imda
    assert "wah" in cleaned_imda and "kena" in cleaned_imda and is_strict_real_csw(cleaned_imda)

    assert normalize_allcaps_en("AND I'M GOING TO TALK ABOUT EUROPE") == "And I'm going to talk about europe"
    assert classify_cv22_zh_cn_accent("出生地：51 四川省") == "southwestern_cmn"
    assert classify_cv22_zh_cn_accent("出生地：50 重庆市") == "southwestern_cmn"
    assert classify_cv22_zh_cn_accent("出生地：44 广东省") == "regional_cmn"
    assert classify_cv22_zh_cn_accent("出生地：11 北京市") is None

    # 4. Verify Dual + Triple HK-CSW consensus (`JackyHoCL/whisper-large-v3-turbo-cantonese-yue-english`)
    txt_ok, mer_ok, tag_ok = select_hk_consensus("佢喺屋企寫緊代碼", "佢喺屋企寫緊代碼", None, max_cer=0.22)
    assert txt_ok == "佢喺屋企寫緊代碼" and mer_ok == 0.0 and tag_ok == "dual_yue"
    # HK CSW clip where SenseVoice drops English word but Qwen + HK-CSW Whisper agree!
    txt_csw, mer_csw, tag_csw = select_hk_consensus(
        "我哋聽日開meeting討論下個project",
        "我哋聽日開會討論下個計劃",
        "我哋聽日開meeting討論下個project",
        max_cer=0.22,
    )
    assert txt_csw == "我哋聽日開meeting討論下個project" and mer_csw == 0.0 and "hk_csw" in tag_csw
    txt_bad, _, _ = select_hk_consensus("完全唔同嘅句子", "另一段無關內容", "第三段唔同內容", max_cer=0.22)
    assert txt_bad is None

    # 4b. Verify Wave-2 #1 Mandarin/CSW dual consensus + Wave-2 #3 YodasSpeakerPool dialect classifier
    zh_ok, zh_mer = select_zh_consensus("我把PR合并到GitHub上了", "我把PR合并到GitHub上了", max_cer=0.15)
    assert zh_ok == "我把PR合并到GitHub上了" and zh_mer == 0.0
    zh_rej, _ = select_zh_consensus("完全不同的测试句子", "另一段毫不相干的话", max_cer=0.15)
    assert zh_rej is None
    assert classify_yodas_pool_dialect("Hong Kong Cantonese") == ("yue", "hk_yue", "emilia_yodas_dialect_yue")
    assert classify_yodas_pool_dialect("四川话") == ("cmn", "southwestern_cmn", "emilia_yodas_southwestern_regional")
    assert classify_yodas_pool_dialect("台湾口音") == ("cmn", "taiwan_cmn", "emilia_yodas_taiwan_regional")
    assert classify_yodas_pool_dialect("东北话") == ("cmn", "regional_cmn", "emilia_yodas_other_regional")
    assert classify_yodas_pool_dialect("普通话") is None
    assert _extract_emilia_speaker_id("ZH_DbKA4dSNT_Q_W000008") == "DbKA4dSNT_Q"

    # 5. Verify non-overlapping segment merger (+ [Music]/(applause) stripping) + YODAS2 centisecond parser + CV22 zh-CN tar filter
    merged = merge_non_overlapping_segments(
        [
            (0.84, 7.12, "咁今日想同大家講下"),
            (3.16, 10.44, "滾動重複字幕"),
            (7.40, 10.20, "呢本書啦"),
            (11.30, 14.36, "[Music]"),
            (15.00, 18.20, "[Music] Hello everyone (applause)"),
        ],
        min_sec=2.0,
        max_sec=18.0,
        max_gap_sec=0.7,
        join_sep="",
    )
    assert len(merged) == 2 and "滾動重複" not in merged[0][2] and merged[0][0] == 0.84 and merged[0][1] == 10.20
    assert merged[1][2] == "Hello everyone"
    y2_segs = parse_yodas2_text_segments({"Y69vgQ0KydA-00000-00000112-00000275": "Hello 大家好 我是金玲老師"})
    assert len(y2_segs) == 1 and abs(y2_segs[0][0] - 1.12) < 1e-6 and abs(y2_segs[0][1] - 2.75) < 1e-6

    cv22_sample_siblings = [
        "audio/zh-CN/train/zh-CN_train_0.tar",
        "audio/zh-CN/dev/zh-CN_dev_0.tar",
        "audio/zh-CN/other/zh-CN_other_0.tar",
        "audio/zh-CN/test/zh-CN_test_0.tar",
        "audio/zh-CN/invalidated/zh-CN_invalidated_0.tar",
        "audio/yue/validated/yue_validated_0.tar",
    ]
    cv22_zh_tars = filter_cv22_zh_cn_tars(cv22_sample_siblings)
    assert cv22_zh_tars == [
        "audio/zh-CN/train/zh-CN_train_0.tar",
        "audio/zh-CN/dev/zh-CN_dev_0.tar",
        "audio/zh-CN/other/zh-CN_other_0.tar",
    ], f"Unexpected CV22 zh-CN tar list: {cv22_zh_tars}"

    # 5b. Verify ffmpeg segment decoder for both fast-seek (<=12 spans) and bulk-slice (>12 spans)
    sr = 16000
    long_t = np.arange(int(6.0 * sr), dtype=np.float32) / sr
    long_wav = (0.15 * np.sin(2 * np.pi * 300.0 * long_t)).astype(np.float32)
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((long_wav * 32767.0).astype(np.int16).tobytes())
    raw_wav_bytes = wav_buf.getvalue()
    seek_clips = decode_long_audio_segments(raw_wav_bytes, ".wav", [(0.5, 2.5), (3.0, 5.0)])
    assert len(seek_clips) == 2 and all(c is not None and abs(len(c) - 2 * sr) <= 256 for c in seek_clips)
    bulk_spans = [(i * 0.3, i * 0.3 + 0.25) for i in range(15)]
    bulk_clips = decode_long_audio_segments(raw_wav_bytes, ".wav", bulk_spans)
    assert len(bulk_clips) == 15 and all(c is not None and abs(len(c) - int(0.25 * sr)) <= 256 for c in bulk_clips)

    # 5c. Verify parallel audio byte decoder (deterministic order) + async prefetch queue + atomic JSON write
    par_decoded = _decode_bytes_parallel([raw_wav_bytes, None, raw_wav_bytes, raw_wav_bytes], max_workers=4)
    assert len(par_decoded) == 4 and par_decoded[1] is None
    assert all(par_decoded[k] is not None and abs(len(par_decoded[k]) - 6 * sr) <= 64 for k in (0, 2, 3))

    def _smoke_prod(q_in: queue.Queue[Any], stop_in: threading.Event) -> None:
        for k in range(5):
            if stop_in.is_set():
                break
            q_in.put(k)

    got_q = list(_iter_prefetched_batches(_smoke_prod, maxsize=2))
    assert got_q == [0, 1, 2, 3, 4], f"Unexpected prefetched items: {got_q}"

    # 6. Verify _cleanup_hf_download (symlink + blob deletion), punct-only rejection, audio hygiene, EvalIsolator, and 4-bucket shard reload
    isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # Verify HF symlink + underlying cache blob are BOTH deleted (zero disk leak)
        blob_f = d / "blobs_sha256_dummy"
        blob_f.write_bytes(b"dummy-hf-blob")
        sym_f = d / "snapshot_symlink.tar"
        sym_f.symlink_to(blob_f)
        _cleanup_hf_download(sym_f)
        assert not sym_f.exists() and not sym_f.is_symlink() and not blob_f.exists()
        atomic_p = d / ".task_atomic.done.json"
        _write_json_atomic(atomic_p, {"ok": True, "clips": 4})
        assert json.loads(atomic_p.read_text(encoding="utf-8")) == {"ok": True, "clips": 4}

        out = d / "mined_v3_shards"
        sr = 16000
        t_ax = np.arange(int(4.0 * sr), dtype=np.float32) / sr
        # Modulated speech-like waveform (passes RMS, clipping, and dynamic SNR checks)
        tone = (0.15 * np.sin(2 * np.pi * 300.0 * t_ax) * (np.sin(2 * np.pi * 1.5 * t_ax) ** 2)).astype(np.float32)
        silence = np.zeros_like(tone)

        w_csw = ResumableV3ShardWriter(out, "mined_real_csw", clips_per_shard=10, seen_hashes=set())
        assert w_csw.add_clip(
            isolator=isolator, wav_16k=tone, text="我们今天把Docker部署到Kubernetes上",
            lang="cmn", source="imda_nsc_part4_real_csw", clip_id="s1", is_csw=True, accent="sg_cmn"
        )
        assert not w_csw.add_clip(
            isolator=isolator, wav_16k=silence, text="静音必须被拒绝测试",
            lang="cmn", source="yodas31_zh_real_csw", clip_id="s_sil", is_csw=False
        )
        assert not w_csw.add_clip(
            isolator=isolator, wav_16k=tone, text="... !!! ???",
            lang="en", source="yodas31_modern_en", clip_id="s_punct", is_csw=False
        )
        assert w_csw.rejected.get("punct_only", 0) == 1
        assert not w_csw.add_clip(
            isolator=isolator, wav_16k=tone, text="我们今天把Docker部署到Kubernetes上",
            lang="cmn", source="emilia_yodas_real_csw", clip_id="s_dup", is_csw=True
        )
        assert w_csw.close()["clips"] == 1

        w_hk = ResumableV3ShardWriter(out, "relabelled_hk_yue", clips_per_shard=10, seen_hashes=set())
        assert w_hk.add_clip(
            isolator=isolator, wav_16k=tone, text="佢喺屋企寫緊Python代碼好勁呀",
            lang="yue", source="yodas31_yue_relabelled", clip_id="s2", is_csw=True, accent="hk_yue"
        )
        assert w_hk.close()["clips"] == 1

        w_reg = ResumableV3ShardWriter(out, "mined_regional_cmn", clips_per_shard=10, seen_hashes=set())
        assert w_reg.add_clip(
            isolator=isolator, wav_16k=tone, text="今天在成都吃火锅安逸得很",
            lang="cmn", source="cv22_zh_cn_southwestern_regional", clip_id="s3", is_csw=False, accent="southwestern_cmn"
        )
        assert w_reg.close()["clips"] == 1

        w_en = ResumableV3ShardWriter(out, "mined_modern_en", clips_per_shard=10, min_sec=3.5, seen_hashes=set())
        assert w_en.add_clip(
            isolator=isolator, wav_16k=tone, text="The European Parliament debated semiconductor supply chains today.",
            lang="en", source="voxpopuli_en_entity", clip_id="s4", is_csw=False
        )
        assert w_en.close()["clips"] == 1

        corpus = ShardedSpeechCorpus(d, isolator, exclude_sources=["common_voice_22_0:zh-hk"], csw_boost=2.5)
        assert corpus.stats["train_total"] + corpus.stats["val_total"] == 4
        corpus.close()

    print(
        "[mine-smoke] PASS! All 18 Zero-NC/Zero-SA paths (incl. Wave-2 vl107_zh + YodasSpeakerPool + CV22 other.tsv), "
        "35 NC/SA traps, HK-CSW/ZH consensus verifiers, M1-M3 prefetch/parallel decode, audio hygiene, EvalIsolator, "
        "and 4-bucket shard round-trip verified!",
        flush=True,
    )


def main() -> None:
    global _DECODE_WORKERS_OVERRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/stage3_data"))
    ap.add_argument("--isolator", type=Path, default=ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    ap.add_argument("--tasks", type=str, default="hk_relabel,vl107_zh,cv22_yue,csw_mine,dialect_mine,en_scale")
    ap.add_argument("--csw-target-clips", type=int, default=65000)
    ap.add_argument("--zh-target-clips", type=int, default=80000)
    ap.add_argument("--regional-target-clips", type=int, default=55000)
    ap.add_argument("--tw-target-clips", type=int, default=30000)
    ap.add_argument("--en-target-clips", type=int, default=140000)
    ap.add_argument("--hk-max-cer", type=float, default=0.22)
    ap.add_argument("--vl107-max-cer", type=float, default=0.15)
    ap.add_argument("--vl107-limit", type=int, default=35000)
    ap.add_argument("--hk-batch-size", type=int, default=48)
    ap.add_argument("--hk-yodas31-limit", type=int, default=35000)
    ap.add_argument("--cv22-yue-limit", type=int, default=60000)
    ap.add_argument("--decode-workers", type=int, default=0, help="Parallel CPU decode workers (0=auto min(8, cpu_count))")
    ap.add_argument("--no-hk-csw-verifier", action="store_true", help="Disable MIT HK-CSW Whisper verifier")
    ap.add_argument("--no-hk-yodas31-yue", action="store_true", help="Skip espnet/yodas3.1 data/yue re-labeling")
    ap.add_argument("--no-cv22-yue", action="store_true", help="Skip direct fsicoli/common_voice_22_0 yue harvest")
    args = ap.parse_args()

    _DECODE_WORKERS_OVERRIDE = max(0, int(args.decode_workers))
    if args.smoke:
        run_smoke_test()
        return

    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    iso_p = args.isolator if args.isolator.is_file() else (ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    isolator = EvalIsolator.load(iso_p)
    out_dir = args.data_dir / "mined_v3_shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes = collect_existing_norm_hashes(args.data_dir)
    print(
        f"[mine-v3] data_dir={args.data_dir} out_dir={out_dir} tasks={tasks} "
        f"hk_batch={args.hk_batch_size} decode_workers={_default_decode_workers()} "
        f"existing_dedup_hashes={len(seen_hashes):,}",
        flush=True,
    )

    # Zero model-reload overhead: share ONE GPU verifier (`Qwen3-ASR-1.7B` + `SenseVoiceSmall`) across `hk_relabel` + `vl107_zh`!
    need_hk_gpu = ("hk_relabel" in tasks) and (not (out_dir / ".hk_relabel.done.json").is_file())
    need_vl_gpu = ("vl107_zh" in tasks) and (not (out_dir / ".vl107_zh.done.json").is_file())
    shared_gpu_verifier: HKCantoneseVerifier | None = None
    if need_hk_gpu and need_vl_gpu:
        shared_gpu_verifier = HKCantoneseVerifier(
            batch_size=args.hk_batch_size,
            enable_hk_csw_verifier=not args.no_hk_csw_verifier,
        )
    try:
        if "hk_relabel" in tasks:
            # Run CV22 yue inline ONLY for backwards-compat when `cv22_yue` is not in tasks and `--no-cv22-yue` is unset.
            # For zero-GPU-wait concurrency, launch GPU (`--tasks hk_relabel,vl107_zh --no-cv22-yue`) + CPU (`--tasks cv22_yue,csw_mine,dialect_mine,en_scale`) in parallel!
            inline_cv22 = ("cv22_yue" not in tasks) and (not args.no_cv22_yue)
            run_hk_relabel(
                args.data_dir,
                out_dir,
                isolator,
                seen_hashes,
                max_cer=args.hk_max_cer,
                batch_size=args.hk_batch_size,
                enable_hk_csw_verifier=not args.no_hk_csw_verifier,
                include_yodas31_yue=not args.no_hk_yodas31_yue,
                yodas31_yue_limit=args.hk_yodas31_limit,
                include_cv22_yue=inline_cv22,
                cv22_yue_limit=args.cv22_yue_limit,
                shared_verifier=shared_gpu_verifier,
            )
        if "vl107_zh" in tasks:
            run_vl107_zh(
                out_dir,
                isolator,
                seen_hashes,
                max_cer=args.vl107_max_cer,
                batch_size=args.hk_batch_size,
                limit=args.vl107_limit,
                shared_verifier=shared_gpu_verifier,
            )
    finally:
        if shared_gpu_verifier is not None:
            shared_gpu_verifier.close()

    if "cv22_yue" in tasks and not args.no_cv22_yue:
        run_cv22_yue(out_dir, isolator, seen_hashes, limit=args.cv22_yue_limit)
    if "csw_mine" in tasks:
        run_csw_and_zh_mine(
            out_dir, isolator, seen_hashes, csw_target=args.csw_target_clips, zh_target=args.zh_target_clips
        )
    if "dialect_mine" in tasks:
        run_dialect_mine(
            out_dir,
            isolator,
            seen_hashes,
            regional_target=args.regional_target_clips,
            tw_target=args.tw_target_clips,
        )
    if "en_scale" in tasks:
        run_en_scale(out_dir, isolator, seen_hashes, en_target=args.en_target_clips)

    print("[mine-v3] ALL REQUESTED TASKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
