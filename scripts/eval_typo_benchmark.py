"""Horizontal Typo-Correction Benchmark Harness (Real librime + Real SongyanLM .sylm).

Evaluates 6 systems end-to-end on `eval/typo_benchmark_v1.json` across BOTH
Full Pinyin (`songyan_pinyin`) and Xiaohe Double Pinyin (`songyan_flypy`):

  S0  : librime exact (enable_correction: false)
  S1  : librime exact + SongyanLM 30M Q4 rerank  [Current Production]
  S2  : librime enable_correction: true (raw)
  S3  : librime enable_correction: true + SongyanLM 30M Q4 rerank
  S4a : Hard-Gated Local Typo Fallback + SongyanLM 30M Q4 (triggers ONLY on broken parse)
  S4b : Hard + Soft LM-Perplexity Gated Typo Fallback + SongyanLM 30M Q4
  S5  : Oracle Upper Bound (S1 evaluated on clean_keys)

Metrics reported per (layout, split):
  - Top-1 exact match accuracy (%)
  - Top-5 exact match accuracy (%)
  - Character Error Rate (CER, %)
  - Clean Hijack Rate (% of S1-correct clean_guard items broken by corrector)
  - Latency: mean / p95 ms per query (including librime + repair search + .sylm scoring)

Usage:
  python3 scripts/eval_typo_benchmark.py
  python3 scripts/eval_typo_benchmark.py --model artifacts/v9_30m_s2/songyan_lm_stage2_q4.sylm --out .local/typo_bench_report.json
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import os
import shutil
import statistics
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = ROOT / "eval" / "typo_benchmark_v1.json"
DEFAULT_MODEL = ROOT / "artifacts" / "v9_30m_s2" / "songyan_lm_stage2_q4.sylm"
DEFAULT_SYLM_LIB = ROOT / "build" / "libsongyan_lm.dylib"
DEFAULT_SCHEME_ZIP = Path(
    "/Users/leo/Documents/myself/songyan-pinyin/.local/release_v1.0.5/songyan-pinyin.zip"
)
SQUIRREL_LIB = Path("/Library/Input Methods/Squirrel.app/Contents/Frameworks/librime.1.dylib")

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_typo_benchmark import (  # noqa: E402
    QWERTY_NEIGHBORS,
    VALID_FLYPY_CODES,
    VALID_FULL_SYLS,
    syllable_to_flypy,
)

# ------------------------------------------------------------------------------
# 1. Ctypes bindings for real librime.1.dylib
# ------------------------------------------------------------------------------
class RimeTraits(C.Structure):
    _fields_ = [
        ("data_size", C.c_int),
        ("shared_data_dir", C.c_char_p),
        ("user_data_dir", C.c_char_p),
        ("distribution_name", C.c_char_p),
        ("distribution_code_name", C.c_char_p),
        ("distribution_version", C.c_char_p),
        ("app_name", C.c_char_p),
        ("modules", C.POINTER(C.c_char_p)),
        ("min_log_level", C.c_int),
        ("log_dir", C.c_char_p),
        ("prebuilt_data_dir", C.c_char_p),
        ("staging_dir", C.c_char_p),
    ]


class RimeComposition(C.Structure):
    _fields_ = [
        ("length", C.c_int),
        ("cursor_pos", C.c_int),
        ("sel_start", C.c_int),
        ("sel_end", C.c_int),
        ("preedit", C.c_char_p),
    ]


class RimeCandidate(C.Structure):
    _fields_ = [("text", C.c_char_p), ("comment", C.c_char_p), ("reserved", C.c_void_p)]


class RimeMenu(C.Structure):
    _fields_ = [
        ("page_size", C.c_int),
        ("page_no", C.c_int),
        ("is_last_page", C.c_int),
        ("highlighted_candidate_index", C.c_int),
        ("num_candidates", C.c_int),
        ("candidates", C.POINTER(RimeCandidate)),
        ("select_keys", C.c_char_p),
    ]


class RimeContext(C.Structure):
    _fields_ = [
        ("data_size", C.c_int),
        ("composition", RimeComposition),
        ("menu", RimeMenu),
        ("commit_text_preview", C.c_char_p),
        ("select_labels", C.POINTER(C.c_char_p)),
    ]


class RimeCandidateListIterator(C.Structure):
    _fields_ = [
        ("ptr", C.c_void_p),
        ("index", C.c_int),
        ("candidate", RimeCandidate),
    ]


import re


class _DlInfo(C.Structure):
    _fields_ = [
        ("dli_fname", C.c_char_p),
        ("dli_fbase", C.c_void_p),
        ("dli_sname", C.c_char_p),
        ("dli_saddr", C.c_void_p),
    ]


class RimeSession:
    """Thin real librime wrapper isolated to a dedicated staging directory."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self._lib = C.CDLL(str(SQUIRREL_LIB), mode=C.RTLD_GLOBAL)
        self._plugins = []
        plug_dir = SQUIRREL_LIB.parent / "rime-plugins"
        for mod in ("core", "dict", "gears", "lua"):
            p = plug_dir / f"librime-{mod}.dylib"
            if p.is_file():
                self._plugins.append(C.CDLL(str(p), mode=C.RTLD_GLOBAL))
        self._bind()
        self._init_engine()

    def _bind(self) -> None:
        self._lib.rime_get_api.restype = C.c_void_p
        api_ptr = self._lib.rime_get_api()
        base = api_ptr + 8
        libc = C.CDLL(None)
        libc.dladdr.argtypes = [C.c_void_p, C.POINTER(_DlInfo)]
        libc.dladdr.restype = C.c_int
        slots: dict[str, int] = {}
        for idx in range(110):
            fp = C.cast(base + 8 * idx, C.POINTER(C.c_void_p))[0]
            if not fp:
                continue
            info = _DlInfo()
            if libc.dladdr(fp, C.byref(info)) and info.dli_sname:
                raw = info.dli_sname.decode("utf-8", errors="ignore")
                if re.search(r"Rime[A-Z][A-Za-z0-9_]*", raw):
                    m2 = re.match(r"^_Z[L]?(\d+)([A-Za-z0-9_]+)", raw)
                    if m2:
                        slots[m2.group(2)[: int(m2.group(1))]] = fp
                    else:
                        slots[raw.lstrip("_")] = fp

        def bind(sym: str, res, *args):
            if sym in slots:
                return C.CFUNCTYPE(res, *args)(slots[sym])
            fn = getattr(self._lib, sym)
            fn.restype = res
            fn.argtypes = list(args)
            return fn

        self._setup = bind("RimeSetup", None, C.POINTER(RimeTraits))
        self._initialize = bind("RimeInitialize", None, C.POINTER(RimeTraits))
        self._start_maintenance = bind("RimeStartMaintenance", C.c_int, C.c_int)
        self._join_maintenance = bind("RimeJoinMaintenanceThread", None)
        self._create_session = bind("RimeCreateSession", C.c_size_t)
        self._destroy_session = bind("RimeDestroySession", C.c_int, C.c_size_t)
        self._select_schema = bind("RimeSelectSchema", C.c_int, C.c_size_t, C.c_char_p)
        self._clear_composition = bind("RimeClearComposition", None, C.c_size_t)
        self._simulate_keys = bind("RimeSimulateKeySequence", C.c_int, C.c_size_t, C.c_char_p)
        self._get_context = bind("RimeGetContext", C.c_int, C.c_size_t, C.POINTER(RimeContext))
        self._free_context = bind("RimeFreeContext", C.c_int, C.POINTER(RimeContext))
        self._cand_begin = bind(
            "RimeCandidateListBegin", C.c_int, C.c_size_t, C.POINTER(RimeCandidateListIterator)
        )
        self._cand_next = bind(
            "RimeCandidateListNext", C.c_int, C.POINTER(RimeCandidateListIterator)
        )
        self._cand_end = bind("RimeCandidateListEnd", None, C.POINTER(RimeCandidateListIterator))
        self._finalize = bind("RimeFinalize", None)

    def _init_engine(self) -> None:
        log_dir = self.work_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        mods = ["core", "dict", "gears"]
        self._mods = (C.c_char_p * (len(mods) + 1))(*[m.encode() for m in mods], None)
        traits = RimeTraits()
        traits.data_size = C.sizeof(RimeTraits) - C.sizeof(C.c_int)
        traits.shared_data_dir = str(self.work_dir).encode()
        traits.user_data_dir = str(self.work_dir).encode()
        traits.distribution_name = b"SongyanTypoBench"
        traits.distribution_code_name = b"songyan_bench"
        traits.distribution_version = b"1.0"
        traits.app_name = b"songyan.typo.bench"
        traits.modules = self._mods
        traits.min_log_level = 3  # FATAL only
        traits.log_dir = str(log_dir).encode()
        traits.prebuilt_data_dir = str(self.work_dir / "build").encode()
        traits.staging_dir = str(self.work_dir / "build").encode()
        self._setup(C.byref(traits))
        self._initialize(C.byref(traits))
        self._start_maintenance(1)
        self._join_maintenance()
        self.sid = self._create_session()

    def select_schema(self, schema_id: str) -> None:
        ok = self._select_schema(self.sid, schema_id.encode())
        if not ok:
            raise RuntimeError(f"Failed to select schema {schema_id}")

    def decode(self, keys: str, max_cands: int = 16) -> tuple[list[str], str]:
        """Return (top_k_candidates, preedit) for a raw keystroke string."""
        self._clear_composition(self.sid)
        self._simulate_keys(self.sid, keys.encode("ascii"))
        ctx = RimeContext()
        ctx.data_size = C.sizeof(RimeContext) - C.sizeof(C.c_int)
        preedit = ""
        if self._get_context(self.sid, C.byref(ctx)):
            if ctx.composition.preedit:
                preedit = ctx.composition.preedit.decode("utf-8", errors="ignore")
            self._free_context(C.byref(ctx))

        cands: list[str] = []
        it = RimeCandidateListIterator()
        if self._cand_begin(self.sid, C.byref(it)):
            while len(cands) < max_cands and self._cand_next(C.byref(it)):
                if it.candidate.text:
                    txt = it.candidate.text.decode("utf-8", errors="ignore")
                    if txt and txt not in cands:
                        cands.append(txt)
            self._cand_end(C.byref(it))
        return cands, preedit

    def close(self) -> None:
        self._destroy_session(self.sid)
        self._finalize()


# ------------------------------------------------------------------------------
# 2. Ctypes bindings for real SongyanLM (.sylm Q4 C++ runtime)
# ------------------------------------------------------------------------------
class SylmHypothesis(C.Structure):
    _fields_ = [("text", C.c_char * 192), ("score", C.c_float)]


class SylmRuntime:
    def __init__(self, lib_path: Path, model_path: Path) -> None:
        self.lib = C.CDLL(str(lib_path))
        self.lib.sylm_model_load_mmap.argtypes = [C.c_char_p]
        self.lib.sylm_model_load_mmap.restype = C.c_void_p
        self.lib.sylm_model_free.argtypes = [C.c_void_p]
        self.lib.sylm_session_create.argtypes = [C.c_void_p]
        self.lib.sylm_session_create.restype = C.c_void_p
        self.lib.sylm_session_free.argtypes = [C.c_void_p]
        self.lib.sylm_session_set_context.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t]
        self.lib.sylm_session_set_context.restype = C.c_int
        self.lib.sylm_score_candidates.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_char_p),
            C.c_size_t,
            C.POINTER(C.c_float),
            C.c_int,
        ]
        self.lib.sylm_score_candidates.restype = C.c_int
        self.lib.sylm_score_token_profile.argtypes = [
            C.c_void_p,
            C.c_char_p,
            C.POINTER(C.c_float),
            C.c_size_t,
        ]
        self.lib.sylm_score_token_profile.restype = C.c_int
        self.lib.sylm_patch_span.argtypes = [
            C.c_void_p,
            C.c_char_p,
            C.POINTER(C.c_char_p),
            C.POINTER(C.POINTER(C.c_float)),
            C.c_size_t,
            C.c_char_p,
            C.c_int,
            C.c_int,
            C.POINTER(SylmHypothesis),
        ]
        self.lib.sylm_patch_span.restype = C.c_int

        self.model = self.lib.sylm_model_load_mmap(str(model_path).encode())
        if not self.model:
            raise RuntimeError(f"Failed to mmap .sylm model: {model_path}")
        self.sess = self.lib.sylm_session_create(self.model)
        self.lib.sylm_session_set_context(self.sess, b"", 0)

    def score(self, candidates: list[str], context: str = "") -> list[float]:
        if not candidates:
            return []
        ctx_b = context.encode("utf-8")
        self.lib.sylm_session_set_context(self.sess, ctx_b, len(ctx_b))
        arr = (C.c_char_p * len(candidates))(*[c.encode("utf-8") for c in candidates])
        out = (C.c_float * len(candidates))()
        rc = self.lib.sylm_score_candidates(self.sess, arr, len(candidates), out, 0)
        if rc != 0:
            return [-1e9] * len(candidates)
        return [float(out[i]) for i in range(len(candidates))]

    def token_profile(self, candidate: str) -> list[float]:
        """Zero-cost per-char logP profile directly from cand_pool (Mode 5a)."""
        if not candidate:
            return []
        max_n = len(candidate) + 4
        out = (C.c_float * max_n)()
        n = self.lib.sylm_score_token_profile(self.sess, candidate.encode("utf-8"), out, max_n)
        if n <= 0:
            return []
        return [float(out[i]) for i in range(n)]

    def patch_span(
        self,
        prefix: str,
        allowed_chars: list[str],
        allowed_penalties: list[list[float]] | None,
        suffix: str,
        beam_width: int = 4,
        top_k: int = 4,
    ) -> list[tuple[str, float]]:
        """Surgical KV-cached local span decode (Mode 5b)."""
        span_len = len(allowed_chars)
        if span_len == 0 or span_len > 6:
            return []
        ch_arr = (C.c_char_p * span_len)(*[s.encode("utf-8") for s in allowed_chars])
        if allowed_penalties is not None:
            pen_bufs = [(C.c_float * len(p))(*p) for p in allowed_penalties]
            pen_arr = (C.POINTER(C.c_float) * span_len)(*pen_bufs)
        else:
            pen_bufs = None
            pen_arr = None
        hyps = (SylmHypothesis * top_k)()
        n = self.lib.sylm_patch_span(
            self.sess,
            prefix.encode("utf-8"),
            ch_arr,
            pen_arr,
            span_len,
            suffix.encode("utf-8"),
            beam_width,
            top_k,
            hyps,
        )
        return [(hyps[i].text.decode("utf-8", errors="ignore"), float(hyps[i].score)) for i in range(n)]

    def close(self) -> None:
        self.lib.sylm_session_free(self.sess)
        self.lib.sylm_model_free(self.model)


# ------------------------------------------------------------------------------
# 3. Structural parsers & Confidence-Gated Local Typo Repair Prototype (S4a/S4b)
# ------------------------------------------------------------------------------
MAX_FULL_SYL_LEN = max(len(s) for s in VALID_FULL_SYLS)


def full_pinyin_dp_reach(keys: str) -> tuple[list[bool], list[bool]]:
    """Forward & backward reachability using ONLY valid full Mandarin syllables (no 1-letter abbrev)."""
    n = len(keys)
    fwd = [False] * (n + 1)
    fwd[0] = True
    for i in range(n):
        if not fwd[i]:
            continue
        for l in range(1, min(MAX_FULL_SYL_LEN, n - i) + 1):
            if keys[i : i + l] in VALID_FULL_SYLS:
                fwd[i + l] = True

    bwd = [False] * (n + 1)
    bwd[n] = True
    for i in range(n - 1, -1, -1):
        for l in range(1, min(MAX_FULL_SYL_LEN, n - i) + 1):
            if bwd[i + l] and keys[i : i + l] in VALID_FULL_SYLS:
                bwd[i] = True
                break
    return fwd, bwd


def has_clean_parse(keys: str, layout: str) -> bool:
    if layout == "flypy":
        if len(keys) == 0 or len(keys) % 2 != 0:
            return False
        return all(keys[i : i + 2] in VALID_FLYPY_CODES for i in range(0, len(keys), 2))
    fwd, _ = full_pinyin_dp_reach(keys)
    return fwd[len(keys)]


def min_syllables_full(keys: str) -> int:
    """Minimum number of full syllables needed to cover `keys` (inf if unparseable)."""
    n = len(keys)
    dp = [10**9] * (n + 1)
    dp[0] = 0
    for i in range(n):
        if dp[i] >= 10**9:
            continue
        for l in range(1, min(MAX_FULL_SYL_LEN, n - i) + 1):
            if keys[i : i + l] in VALID_FULL_SYLS:
                if dp[i] + 1 < dp[i + l]:
                    dp[i + l] = dp[i] + 1
    return dp[n]


def best_syllable_spans_full(keys: str) -> list[tuple[int, int]]:
    """Return one minimum-syllable segmentation of `keys` as [(start, end), ...]."""
    n = len(keys)
    dp = [10**9] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0
    for i in range(n):
        if dp[i] >= 10**9:
            continue
        for l in range(1, min(MAX_FULL_SYL_LEN, n - i) + 1):
            if keys[i : i + l] in VALID_FULL_SYLS and dp[i] + 1 < dp[i + l]:
                dp[i + l] = dp[i] + 1
                prev[i + l] = i
    if dp[n] >= 10**9:
        return []
    spans = []
    cur = n
    while cur > 0:
        p = prev[cur]
        spans.append((p, cur))
        cur = p
    spans.reverse()
    return spans


def load_syllable_char_tables(
    dict_yaml_path: Path, max_chars_per_unit: int = 45
) -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
    """Build (full_syl->chars, flypy_code->chars, flypy_code->log_freq) from songyan_base.dict.yaml."""
    full_map: dict[str, dict[str, int]] = defaultdict(dict)
    flypy_map: dict[str, dict[str, int]] = defaultdict(dict)
    flypy_tot: dict[str, int] = defaultdict(int)
    in_body = False
    with dict_yaml_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not in_body:
                if line.startswith("..."):
                    in_body = True
                continue
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            word = parts[0]
            if len(word) != 1:
                continue
            syl = parts[1].strip().lower()
            if syl not in VALID_FULL_SYLS:
                continue
            w = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
            if w > full_map[syl].get(word, 0):
                full_map[syl][word] = w
            fc = syllable_to_flypy(syl)
            if w > flypy_map[fc].get(word, 0):
                flypy_map[fc][word] = w
            flypy_tot[fc] += w

    full_chars = {
        s: "".join(ch for ch, _ in sorted(cm.items(), key=lambda x: -x[1])[:max_chars_per_unit])
        for s, cm in full_map.items()
    }
    flypy_chars = {
        fc: "".join(ch for ch, _ in sorted(cm.items(), key=lambda x: -x[1])[:max_chars_per_unit])
        for fc, cm in flypy_map.items()
    }
    flypy_logfreq = {fc: math.log(max(1, cnt)) for fc, cnt in flypy_tot.items()}
    return full_chars, flypy_chars, flypy_logfreq


def generate_broken_repairs_flypy(
    keys: str,
    max_repairs: int = 8,
    flypy_logfreq: dict[str, float] | None = None,
) -> list[tuple[str, float, str]]:
    """Fast O(n) localized 1-edit repairs for an unparseable Xiaohe Double Pinyin string."""
    n = len(keys)
    repairs: dict[str, tuple[float, str]] = {}

    def add(cand: str, cost: float, op: str) -> None:
        if has_clean_parse(cand, "flypy"):
            prev = repairs.get(cand)
            if prev is None or cost < prev[0]:
                repairs[cand] = (cost, op)

    if n % 2 == 0:
        bad_chunks = [i for i in range(0, n, 2) if keys[i : i + 2] not in VALID_FLYPY_CODES]
        if len(bad_chunks) == 1:
            pos = bad_chunks[0]
            # 1. QWERTY neighbor substitution inside the bad 2-char chunk
            for off in (0, 1):
                p = pos + off
                for nbr, dist in QWERTY_NEIGHBORS.get(keys[p], []):
                    add(keys[:p] + nbr + keys[p + 1 :], dist, "sub")
            # 2. Adjacent transpositions touching the bad chunk
            for p in range(max(0, pos - 1), min(n - 1, pos + 2)):
                if keys[p] != keys[p + 1]:
                    add(keys[:p] + keys[p + 1] + keys[p] + keys[p + 2 :], 1.05, "swap")
        elif len(bad_chunks) == 2 and bad_chunks[1] == bad_chunks[0] + 2:
            # Cross-boundary transposition between two adjacent bad chunks!
            mid = bad_chunks[0] + 1
            if keys[mid] != keys[mid + 1]:
                add(keys[:mid] + keys[mid + 1] + keys[mid] + keys[mid + 2 :], 1.05, "swap")
            # Also try independent 2-edit neighbor sub (bounded!)
            if not repairs:
                p0, p1 = bad_chunks[0], bad_chunks[1]
                opts0 = [
                    (off, nbr, d)
                    for off in (0, 1)
                    for nbr, d in QWERTY_NEIGHBORS.get(keys[p0 + off], [])[:3]
                    if (keys[p0 : p0 + off] + nbr + keys[p0 + off + 1 : p0 + 2]) in VALID_FLYPY_CODES
                ]
                opts1 = [
                    (off, nbr, d)
                    for off in (0, 1)
                    for nbr, d in QWERTY_NEIGHBORS.get(keys[p1 + off], [])[:3]
                    if (keys[p1 : p1 + off] + nbr + keys[p1 + off + 1 : p1 + 2]) in VALID_FLYPY_CODES
                ]
                for o0, n0, d0 in opts0[:3]:
                    for o1, n1, d1 in opts1[:3]:
                        c = list(keys)
                        c[p0 + o0] = n0
                        c[p1 + o1] = n1
                        add("".join(c), d0 + d1 + 0.8, "sub2")
        elif len(bad_chunks) == 2:
            # 2 separated broken syllables (double_typo)
            p0, p1 = bad_chunks[0], bad_chunks[1]
            opts0 = [
                (off, nbr, d)
                for off in (0, 1)
                for nbr, d in QWERTY_NEIGHBORS.get(keys[p0 + off], [])[:3]
                if (keys[p0 : p0 + off] + nbr + keys[p0 + off + 1 : p0 + 2]) in VALID_FLYPY_CODES
            ]
            opts1 = [
                (off, nbr, d)
                for off in (0, 1)
                for nbr, d in QWERTY_NEIGHBORS.get(keys[p1 + off], [])[:3]
                if (keys[p1 : p1 + off] + nbr + keys[p1 + off + 1 : p1 + 2]) in VALID_FLYPY_CODES
            ]
            for o0, n0, d0 in opts0[:3]:
                for o1, n1, d1 in opts1[:3]:
                    c = list(keys)
                    c[p0 + o0] = n0
                    c[p1 + o1] = n1
                    add("".join(c), d0 + d1 + 0.8, "sub2")
    else:
        # Odd length: either 1 extra key (insertion) or 1 missing key (omission)!
        # Precompute prefix/suffix pair validity for O(n) pruning
        pref_ok = [True] * (n + 1)
        for i in range(2, n + 1, 2):
            pref_ok[i] = pref_ok[i - 2] and (keys[i - 2 : i] in VALID_FLYPY_CODES)
        suff_ok = [True] * (n + 1)
        for i in range(n - 2, -1, -2):
            suff_ok[i] = suff_ok[i + 2] and (keys[i : i + 2] in VALID_FLYPY_CODES)

        # 1. Single deletion (fixes insertion / double-tap)
        for p in range(n):
            # Deleting keys[p] pairs everything before (p - p%2) and after
            chunk_start = p - (p % 2)
            if not pref_ok[chunk_start]:
                continue
            cand = keys[:p] + keys[p + 1 :]
            if has_clean_parse(cand, "flypy"):
                # Double-tap deletion is super cheap
                is_dup = (p > 0 and keys[p] == keys[p - 1]) or (p + 1 < n and keys[p] == keys[p + 1])
                cost = 0.80 if is_dup else 1.05
                add(cand, cost, "del")

        # 2. Single insertion (fixes omission) — scan ALL valid parity-restoring insertions and
        # rank by Xiaohe syllable log-frequency (kept strictly >= 1.20 so clean deletions win on insertions!)
        for p in range(0, n + 1):
            if p % 2 == 0:
                if p < n and pref_ok[p] and suff_ok[p + 1]:
                    nxt = keys[p]
                    for ch in "abcdefghijklmnopqrstuvwxyz":
                        code = ch + nxt
                        if code in VALID_FLYPY_CODES:
                            lf = flypy_logfreq.get(code, 5.0) if flypy_logfreq else 5.0
                            cost = 1.85 - 0.04 * min(16.0, lf)
                            add(keys[:p] + ch + keys[p:], cost, "ins")
            else:
                if pref_ok[p - 1] and suff_ok[p]:
                    prv = keys[p - 1]
                    for ch in "abcdefghijklmnopqrstuvwxyz":
                        code = prv + ch
                        if code in VALID_FLYPY_CODES:
                            lf = flypy_logfreq.get(code, 5.0) if flypy_logfreq else 5.0
                            cost = 1.85 - 0.04 * min(16.0, lf)
                            add(keys[:p] + ch + keys[p:], cost, "ins")

    ranked = sorted(((k, v[0], v[1]) for k, v in repairs.items()), key=lambda x: (x[1], x[0]))
    return ranked[:max_repairs]


def generate_broken_repairs_full(keys: str, max_repairs: int = 8) -> list[tuple[str, float, str]]:
    """Localized forward/backward DP 1-edit repairs for an unparseable Full Pinyin string."""
    n = len(keys)
    fwd, bwd = full_pinyin_dp_reach(keys)
    # Find tight window [lo, hi] around the unparseable region
    max_fwd = max((i for i, ok in enumerate(fwd) if ok), default=0)
    min_bwd = min((i for i, ok in enumerate(bwd) if ok), default=n)
    lo = max(0, min(max_fwd, min_bwd) - MAX_FULL_SYL_LEN)
    hi = min(n, max(max_fwd, min_bwd) + MAX_FULL_SYL_LEN)

    repairs: dict[str, tuple[float, int, str]] = {}

    def add(cand: str, cost: float, op: str) -> None:
        ms = min_syllables_full(cand)
        if ms < 10**9:
            prev = repairs.get(cand)
            if prev is None or (cost, ms) < (prev[0], prev[1]):
                repairs[cand] = (cost, ms, op)

    # 1. QWERTY neighbor substitution in [lo, hi)
    for p in range(lo, hi):
        for nbr, dist in QWERTY_NEIGHBORS.get(keys[p], []):
            add(keys[:p] + nbr + keys[p + 1 :], dist, "sub")

    # 2. Adjacent transposition in [lo, hi-1)
    for p in range(lo, min(n - 1, hi)):
        if keys[p] != keys[p + 1]:
            add(keys[:p] + keys[p + 1] + keys[p] + keys[p + 2 :], 1.05, "swap")

    # 3. Single deletion (fixes double-tap or neighbor graze)
    for p in range(lo, hi):
        is_dup = (p > 0 and keys[p] == keys[p - 1]) or (p + 1 < n and keys[p] == keys[p + 1])
        cost = 0.85 if is_dup else 1.25
        add(keys[:p] + keys[p + 1 :], cost, "del")

    # 4. Single vowel/nasal insertion (fixes omission: shng->shang, shde->shide)
    for p in range(lo, min(n, hi) + 1):
        for ch in "aeiounrgh":
            add(keys[:p] + ch + keys[p:], 1.35, "ins")

    # 5. If still empty (e.g. 2 separated broken spots = double_typo), repair left spot then right spot!
    if not repairs and max_fwd < min_bwd:
        left_cands = []
        l_lo = max(0, max_fwd - MAX_FULL_SYL_LEN)
        l_hi = min(n, max_fwd + 3)
        for p in range(l_lo, l_hi):
            for nbr, dist in QWERTY_NEIGHBORS.get(keys[p], [])[:4]:
                c1 = keys[:p] + nbr + keys[p + 1 :]
                f1, _ = full_pinyin_dp_reach(c1)
                new_fwd = max((i for i, ok in enumerate(f1) if ok), default=0)
                if new_fwd > max_fwd + 1:
                    left_cands.append((new_fwd, dist, c1))
        left_cands.sort(key=lambda x: (-x[0], x[1]))
        for _, d1, c1 in left_cands[:3]:
            r_lo = max(0, min_bwd - 3)
            r_hi = min(len(c1), min_bwd + MAX_FULL_SYL_LEN)
            for p in range(r_lo, r_hi):
                for nbr, d2 in QWERTY_NEIGHBORS.get(c1[p], [])[:4]:
                    add(c1[:p] + nbr + c1[p + 1 :], d1 + d2 + 0.8, "sub2")

    # Prefer fewer syllables (avoids splitting 'fang' into 'fa'+'ng') + lower edit cost
    ranked = sorted(
        ((k, v[0], v[2]) for k, v in repairs.items()),
        key=lambda x: (repairs[x[0]][1], x[1], x[0]),
    )
    return ranked[:max_repairs]


def per_char_surprise(text: str, sylm: SylmRuntime) -> list[float]:
    """Compute per-character conditional log-prob logP(c_i | c_<i) via batched prefix scoring.

    In C++ (`sylm_engine.cc`), these exact per-token dot products are ALREADY computed inside
    `sylm_score_candidates` at zero extra cost; here we read them out in one batched Trie-GEMM call.
    """
    n = len(text)
    if n == 0:
        return []
    prefixes = [text[: i + 1] for i in range(n)]
    cum = sylm.score(prefixes)
    return [cum[0]] + [cum[i] - cum[i - 1] for i in range(1, n)]


def generate_localized_soft_repairs(
    keys: str,
    layout: str,
    focus_syll_indices: list[int],
    max_repairs: int = 14,
) -> list[tuple[str, float, str]]:
    """Generate 1-edit valid-parse repairs strictly localized around high-surprise syllable indices."""
    repairs: dict[str, tuple[float, str]] = {}

    if layout == "flypy":
        n_units = len(keys) // 2
        target_idxs = sorted({
            idx + d for idx in focus_syll_indices for d in (-1, 0, 1) if 0 <= idx + d < n_units
        })
        for u_idx in target_idxs:
            pos = u_idx * 2
            chunk = keys[pos : pos + 2]
            for off in (0, 1):
                p = pos + off
                for nbr, dist in QWERTY_NEIGHBORS.get(keys[p], []):
                    if dist > 1.25:
                        continue
                    new_chunk = (nbr + chunk[1]) if off == 0 else (chunk[0] + nbr)
                    if new_chunk in VALID_FLYPY_CODES and new_chunk != chunk:
                        cand = keys[:p] + nbr + keys[p + 1 :]
                        prev = repairs.get(cand)
                        if prev is None or dist < prev[0]:
                            repairs[cand] = (dist, "soft_sub")
            if chunk[0] != chunk[1] and (chunk[1] + chunk[0]) in VALID_FLYPY_CODES:
                cand = keys[:pos] + chunk[1] + chunk[0] + keys[pos + 2 :]
                repairs.setdefault(cand, (1.05, "soft_swap"))
            if pos + 3 < len(keys) and keys[pos + 1] != keys[pos + 2]:
                c1 = keys[pos] + keys[pos + 2]
                c2 = keys[pos + 1] + keys[pos + 3]
                if c1 in VALID_FLYPY_CODES and c2 in VALID_FLYPY_CODES:
                    cand = keys[: pos + 1] + keys[pos + 2] + keys[pos + 1] + keys[pos + 3 :]
                    repairs.setdefault(cand, (1.08, "soft_xswap"))
    else:
        spans = best_syllable_spans_full(keys)
        n_units = len(spans)
        target_idxs = sorted({
            idx + d for idx in focus_syll_indices for d in (-1, 0, 1) if 0 <= idx + d < n_units
        })
        for u_idx in target_idxs:
            s, e = spans[u_idx]
            syl = keys[s:e]
            for off in range(len(syl)):
                p = s + off
                for nbr, dist in QWERTY_NEIGHBORS.get(keys[p], []):
                    if dist > 1.25:
                        continue
                    new_syl = syl[:off] + nbr + syl[off + 1 :]
                    if new_syl in VALID_FULL_SYLS and new_syl != syl:
                        cand = keys[:p] + nbr + keys[p + 1 :]
                        prev = repairs.get(cand)
                        if prev is None or dist < prev[0]:
                            repairs[cand] = (dist, "soft_sub")
            if len(syl) <= 5:
                for off in range(1, len(syl) + 1):
                    for ch in "hiaeoug":
                        new_syl = syl[:off] + ch + syl[off:]
                        if new_syl in VALID_FULL_SYLS:
                            cand = keys[:s] + new_syl + keys[e:]
                            repairs.setdefault(cand, (1.25, "soft_ins"))
            for p in range(max(0, s - 1), min(len(keys) - 1, e)):
                if keys[p] != keys[p + 1]:
                    cand = keys[:p] + keys[p + 1] + keys[p] + keys[p + 2 :]
                    if has_clean_parse(cand, "full_pinyin") and cand != keys:
                        repairs.setdefault(cand, (1.08, "soft_swap"))

    ranked = sorted(((k, v[0], v[1]) for k, v in repairs.items()), key=lambda x: (x[1], x[0]))
    return ranked[:max_repairs]


# ------------------------------------------------------------------------------
# 4. Evaluation Engine & Metrics
# ------------------------------------------------------------------------------
def edit_distance_chars(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def full_span_candidates(cands: list[str]) -> list[str]:
    """Mirror SongyanLmFilter's span-grouping invariant: only rerank candidates matching the top span length.

    Rime's candidate list yields full-sentence candidates first, followed by shorter prefix words and
    single characters. Scoring unnormalized log-probs across different lengths would always pick
    1-character fallbacks over full sentences!
    """
    if not cands:
        return []
    top_len = len(cands[0])
    # All candidates in the same full-span group have the same Hanzi length as cands[0]
    # (or within the contiguous prefix of full-span sentences at the top of Rime's list).
    same_span = [c for c in cands if len(c) == top_len]
    return same_span if same_span else cands[:1]


def rerank_with_sylm(cands: list[str], sylm: SylmRuntime) -> list[tuple[str, float, float]]:
    """Mirror SongyanLmFilter's rerank scoring strictly within the top full-span group."""
    span_cands = full_span_candidates(cands)
    if not span_cands:
        return []
    lm_scores = sylm.score(span_cands)
    scored = []
    for rank, (c, lm) in enumerate(zip(span_cands, lm_scores)):
        blended = lm - 0.15 * rank
        scored.append((c, blended, lm))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def stage_unified_rime_workspace(zip_path: Path, dst: Path) -> None:
    """Extract songyan-pinyin once and create exact + enable_correction companion schemas."""
    dst.mkdir(parents=True, exist_ok=True)
    if not (dst / "songyan_pinyin.schema.yaml").is_file():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dst)

    # Create _corr companion schemas (same dict/prism, enable_correction: true)
    for base_id in ("songyan_pinyin", "songyan_flypy"):
        src_text = (dst / f"{base_id}.schema.yaml").read_text(encoding="utf-8")
        corr_id = f"{base_id}_corr"
        corr_text = src_text.replace(f"schema_id: {base_id}", f"schema_id: {corr_id}", 1)
        (dst / f"{corr_id}.schema.yaml").write_text(corr_text, encoding="utf-8")

        (dst / f"{base_id}.custom.yaml").write_text(
            "patch:\n"
            "  translator/enable_correction: false\n"
            "  translator/max_sentences: 16\n"
            "  translator/enable_user_dict: false\n",
            encoding="utf-8",
        )
        (dst / f"{corr_id}.custom.yaml").write_text(
            "patch:\n"
            "  translator/enable_correction: true\n"
            "  translator/max_sentences: 16\n"
            "  translator/enable_user_dict: false\n",
            encoding="utf-8",
        )

    # Ensure default.custom.yaml registers all 4 schemas
    (dst / "default.custom.yaml").write_text(
        "patch:\n"
        "  schema_list:\n"
        "    - schema: songyan_pinyin\n"
        "    - schema: songyan_pinyin_corr\n"
        "    - schema: songyan_flypy\n"
        "    - schema: songyan_flypy_corr\n",
        encoding="utf-8",
    )


def summarize_records(records: list[dict], baseline_exact_ids: set[str] | None = None) -> dict:
    n = len(records)
    if n == 0:
        return {}
    top1 = sum(1 for r in records if r["top1_ok"])
    top5 = sum(1 for r in records if r["top5_ok"])
    tot_edits = sum(r["cer_edits"] for r in records)
    tot_chars = sum(r["ref_chars"] for r in records)
    lats = [r["ms"] for r in records]
    lats_sorted = sorted(lats)
    p95 = lats_sorted[min(n - 1, int(0.95 * n))]
    res = {
        "n": n,
        "top1": top1,
        "top1_pct": round(top1 / n * 100, 1),
        "top5": top5,
        "top5_pct": round(top5 / n * 100, 1),
        "cer_pct": round(tot_edits / max(1, tot_chars) * 100, 2),
        "mean_ms": round(statistics.mean(lats), 2),
        "p95_ms": round(p95, 2),
        "triggered": sum(1 for r in records if r.get("triggered")),
        "overrode": sum(1 for r in records if r.get("overrode")),
        "oracle_key_hit": sum(1 for r in records if r.get("oracle_key_hit")),
    }
    if baseline_exact_ids is not None:
        hijacked = sum(1 for r in records if r["id"] in baseline_exact_ids and not r["top1_ok"])
        res["hijacked"] = hijacked
        res["hijack_pct"] = round(hijacked / max(1, len(baseline_exact_ids)) * 100, 2)
    return res


def build_neighbor_allowed_for_unit(
    unit: str,
    layout: str,
    unit_chars: dict[str, str],
    nbr_penalty_scale: float = 2.6,
    max_nbr_dist: float = 1.25,
) -> tuple[str, list[float], set[str]]:
    """Build (allowed_chars_str, per_char_penalties, exact_char_set) for one syllable/flypy unit."""
    exact_s = unit_chars.get(unit, "")
    char_pen: dict[str, float] = {}
    exact_set: set[str] = set()
    for ch in exact_s:
        char_pen[ch] = 0.0
        exact_set.add(ch)

    valid_set = VALID_FLYPY_CODES if layout == "flypy" else VALID_FULL_SYLS
    # Add 1-edit QWERTY neighbor syllables with distance-scaled log penalty
    for off, orig_ch in enumerate(unit):
        for nbr, dist in QWERTY_NEIGHBORS.get(orig_ch, []):
            if dist > max_nbr_dist:
                continue
            cand_u = unit[:off] + nbr + unit[off + 1 :]
            if cand_u == unit or cand_u not in valid_set:
                continue
            pen = -nbr_penalty_scale * dist
            for ch in unit_chars.get(cand_u, "")[:24]:
                if ch not in char_pen or pen > char_pen[ch]:
                    char_pen[ch] = pen
    # Also allow intra-unit transposition (e.g. flypy 'qy' <-> 'yq', full 'ni' <-> 'in')
    for off in range(len(unit) - 1):
        if unit[off] != unit[off + 1]:
            cand_u = unit[:off] + unit[off + 1] + unit[off] + unit[off + 2 :]
            if cand_u in valid_set:
                pen = -nbr_penalty_scale * 1.05
                for ch in unit_chars.get(cand_u, "")[:24]:
                    if ch not in char_pen or pen > char_pen[ch]:
                        char_pen[ch] = pen

    chars = list(char_pen.keys())
    pens = [char_pen[c] for c in chars]
    return "".join(chars), pens, exact_set


def run_layout(
    layout: str,
    schema_id: str,
    splits: dict[str, list[dict]],
    rime: RimeSession,
    sylm: SylmRuntime,
    full_chars: dict[str, str],
    flypy_chars: dict[str, str],
    flypy_logfreq: dict[str, float],
) -> dict:
    print(f"\n================ {layout} ({schema_id}) ================", flush=True)
    unit_chars = flypy_chars if layout == "flypy" else full_chars

    all_cases: list[tuple[str, dict]] = []
    for cat, items in splits.items():
        for it in items:
            all_cases.append((cat, it))

    results: dict[str, dict[str, list[dict]]] = {
        sys_name: defaultdict(list) for sys_name in ("S0", "S1", "S2", "S3", "S4a", "S4c", "S5")
    }
    sample_errors: dict[str, list[dict]] = defaultdict(list)

    # --- Phase 1: Exact librime schema (S0, S1, S4a, S4c, S5) ---
    rime.select_schema(schema_id)

    # Surgical Tier-3 (Mode 5a + Mode 5b) hyperparameters:
    # - Triggers ONLY when Mode 5a (0.003 ms cache read) detects a sharp per-char surprise spike
    # - Single-penalty calibration: neighbor chars already pay -2.6*dist inside beam search, so
    #   requiring +2.2 nats on top = ~4.8 nats (~120x) net LM advantage without double-penalizing.
    PATCH_SPIKE_THRESH = -6.8 if layout == "full_pinyin" else -6.6
    HARD_EDIT_PENALTY = 1.2
    HOMOPHONE_MARGIN = 1.5
    TYPO_PATCH_MARGIN = 2.2

    for idx, (cat, item) in enumerate(all_cases):
        ref = item["text"]
        keys = item["noisy_keys"]
        clean_keys = item["clean_keys"]

        # S0: raw librime exact
        t0 = time.perf_counter()
        cands_exact, _ = rime.decode(keys, max_cands=16)
        dt_s0 = (time.perf_counter() - t0) * 1000.0
        top1_s0 = cands_exact[0] if cands_exact else ""
        results["S0"][cat].append({
            "id": item["id"],
            "top1_ok": top1_s0 == ref,
            "top5_ok": ref in cands_exact[:5],
            "cer_edits": edit_distance_chars(top1_s0, ref),
            "ref_chars": len(ref),
            "ms": dt_s0,
        })

        # S1: librime exact + .sylm 30M rerank
        t1 = time.perf_counter()
        ranked_s1 = rerank_with_sylm(cands_exact, sylm)
        dt_s1 = dt_s0 + (time.perf_counter() - t1) * 1000.0
        cands_s1 = [x[0] for x in ranked_s1]
        top1_s1 = cands_s1[0] if cands_s1 else ""
        lm_s1 = ranked_s1[0][2] if ranked_s1 else -1e9
        avg_lm_s1 = lm_s1 / max(1, len(top1_s1))
        results["S1"][cat].append({
            "id": item["id"],
            "top1_ok": top1_s1 == ref,
            "top5_ok": ref in cands_s1[:5],
            "cer_edits": edit_distance_chars(top1_s1, ref),
            "ref_chars": len(ref),
            "ms": dt_s1,
            "avg_lm": round(avg_lm_s1, 3),
        })

        # S4a: Hard-Gated Local Typo Fallback (ONLY triggers when !has_clean_parse)
        # Because !has_clean_parse means exact Rime either truncated the input (flypy) or fell back
        # to single-letter abbrev hacks (full_pinyin), ANY clean full-parse repair is structurally
        # superior — rank repairs strictly by total LM score (adjusted by edit cost), never letting
        # a 2-char truncated prefix or abbrev-hacked fragment block a complete repair!
        t4a = time.perf_counter()
        clean_ok = has_clean_parse(keys, layout)
        cands_s4a = list(cands_s1)
        overrode_4a = False
        oracle_hit_4a = False
        if not clean_ok:
            repairs = (
                generate_broken_repairs_flypy(keys, max_repairs=12, flypy_logfreq=flypy_logfreq)
                if layout == "flypy"
                else generate_broken_repairs_full(keys, max_repairs=10)
            )
            oracle_hit_4a = any(rk == clean_keys for rk, _, _ in repairs)
            pool_map: dict[str, tuple[float, int]] = {}
            for rk, cost, _ in repairs:
                rcands, _ = rime.decode(rk, max_cands=8)
                for rc in full_span_candidates(rcands)[:3]:
                    prev = pool_map.get(rc)
                    if prev is None or cost < prev[0]:
                        pool_map[rc] = (cost, len(rk))
            if pool_map:
                rep_texts = list(pool_map.keys())
                rep_lms = sylm.score(rep_texts)
                # Rank repairs by length-adjusted score so repairs of slightly different syllable
                # counts (e.g. deletion vs substitution) compare fairly
                best_rep_list = []
                for txt, lm in zip(rep_texts, rep_lms):
                    cost = pool_map[txt][0]
                    # Prefer candidates whose avg log-prob is high while preserving full coverage
                    score = lm / max(1, len(txt)) - (HARD_EDIT_PENALTY * cost) / max(1, len(txt))
                    best_rep_list.append((txt, score, lm))
                best_rep_list.sort(key=lambda x: x[1], reverse=True)
                if best_rep_list:
                    overrode_4a = True
                    merged = [x[0] for x in best_rep_list] + [c for c in cands_s1 if c not in pool_map]
                    cands_s4a = merged
        dt_s4a = dt_s1 + (time.perf_counter() - t4a) * 1000.0
        top1_s4a = cands_s4a[0] if cands_s4a else ""
        results["S4a"][cat].append({
            "id": item["id"],
            "top1_ok": top1_s4a == ref,
            "top5_ok": ref in cands_s4a[:5],
            "cer_edits": edit_distance_chars(top1_s4a, ref),
            "ref_chars": len(ref),
            "ms": dt_s4a,
            "triggered": not clean_ok,
            "overrode": overrode_4a,
            "oracle_key_hit": oracle_hit_4a,
        })

        # S4c: Hard-Gate + C++ Mode 5a (0.003 ms token_profile) + Mode 5b (3 ms sylm_patch_span)
        # Unified Surgical Local Tier-3: handles BOTH hard homophones (exact chars, pen=0) AND
        # neighbor-key valid-syllable collisions (neighbor chars, pen=-2.6*dist) in ONE ~3ms call!
        t4c = time.perf_counter()
        cands_s4c = list(cands_s4a)
        trig_4c = not clean_ok
        overrode_4c = overrode_4a
        oracle_hit_4c = oracle_hit_4a
        if clean_ok and 2 <= len(top1_s1) <= 24:
            # Align syllable/flypy units with top1_s1 characters
            if layout == "flypy":
                units = [keys[i : i + 2] for i in range(0, len(keys), 2)]
            else:
                spans = best_syllable_spans_full(keys)
                units = [keys[s:e] for s, e in spans]

            if len(units) == len(top1_s1):
                prof = sylm.token_profile(top1_s1)  # 0.003 ms cache read!
                if len(prof) == len(top1_s1):
                    worst_idx = min(range(len(prof)), key=lambda i: prof[i])
                    if prof[worst_idx] < PATCH_SPIKE_THRESH:
                        trig_4c = True
                        # Choose a tight 2-char (or 3-char if adjacent also spikes) surgical window:
                        # [worst_idx-1, worst_idx+1) covers BOTH the wrong char AND the char after it!
                        n_ch = len(top1_s1)
                        w_start = max(0, worst_idx - 1)
                        w_end = min(n_ch, worst_idx + 1)
                        if w_end - w_start < 2:
                            w_end = min(n_ch, w_start + 2)
                        if w_end < n_ch and prof[w_end] < PATCH_SPIKE_THRESH + 0.8:
                            w_end = min(n_ch, w_end + 1)

                        prefix_s = top1_s1[:w_start]
                        suffix_s = top1_s1[w_end:]
                        allow_strs: list[str] = []
                        allow_pens: list[list[float]] = []
                        exact_sets: list[set[str]] = []
                        ok_allow = True
                        for pos_i in range(w_start, w_end):
                            astr, apens, eset = build_neighbor_allowed_for_unit(
                                units[pos_i], layout, unit_chars, nbr_penalty_scale=2.6
                            )
                            if not astr:
                                ok_allow = False
                                break
                            allow_strs.append(astr)
                            allow_pens.append(apens)
                            exact_sets.append(eset)

                        if ok_allow:
                            hyps = sylm.patch_span(
                                prefix_s, allow_strs, allow_pens, suffix_s, beam_width=5, top_k=4
                            )
                            oracle_hit_4c = any(h[0] == ref for h in hyps)
                            if hyps and hyps[0][0] != top1_s1:
                                best_txt, best_sc = hyps[0]
                                # Distinguish pure exact-syllable homophone Tier-3 vs neighbor typo edit
                                used_neighbor = any(
                                    best_txt[w_start + k] not in exact_sets[k]
                                    for k in range(w_end - w_start)
                                )
                                req_margin = TYPO_PATCH_MARGIN if used_neighbor else HOMOPHONE_MARGIN
                                if best_sc > lm_s1 + req_margin:
                                    overrode_4c = True
                                    cands_s4c = [h[0] for h in hyps] + [
                                        c for c in cands_s1 if all(c != h[0] for h in hyps)
                                    ]
        dt_s4c = dt_s4a + (time.perf_counter() - t4c) * 1000.0
        top1_s4c = cands_s4c[0] if cands_s4c else ""
        results["S4c"][cat].append({
            "id": item["id"],
            "top1_ok": top1_s4c == ref,
            "top5_ok": ref in cands_s4c[:5],
            "cer_edits": edit_distance_chars(top1_s4c, ref),
            "ref_chars": len(ref),
            "ms": dt_s4c,
            "triggered": trig_4c,
            "overrode": overrode_4c,
            "oracle_key_hit": oracle_hit_4c,
        })

        # Capture instructive error samples for S4c
        if cat == "clean_guard" and top1_s1 == ref and top1_s4c != ref and len(sample_errors["s4c_hijack"]) < 8:
            sample_errors["s4c_hijack"].append({"ref": ref, "keys": keys, "s4c": top1_s4c, "avg_lm": round(avg_lm_s1, 2)})
        if cat != "clean_guard" and top1_s4c != ref and len(sample_errors[f"s4c_miss_{cat}"]) < 5:
            sample_errors[f"s4c_miss_{cat}"].append({
                "ref": ref,
                "clean": clean_keys,
                "noisy": keys,
                "s1": top1_s1,
                "s4c": top1_s4c,
                "clean_parse": clean_ok,
                "avg_lm": round(avg_lm_s1, 2),
                "oracle_hit": oracle_hit_4c,
            })

        # S5: Oracle Upper Bound (S1 on clean_keys)
        if cat == "clean_guard":
            results["S5"][cat].append(results["S1"][cat][-1])
        else:
            t5 = time.perf_counter()
            cands_cln, _ = rime.decode(clean_keys, max_cands=16)
            ranked_s5 = rerank_with_sylm(cands_cln, sylm)
            dt_s5 = (time.perf_counter() - t5) * 1000.0
            cands_s5 = [x[0] for x in ranked_s5]
            top1_s5 = cands_s5[0] if cands_s5 else ""
            results["S5"][cat].append({
                "id": item["id"],
                "top1_ok": top1_s5 == ref,
                "top5_ok": ref in cands_s5[:5],
                "cer_edits": edit_distance_chars(top1_s5, ref),
                "ref_chars": len(ref),
                "ms": dt_s5,
            })

        if (idx + 1) % 150 == 0 or idx + 1 == len(all_cases):
            print(f"  [exact engine] {idx + 1}/{len(all_cases)} cases done", flush=True)

    # --- Phase 2: librime enable_correction=true companion schema (S2, S3) ---
    rime.select_schema(f"{schema_id}_corr")
    for idx, (cat, item) in enumerate(all_cases):
        ref = item["text"]
        keys = item["noisy_keys"]

        t2 = time.perf_counter()
        cands_c, _ = rime.decode(keys, max_cands=16)
        dt_s2 = (time.perf_counter() - t2) * 1000.0
        top1_s2 = cands_c[0] if cands_c else ""
        results["S2"][cat].append({
            "id": item["id"],
            "top1_ok": top1_s2 == ref,
            "top5_ok": ref in cands_c[:5],
            "cer_edits": edit_distance_chars(top1_s2, ref),
            "ref_chars": len(ref),
            "ms": dt_s2,
        })

        t3 = time.perf_counter()
        ranked_s3 = rerank_with_sylm(cands_c, sylm)
        dt_s3 = dt_s2 + (time.perf_counter() - t3) * 1000.0
        cands_s3 = [x[0] for x in ranked_s3]
        top1_s3 = cands_s3[0] if cands_s3 else ""
        results["S3"][cat].append({
            "id": item["id"],
            "top1_ok": top1_s3 == ref,
            "top5_ok": ref in cands_s3[:5],
            "cer_edits": edit_distance_chars(top1_s3, ref),
            "ref_chars": len(ref),
            "ms": dt_s3,
        })

        if (idx + 1) % 150 == 0 or idx + 1 == len(all_cases):
            print(f"  [corr  engine] {idx + 1}/{len(all_cases)} cases done", flush=True)

    # Summarize all metrics
    s1_clean_ok_ids = {r["id"] for r in results["S1"]["clean_guard"] if r["top1_ok"]}
    summary: dict[str, dict[str, dict]] = {}
    for sys_name in ("S0", "S1", "S2", "S3", "S4a", "S4c", "S5"):
        summary[sys_name] = {}
        typo_all = []
        for cat in splits:
            recs = results[sys_name][cat]
            summary[sys_name][cat] = summarize_records(
                recs, baseline_exact_ids=s1_clean_ok_ids if cat == "clean_guard" else None
            )
            if cat != "clean_guard":
                typo_all.extend(recs)
        summary[sys_name]["typo_ALL"] = summarize_records(typo_all)

    # Pretty print compact comparison table
    cats_order = ["clean_guard", "typo_ALL"] + [c for c in splits if c != "clean_guard"]
    hdr = f"{'Split':18s} | {'S0(Rime)':10s} | {'S1(Prod)':10s} | {'S2(RC)':10s} | {'S3(RC+LM)':10s} | {'S4a(Hard)':10s} | {'S4c(Patch)':10s} | {'S5(Oracl)':10s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for cat in cats_order:
        row = f"{cat:18s}"
        for sys_name in ("S0", "S1", "S2", "S3", "S4a", "S4c", "S5"):
            m = summary[sys_name][cat]
            row += f" | {m['top1_pct']:5.1f}%/{m['cer_pct']:4.1f}"
        print(row)
    print("\nLatency (mean / p95 ms) & Clean Hijack:")
    for sys_name in ("S0", "S1", "S2", "S3", "S4a", "S4c"):
        mc = summary[sys_name]["clean_guard"]
        mt = summary[sys_name]["typo_ALL"]
        print(
            f"  {sys_name:4s}: clean {mc['mean_ms']:5.2f}/{mc['p95_ms']:5.2f} ms "
            f"(hijack={mc.get('hijacked', 0)}/{len(s1_clean_ok_ids)} = {mc.get('hijack_pct', 0):.2f}%) | "
            f"typo {mt['mean_ms']:5.2f}/{mt['p95_ms']:5.2f} ms "
            f"(trig={mt['triggered']}/{mt['n']}, overrode={mt['overrode']}, hit={mt['oracle_key_hit']})"
        )

    return {"summary": summary, "sample_errors": dict(sample_errors)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=BENCH_PATH)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--sylm-lib", type=Path, default=DEFAULT_SYLM_LIB)
    ap.add_argument("--scheme-zip", type=Path, default=DEFAULT_SCHEME_ZIP)
    ap.add_argument("--out", type=Path, default=ROOT / ".local" / "typo_bench_report.json")
    ap.add_argument("--layouts", nargs="+", default=["full_pinyin", "flypy"])
    args = ap.parse_args()

    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    sylm = SylmRuntime(args.sylm_lib, args.model)
    work_root = ROOT / ".scratch" / "typo_bench_rime_v105"
    print(f"[stage] Deploying unified songyan-pinyin v1.0.5 workspace at {work_root}...", flush=True)
    stage_unified_rime_workspace(args.scheme_zip, work_root)
    full_chars, flypy_chars, flypy_logfreq = load_syllable_char_tables(
        work_root / "dicts" / "songyan_base.dict.yaml"
    )
    print(f"[stage] Loaded char tables: full={len(full_chars)} syls, flypy={len(flypy_chars)} codes", flush=True)
    rime = RimeSession(work_root)

    schema_map = {"full_pinyin": "songyan_pinyin", "flypy": "songyan_flypy"}
    report = {
        "model": str(args.model),
        "scheme_zip": str(args.scheme_zip),
        "benchmark": str(args.bench),
        "layouts": {},
    }
    try:
        for layout in args.layouts:
            report["layouts"][layout] = run_layout(
                layout=layout,
                schema_id=schema_map[layout],
                splits=bench["splits"][layout],
                rime=rime,
                sylm=sylm,
                full_chars=full_chars,
                flypy_chars=flypy_chars,
                flypy_logfreq=flypy_logfreq,
            )
    finally:
        rime.close()
        sylm.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full JSON report to {args.out}")


if __name__ == "__main__":
    main()
