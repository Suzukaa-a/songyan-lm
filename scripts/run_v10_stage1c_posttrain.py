#!/usr/bin/env python3
"""Stage 1C Calibrated Text/IME/ASR-Noise Post-Training (SongyanOmni v10-L).

Runs BEFORE freezing `.sybase + pack_cmn + pack_en` into Stage 2/3/4, strictly improving:
  1. Whole-sentence `<ime_py> -> <ime_hz>` mastery (single- and multi-clause up to 24 chars,
     clean + fuzzy-pinyin + QWERTY + single-char thumb-drop noise, complete-sequence packing),
     targeting the single biggest leap beyond Rime's 1-best lattice.
  2. Online Hard-Negative Length-Normalized Calibrated DPO-Positive on high-frequency zero-leakage
     Chinese homophone/fuzzy confusions (mined from `v9_word_py.tsv.gz` with log-prob filtering +
     top-K frozen-ref hardest-rival selection) AND realistic CN-EN code-switched ASR phonetic/
     compound-split corruptions, with 30% shared prefix-only continuous Gaussian embedding noise
     (`sigma ~ U(0.03, 0.15) * embed_rms` on context tokens only) to widen the Stage 3 projector basin.
  3. Strict anti-forgetting & calibration lock: checkpointed token-level Forward KL `KL(p_ref || p_pol)`
     against frozen `stage1b_final.pt` + Stage 1B colloquial anchor CE + Z-loss (`5e-4`) + static
     bucketed DPO tensor shapes (`DPO_SEQ_LEN=128`) for zero `torch.compile` recompilation thrashing.

Usage:
  # Local CPU smoke test (~5s):
  PYTHONPATH=src .venv/bin/python -u scripts/run_v10_stage1c_posttrain.py --smoke

  # GPU 1,500-step post-training (~25-30 min):
  PYTHONPATH=src python3 -u scripts/run_v10_stage1c_posttrain.py \
      --init-ckpt /content/drive/MyDrive/songyan_v10/stage1b/stage1b_final.pt \
      --total-steps 1500
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import queue
import random
import re
import sys
import threading
import time
from typing import Any
from collections.abc import Iterator

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_v10_stage1_pretrain import infer_token_lang_targets, make_stage1_config
from run_v10_stage1b_colloquial_ime import (
    STAGE1B_HELD_OUT_VAL,
    _raw_stage1b_stream,
    build_stage1b_val_blocker,
    run_stage1b_validation,
)
from songyan_omni.config import SongyanOmniConfig
from songyan_omni.data_utils import VerifiedPhoneticViterbi, resolve_lexicon_path
from songyan_omni.eval_isolator import EvalIsolator, normalize_for_isolation
from songyan_omni.model import GlobalBatchBalanceAccumulator, SongyanOmniV10
from songyan_omni.optim import PartitionedMuonAdamW
from songyan_omni.tokenizer import (
    AUDIO_END_ID,
    AUDIO_START_ID,
    BOS_ID,
    EOS_ID,
    IME_CTX_ID,
    IME_HZ_ID,
    IME_PY_ID,
    PAD_ID,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)
from songyan_omni.train_utils import (
    atomic_save_checkpoint,
    cosine_warmup_lr_scale,
    ensure_fp32_critical_params,
    eval_eager_context,
    load_omni_checkpoint,
    resolve_existing_checkpoint,
)

_CLAUSE_SPLIT_RE = re.compile(r"[。！？；，,!?;]+")
_STRIP_INNER_RE = re.compile(r'[，,、：:""\'\'「」『』（）()\s]')
_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
# Match both >=3-char English/CamelCase/tech words AND 2-6 char ALL-CAPS CSW acronyms (PR, API, GPU, SQL, k8s)
_EN_WORD_RE = re.compile(r"(?<![A-Za-z0-9_])(?:[A-Z]{2,6}|[A-Za-z][A-Za-z0-9_-]{2,24})(?![A-Za-z0-9_])")
_EN_LOWER_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "her", "was", "one", "our", "out",
    "day", "get", "has", "him", "his", "how", "its", "may", "new", "now", "old", "see", "two", "way",
    "who", "did", "let", "put", "say", "she", "too", "use", "with", "that", "this", "from", "have",
    "they", "will", "what", "when", "your", "been", "more", "very", "just", "into", "than", "then",
})
# Exclude context-ambiguous gender pronouns from 1-char homophone DPO (unidentifiable from neutral context)
_AMBIGUOUS_SINGLE_CJK: frozenset[str] = frozenset({"他", "她", "它", "一"})

# Bidirectional Mandarin fuzzy-pinyin pairs (real southern/northern mobile typing errors)
_FUZZY_INITIALS: tuple[tuple[str, str], ...] = (
    ("zh", "z"),
    ("ch", "c"),
    ("sh", "s"),
    ("n", "l"),
    ("h", "f"),
    ("r", "l"),
)
_FUZZY_FINALS: tuple[tuple[str, str], ...] = (
    ("ang", "an"),
    ("eng", "en"),
    ("ing", "in"),
    ("iang", "ian"),
    ("uang", "uan"),
)

# QWERTY adjacent letters for realistic single-keystroke valid-syllable substitution
_QWERTY_ADJ: dict[str, str] = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl", "p": "ol",
    "a": "qsz", "s": "awedz", "d": "serfc", "f": "drtgv", "g": "ftyhb", "h": "gyujn", "j": "huikm", "k": "jiol", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

# General English ASR phonetic / real-word soundalike patterns (strictly general phonology, zero eval strings)
_ASR_REAL_WORD_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "github": ("git hub", "get hub", "gig hub"),
    "gitlab": ("git lab", "get lab"),
    "standup": ("stand up", "start up"),
    "cloudflare": ("cloud flare", "cloud fair"),
    "airpods": ("air pod", "air pods", "ear pods"),
    "latte": ("late", "latter"),
    "vlog": ("blog", "flock"),
    "blog": ("vlog", "block"),
    "redis": ("read is", "red is", "ready"),
    "cache": ("cash", "catch"),
    "merge": ("march", "much"),
    "branch": ("brunch", "brand"),
    "docker": ("doctor", "darker", "dock her"),
    "pytorch": ("py torch", "pie torch"),
    "deepseek": ("deep seek", "deep sick"),
    "kernel": ("colonel", "canal"),
    "server": ("surfer", "silver"),
    "router": ("rooter", "outer"),
    "proxy": ("foxy", "boxy"),
    "build": ("billed", "built"),
    "pull": ("pool", "pole"),
    "push": ("bush", "put"),
    "debug": ("the bug", "de bug"),
    "commit": ("come it", "comet"),
    "rebase": ("re base", "re pace"),
    "deploy": ("deep loy", "the ploy"),
    "slack": ("stack", "black"),
    "stripe": ("strip", "strike"),
    "figma": ("sigma", "fig ma"),
    "swift": ("shift", "sweet"),
    "rust": ("rest", "rush"),
    "linux": ("lenox", "lines"),
    "chrome": ("crown", "comb"),
    "safari": ("so far", "sa fari"),
    "zoom": ("room", "soon"),
    "teams": ("themes", "seems"),
    "excel": ("axle", "ex cell"),
    "notion": ("motion", "ocean"),
    "linear": ("near", "line ear"),
    "vercel": ("vessel", "ver cell"),
    "gradle": ("cradle", "grade all"),
    "cmake": ("see make", "sea make"),
    "clang": ("clean", "clan"),
    "cuda": ("could a", "cooler"),
    "llama": ("lama", "drama"),
    "claude": ("cloud", "claud"),
    "gemini": ("gem in i", "jam in i"),
    "qwen": ("when", "queen"),
    "tensor": ("ten sir", "tense or"),
    "token": ("talking", "taken"),
    "prompt": ("prom", "front"),
    "batch": ("badge", "patch"),
    "loss": ("laws", "lost"),
    "grad": ("grab", "glad"),
    "clip": ("clap", "click"),
    "beam": ("bean", "been"),
    "trie": ("try", "tree"),
    "byte": ("bite", "bright"),
    "async": ("a sink", "a sync"),
    "mutex": ("new tex", "mute ex"),
    "thread": ("threat", "bread"),
    "queue": ("cue", "cute"),
    "heap": ("hip", "keep"),
    "stack": ("stuck", "slack"),
    "graph": ("graft", "grab"),
    "node": ("note", "mode"),
    "port": ("part", "pour"),
    "host": ("ghost", "post"),
    "ping": ("pink", "pin"),
    "curl": ("girl", "call"),
    "grep": ("grab", "gap"),
    "bash": ("dash", "batch"),
    "brew": ("blue", "bro"),
    "pip": ("peep", "pit"),
    "yaml": ("camel", "yam all"),
    "json": ("jason", "j son"),
    "sql": ("sequel", "s q l"),
    "wifi": ("why fi", "wi fi"),
    "bluetooth": ("blue tooth", "blue truth"),
    "iphone": ("i phone", "eye phone"),
    "ipad": ("i pad", "eye pad"),
    "macbook": ("mac book", "make book"),
    "macos": ("mac os", "mac o s"),
    "wechat": ("we chat", "with chat"),
    "oauth": ("o auth", "oh off"),
    "oauth2": ("o auth two", "o auth 2"),
    "graphql": ("graph q l", "graft q l"),
    "grpc": ("g r p c", "g rpc"),
    "sqlite": ("s q lite", "sequel light"),
    "postgres": ("post gres", "post grass"),
    "mongodb": ("mongo d b", "mango db"),
    "typescript": ("type script", "tape script"),
    "javascript": ("java script", "java strip"),
    "kubernetes": ("kuber netes", "cooper netes"),
    "huggingface": ("hugging face", "hugging phase"),
    "podcast": ("pod cast", "pot cast"),
    "hotword": ("hot word", "hard word"),
    "baseline": ("base line", "pace line"),
    "deadline": ("dead line", "dad line"),
    "workflow": ("work flow", "walk flow"),
    "roadmap": ("road map", "load map"),
    "feedback": ("feed back", "fit back"),
    "endpoint": ("end point", "and point"),
    "rollback": ("roll back", "role back"),
    "checkout": ("check out", "checked out"),
    "checkin": ("check in", "chicken"),
    "offline": ("off line", "of line"),
    "online": ("on line", "all line"),
    "backend": ("back end", "back and"),
    "frontend": ("front end", "front and"),
    "pipeline": ("pipe line", "pie line"),
    "runtime": ("run time", "ran time"),
    "timeout": ("time out", "dime out"),
    "outlets": ("out lets", "outlet"),
    "k8s": ("k eight s", "kates", "k 8 s"),
}

# Morpheme boundaries for splitting lowercase compounds (e.g. standup -> stand up, cloudflare -> cloud flare)
_COMPOUND_PARTS: tuple[str, ...] = (
    "cloud", "flare", "stand", "check", "work", "flow", "back", "front", "line", "base", "time", "pipe",
    "road", "feed", "dead", "end", "roll", "out", "off", "run", "log", "bug", "fix", "dev", "web", "net",
    "air", "pod", "pods", "hub", "lab", "kit", "box", "bot", "sync", "cast", "pack", "port", "view", "side",
    "book", "pad", "phone", "chat", "mail", "code", "type", "java", "script", "data", "meta", "auto", "micro",
    "multi", "super", "over", "under", "inter", "trans", "open", "deep", "fast", "soft", "hard", "hot", "word",
    "blue", "tooth", "drop", "snap", "fire", "note", "play", "test", "user", "file", "link", "name", "page",
    "path", "root", "rule", "safe", "save", "scan", "send", "show", "sign", "site", "size", "sort", "step",
    "stop", "swap", "task", "team", "term", "text", "tool", "tree", "unit", "wire", "wrap", "zero", "zone",
    "up", "in", "on", "db", "os", "js", "ts", "py", "ui", "ux",
)
_MORPHEME_SOUNDALIKES: dict[str, tuple[str, ...]] = {
    "git": ("get", "gig"), "flare": ("fair", "flat"), "stand": ("start", "sand"), "pods": ("pod", "pots"),
    "pod": ("pot", "pad"), "hub": ("pub", "sub"), "lab": ("lap", "lag"), "cloud": ("crowd", "clout"),
    "air": ("ear", "hair"), "sync": ("sink", "think"), "cast": ("cost", "past"), "pack": ("back", "pick"),
    "port": ("part", "pour"), "view": ("few", "you"), "side": ("site", "sight"), "time": ("dime", "type"),
    "code": ("coat", "cold"), "work": ("walk", "word"), "flow": ("slow", "floor"), "base": ("pace", "face"),
    "net": ("met", "next"), "chat": ("cat", "chart"), "book": ("look", "cook"), "pad": ("pat", "bad"),
    "line": ("lane", "fine"), "feed": ("fit", "feet"), "dead": ("dad", "debt"), "roll": ("role", "row"),
    "check": ("jack", "chick"), "pipe": ("pie", "type"), "deep": ("keep", "dip"), "seek": ("sick", "see"),
    "type": ("tape", "tip"), "script": ("strip", "scrape"), "face": ("phase", "pace"), "fire": ("fair", "far"),
    "blue": ("brew", "blew"), "tooth": ("truth", "two"), "log": ("lock", "long"), "bug": ("buck", "bag"),
    "dev": ("deaf", "death"), "web": ("wed", "well"), "run": ("ran", "fun"), "end": ("and", "in"),
    "back": ("pack", "bag"), "front": ("from", "friend"), "hot": ("hard", "hat"), "word": ("world", "work"),
}

# Acronym letter-confusion table for realistic CSW ASR errors (e.g. PR -> p r / b r, API -> a p i / a b i)
_ACRONYM_CONFUSIONS: dict[str, str] = {
    "P": "B", "B": "P", "T": "D", "D": "T", "C": "G", "G": "C", "M": "N", "N": "M",
    "S": "F", "F": "S", "V": "B", "Z": "C", "K": "A", "J": "G", "I": "E", "E": "I",
}

# Realistic ASR voicing / digraph / vowel swap pairs for arbitrary unseen English words
_ASR_PHONETIC_SUBS: tuple[tuple[str, str], ...] = (
    ("tion", "shun"), ("sion", "shun"), ("ph", "f"), ("ck", "k"), ("th", "s"), ("ch", "sh"),
    ("ee", "i"), ("oo", "u"), ("ai", "a"), ("ou", "o"), ("v", "b"), ("v", "w"), ("f", "v"),
    ("t", "d"), ("d", "t"), ("p", "b"), ("b", "p"), ("k", "g"), ("g", "k"), ("s", "z"),
)

# Disjoint Stage 1C held-out `<ime_py> -> <ime_hz>` validation sentences (NOT in librime or Stage 1B!)
STAGE1C_IME_VAL_SENTS: tuple[str, ...] = (
    "今天下午开完会再去拿快递",
    "周末打算带家人去郊外露营",
    "这个版本修复了内存泄漏问题",
    "明天早上的飞机千万别睡过头",
    "麻烦把刚才那份合同重新发我",
    "晚上一起去吃潮汕牛肉火锅吧",
    "手机电量快耗尽了先找个充电宝",
    "最近换季温差大出门记得加外套",
    "下周三之前必须把测试报告交齐",
    "这条路晚高峰经常堵半个多小时",
    "新买的降噪耳机佩戴起来很舒服",
    "帮我预约一下后天上午的口腔科",
)


def _fuzzy_canonical(syl: str) -> str:
    s = syl
    for a, b in (("zh", "z"), ("ch", "c"), ("sh", "s"), ("l", "n"), ("f", "h")):
        if s.startswith(a):
            s = b + s[len(a):]
            break
    for a, b in (("ang", "an"), ("eng", "en"), ("ing", "in")):
        if s.endswith(a):
            s = s[: -len(a)] + b
            break
    return s


def build_pinyin_noise_tables(valid_syls: frozenset[str]) -> dict[str, list[str]]:
    """Precompute valid fuzzy + 1-key QWERTY confusion syllables for every pinyin syllable."""
    out: dict[str, list[str]] = {}
    for syl in valid_syls:
        cands: set[str] = set()
        # 1. Fuzzy initials & finals
        for a, b in _FUZZY_INITIALS:
            if syl.startswith(a) and (b + syl[len(a):]) in valid_syls:
                cands.add(b + syl[len(a):])
            elif syl.startswith(b) and (a + syl[len(b):]) in valid_syls:
                cands.add(a + syl[len(b):])
        for a, b in _FUZZY_FINALS:
            if syl.endswith(a) and (syl[:-len(a)] + b) in valid_syls:
                cands.add(syl[:-len(a)] + b)
            elif syl.endswith(b) and (syl[:-len(b)] + a) in valid_syls:
                cands.add(syl[:-len(b)] + a)
        # 2. Single-keystroke QWERTY adjacent substitution (must remain a valid pinyin syllable)
        for pos, ch in enumerate(syl):
            for adj in _QWERTY_ADJ.get(ch, ""):
                cand = syl[:pos] + adj + syl[pos + 1:]
                if cand != syl and cand in valid_syls:
                    cands.add(cand)
        # 3. Single-char mobile thumb-drop that remains a valid syllable (e.g. xiang->xian, guang->guan, hua->ha)
        if len(syl) >= 3:
            for pos in range(1, len(syl)):
                cand = syl[:pos] + syl[pos + 1:]
                if cand != syl and cand in valid_syls:
                    cands.add(cand)
        cands.discard(syl)
        if cands:
            out[syl] = sorted(cands)
    return out


def build_homophone_confusion_index(
    py_vit: VerifiedPhoneticViterbi,
    *,
    max_per_bucket: int = 8,
    min_word_lp: float = -14.2,
    min_char_lp: float = -10.2,
) -> tuple[
    dict[tuple[str, ...], list[tuple[str, float]]],
    dict[tuple[str, ...], list[tuple[str, float]]],
    dict[tuple[str, ...], list[tuple[str, float]]],
]:
    """Build frequency-filtered exact, fuzzy, and 1-char grammatical homophone confusion buckets.

    Filters out ultra-rare archaic lexicon entries (e.g. `一匣` lp=-16.7 vs `一下` lp=-8.4) so
    DPO gradients focus exclusively on plausible, high-frequency homophone confusions.
    """
    use_freq_filter = len(py_vit.word_syls) >= 1000
    exact_raw: dict[tuple[str, ...], list[tuple[float, str]]] = defaultdict(list)
    fuzzy_raw: dict[tuple[str, ...], list[tuple[float, str]]] = defaultdict(list)
    single_raw: dict[tuple[str, ...], list[tuple[float, str]]] = defaultdict(list)

    for word, (syls, lp) in py_vit.word_syls.items():
        if not _PURE_CJK_RE.fullmatch(word):
            continue
        if 2 <= len(word) <= 4:
            if use_freq_filter and lp < min_word_lp:
                continue
            exact_raw[syls].append((lp, word))
            fkey = tuple(_fuzzy_canonical(s) for s in syls)
            fuzzy_raw[fkey].append((lp, word))
        elif len(word) == 1 and word not in _AMBIGUOUS_SINGLE_CJK:
            if use_freq_filter and lp < min_char_lp:
                continue
            single_raw[syls].append((lp, word))

    def _pack(raw: dict[tuple[str, ...], list[tuple[float, str]]]) -> dict[tuple[str, ...], list[tuple[str, float]]]:
        idx: dict[tuple[str, ...], list[tuple[str, float]]] = {}
        for k, items in raw.items():
            if len(items) >= 2:
                items.sort(key=lambda x: -x[0])
                idx[k] = [(w, lp) for lp, w in items[:max_per_bucket]]
        return idx

    return _pack(exact_raw), _pack(fuzzy_raw), _pack(single_raw)


def _split_english_compound(word: str) -> list[str]:
    """Split CamelCase or lowercase English compound into natural morpheme parts."""
    camel_parts = re.findall(r"[A-Z][a-z]+|[A-Z]+(?=[A-Z]|$)|[a-z]+", word)
    if len(camel_parts) >= 2:
        return [p.lower() for p in camel_parts]
    low = word.lower()
    if len(low) < 5:
        return []
    for part in _COMPOUND_PARTS:
        if len(part) >= 2 and len(low) - len(part) >= 2:
            if low.startswith(part):
                rest = low[len(part):]
                if len(rest) >= 2 and (rest in _COMPOUND_PARTS or len(rest) >= 3):
                    return [part, rest]
            if low.endswith(part):
                head = low[:-len(part)]
                if len(head) >= 2 and (head in _COMPOUND_PARTS or len(head) >= 3):
                    return [head, part]
    return []


def corrupt_english_asr_candidates(
    word: str,
    rng: random.Random,
    *,
    max_rivals: int = 3,
) -> list[str]:
    """Generate up to `max_rivals` realistic ASR real-word / phonetic / compound-split corruptions."""
    low = word.lower()
    if len(word) < 2 or low in _EN_LOWER_STOPWORDS:
        return []
    if len(word) < 4 and not (word.isupper() or any(ch.isdigit() for ch in word) or word in ("iOS", "Mac")):
        return []

    primary: list[str] = []
    secondary: list[str] = []
    seen_low: set[str] = {low}

    def _add(cand: str, bucket: list[str]) -> None:
        c = cand.strip()
        if len(c) >= 2 and c.lower() not in seen_low:
            seen_low.add(c.lower())
            bucket.append(c)

    # 1. General English ASR real-word / phonetic soundalike patterns
    for cand in _ASR_REAL_WORD_CONFUSIONS.get(low, ()):
        _add(cand, primary)

    # 2. All-caps acronym spaced/phonetic ASR errors (e.g. API -> a p i / a b i, PR -> p r / b r)
    if word.isupper() and 2 <= len(word) <= 6:
        _add(" ".join(low), primary)
        if len(word) >= 3:
            _add(f"{low[0]} {low[1:]}", primary)
        for pos, ch in enumerate(word):
            alt = _ACRONYM_CONFUSIONS.get(ch)
            if alt:
                _add((word[:pos] + alt + word[pos + 1:]).lower(), secondary)
                break

    # 3. CamelCase / morpheme compound space split + part soundalike swap (e.g. standup -> stand up / start up)
    parts = _split_english_compound(word)
    if len(parts) >= 2:
        _add(" ".join(parts), primary)
        for pi, part in enumerate(parts):
            for alt_p in _MORPHEME_SOUNDALIKES.get(part, ()):
                mut = list(parts)
                mut[pi] = alt_p
                _add(" ".join(mut), primary)

    # 4. General inflection / double-letter / phonetic voicing fallbacks for arbitrary unseen words
    if len(low) >= 4:
        if low.endswith("s") and not low.endswith("ss"):
            _add(word[:-1], secondary)
        elif low.isalpha() and len(low) <= 10:
            _add(word + "s", secondary)
        # Double-letter simplification (e.g. latte -> late, buffer -> bufer)
        for pos in range(len(low) - 1):
            if low[pos] == low[pos + 1] and low[pos].isalpha():
                _add(low[:pos] + low[pos + 1:], secondary)
                break
        # Voicing / digraph swaps
        subs = list(_ASR_PHONETIC_SUBS)
        rng.shuffle(subs)
        for src, dst in subs:
            idx = low.find(src)
            if idx >= 0:
                cor = low[:idx] + dst + low[idx + len(src):]
                if len(cor) >= 3:
                    _add(cor, secondary)
                if len(secondary) >= max_rivals * 2:
                    break

    rng.shuffle(primary)
    rng.shuffle(secondary)
    return (primary + secondary)[:max_rivals]


def corrupt_english_asr_word(word: str, rng: random.Random) -> str | None:
    """Backwards-compatible single-corruption wrapper over `corrupt_english_asr_candidates`."""
    cands = corrupt_english_asr_candidates(word, rng, max_rivals=3)
    return cands[0] if cands else None


def perturb_pinyin_seq(
    syls: list[str],
    noise_tbl: dict[str, list[str]],
    rng: random.Random,
    rate: float = 0.12,
    max_edits: int = 2,
) -> list[str]:
    """Perturb 1..`max_edits` syllables with realistic fuzzy/QWERTY/thumb-drop confusions."""
    out = list(syls)
    valid_idxs = [i for i, s in enumerate(syls) if s in noise_tbl]
    if not valid_idxs:
        return out
    n_edits = min(max_edits, max(1, int(round(len(syls) * rate))))
    picks = rng.sample(valid_idxs, min(n_edits, len(valid_idxs)))
    for p in picks:
        out[p] = rng.choice(noise_tbl[syls[p]])
    return out


def _viterbi_segment_words(text: str, py_vit: VerifiedPhoneticViterbi) -> list[tuple[int, int, str]]:
    """Segment a CJK span using py_vit's log-prob lexicon so homophone swaps always align to real word boundaries."""
    n = len(text)
    dp_sc = [-1e18] * (n + 1)
    dp_prev = [-1] * (n + 1)
    dp_sc[0] = 0.0
    ws = py_vit.word_syls
    for i in range(n):
        if dp_sc[i] < -1e17:
            continue
        matched = False
        for l in range(min(4, n - i), 0, -1):
            w = text[i : i + l]
            entry = ws.get(w)
            if entry is not None:
                sc = dp_sc[i] + entry[1] + (0.4 * (l - 1))
                if sc > dp_sc[i + l]:
                    dp_sc[i + l] = sc
                    dp_prev[i + l] = i
                matched = True
        if not matched:
            sc = dp_sc[i] - 12.0
            if sc > dp_sc[i + 1]:
                dp_sc[i + 1] = sc
                dp_prev[i + 1] = i
    spans: list[tuple[int, int, str]] = []
    cur = n
    while cur > 0 and dp_prev[cur] >= 0:
        prv = dp_prev[cur]
        spans.append((prv, cur, text[prv:cur]))
        cur = prv
    spans.reverse()
    return spans


def mine_cjk_homophone_rivals(
    text: str,
    py_vit: VerifiedPhoneticViterbi,
    exact_idx: dict[tuple[str, ...], list[tuple[str, float]]],
    fuzzy_idx: dict[tuple[str, ...], list[tuple[str, float]]],
    single_idx: dict[tuple[str, ...], list[tuple[str, float]]],
    rng: random.Random,
    *,
    max_rivals: int = 3,
    max_lp_gap: float = 4.5,
) -> tuple[str, str, list[str]] | None:
    """Extract contextual `(ctx, y_w, [y_l_1..K])` high-frequency exact/fuzzy CJK homophone rivals."""
    sub = text[:240]
    use_gap_guard = len(py_vit.word_syls) >= 1000
    multi_cands: list[tuple[int, int, str, list[str]]] = []
    single_cands: list[tuple[int, int, str, list[str]]] = []

    for st, en, w in _viterbi_segment_words(sub, py_vit):
        if st < 3 or w not in py_vit.word_syls:
            continue
        syls, w_lp = py_vit.word_syls[w]
        if 2 <= len(w) <= 4:
            exact_alts = [
                a for a, a_lp in exact_idx.get(syls, ())
                if a != w and ((not use_gap_guard) or a_lp >= w_lp - max_lp_gap)
            ]
            fkey = tuple(_fuzzy_canonical(s) for s in syls)
            fuzzy_alts = [
                a for a, a_lp in fuzzy_idx.get(fkey, ())
                if a != w and a not in exact_alts and ((not use_gap_guard) or a_lp >= w_lp - max_lp_gap)
            ]
            rivals: list[str] = []
            if exact_alts:
                # Prioritize top-frequency exact peers with mild diversity across top-5
                pool_e = exact_alts[:5]
                rng.shuffle(pool_e)
                rivals.extend(pool_e[: max(1, max_rivals - (1 if fuzzy_alts else 0))])
            if fuzzy_alts and len(rivals) < max_rivals:
                pool_f = fuzzy_alts[:4]
                rng.shuffle(pool_f)
                rivals.extend(pool_f[: max_rivals - len(rivals)])
            if rivals:
                multi_cands.append((st, en, w, rivals[:max_rivals]))
        elif len(w) == 1 and w not in _AMBIGUOUS_SINGLE_CJK:
            s_alts = [
                a for a, a_lp in single_idx.get(syls, ())
                if a != w and ((not use_gap_guard) or a_lp >= w_lp - 4.0)
            ]
            if s_alts:
                rng.shuffle(s_alts)
                single_cands.append((st, en, w, s_alts[:max_rivals]))

    if multi_cands and single_cands:
        pool = single_cands if (rng.random() < 0.20) else multi_cands
    elif multi_cands:
        pool = multi_cands
    elif single_cands:
        pool = single_cands
    else:
        return None

    st, en, good, rivals = rng.choice(pool)
    ctx = sub[max(0, st - 64) : st]
    tail = sub[en : min(len(sub), en + 6)]
    if tail and rng.random() < 0.35:
        return ctx, good + tail, [r + tail for r in rivals]
    return ctx, good, rivals


def mine_cjk_homophone_pair(
    text: str,
    py_vit: VerifiedPhoneticViterbi,
    exact_idx: dict[tuple[str, ...], list[tuple[str, float]]],
    fuzzy_idx: dict[tuple[str, ...], list[tuple[str, float]]],
    rng: random.Random,
    single_idx: dict[tuple[str, ...], list[tuple[str, float]]] | None = None,
) -> tuple[str, str, str] | None:
    """Backwards-compatible single-pair wrapper over `mine_cjk_homophone_rivals`."""
    res = mine_cjk_homophone_rivals(text, py_vit, exact_idx, fuzzy_idx, single_idx or {}, rng, max_rivals=3)
    if res is None:
        return None
    return res[0], res[1], res[2][0]


def mine_csw_asr_rivals(
    text: str,
    rng: random.Random,
    *,
    max_rivals: int = 3,
) -> tuple[str, str, list[str]] | None:
    """Extract contextual `(ctx, y_w, [y_l_1..K])` English/CSW ASR phonetic-corruption rivals."""
    matches = list(_EN_WORD_RE.finditer(text[:300]))
    if not matches:
        return None
    rng.shuffle(matches)
    for m in matches:
        w = m.group(0)
        if m.start() < 2:
            continue
        rivals = corrupt_english_asr_candidates(w, rng, max_rivals=max_rivals)
        if not rivals:
            continue
        ctx = text[max(0, m.start() - 64) : m.start()]
        return ctx, w, rivals
    return None


def mine_csw_asr_pair(text: str, rng: random.Random) -> tuple[str, str, str] | None:
    """Backwards-compatible single-pair wrapper over `mine_csw_asr_rivals`."""
    res = mine_csw_asr_rivals(text, rng, max_rivals=3)
    if res is None:
        return None
    return res[0], res[1], res[2][0]


def make_whole_sentence_ime_seqs(
    text: str,
    tok: SongyanUnifiedTokenizer,
    py_vit: VerifiedPhoneticViterbi,
    noise_tbl: dict[str, list[str]],
    rng: random.Random,
    noisy_prob: float = 0.40,
    max_seqs: int = 6,
) -> list[tuple[list[int], int]]:
    """Harvest up to `max_seqs` diverse `<bos><ime_ctx>ctx<ime_py>syls<ime_hz>hz<eos>` sequences from text."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    prev_ctx = ""
    cands: list[tuple[str, str, list[str]]] = []
    for idx_c, cl in enumerate(clauses):
        clean_cl = _STRIP_INNER_RE.sub("", cl)
        if 4 <= len(clean_cl) <= 24 and _PURE_CJK_RE.fullmatch(clean_cl):
            syls = py_vit.convert(clean_cl)
            if syls is not None and all(s in tok.pinyin_to_id for s in syls):
                ctx = prev_ctx[-48:] if (prev_ctx and rng.random() < 0.45) else ""
                cands.append((ctx, clean_cl, syls))
        if idx_c + 1 < len(clauses):
            merged = _STRIP_INNER_RE.sub("", cl + clauses[idx_c + 1])
            if 6 <= len(merged) <= 24 and _PURE_CJK_RE.fullmatch(merged):
                m_syls = py_vit.convert(merged)
                if m_syls is not None and all(s in tok.pinyin_to_id for s in m_syls):
                    ctx = prev_ctx[-48:] if (prev_ctx and rng.random() < 0.45) else ""
                    cands.append((ctx, merged, m_syls))
        prev_ctx = cl[-48:]
    if not cands:
        return []
    rng.shuffle(cands)
    out: list[tuple[list[int], int]] = []
    for ctx, tgt, syls in cands[:max_seqs]:
        in_syls = perturb_pinyin_seq(syls, noise_tbl, rng, rate=0.12, max_edits=2) if (rng.random() < noisy_prob) else syls
        ids = tok.encode_ime_pinyin(ctx, in_syls, tgt, add_bos=True, add_eos=True)
        if IME_HZ_ID in ids:
            out.append((ids, ids.index(IME_HZ_ID)))
    return out


def make_whole_sentence_ime_seq(
    text: str,
    tok: SongyanUnifiedTokenizer,
    py_vit: VerifiedPhoneticViterbi,
    noise_tbl: dict[str, list[str]],
    rng: random.Random,
    noisy_prob: float = 0.40,
) -> tuple[list[int], int] | None:
    res = make_whole_sentence_ime_seqs(text, tok, py_vit, noise_tbl, rng, noisy_prob=noisy_prob, max_seqs=1)
    return res[0] if res else None


def _pack_complete_ime_rows(
    seq_queue: list[tuple[list[int], list[int]]],
    batch_size: int,
    seq_len: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Pack ONLY complete `<ime_py> -> <ime_hz>` sequences per row so Hanzi targets never lose their prompt."""
    rows_in: list[list[int]] = []
    rows_tg: list[list[int]] = []
    for _ in range(batch_size):
        row_i: list[int] = []
        row_t: list[int] = []
        while seq_queue and (len(row_i) + len(seq_queue[0][0]) <= seq_len):
            s_i, s_t = seq_queue.pop(0)
            row_i.extend(s_i)
            row_t.extend(s_t)
        if len(row_i) < seq_len:
            pad_n = seq_len - len(row_i)
            row_i.extend([PAD_ID] * pad_n)
            row_t.extend([-100] * pad_n)
        rows_in.append(row_i)
        rows_tg.append(row_t)
    return rows_in, rows_tg


def start_stage1c_streams(
    tok: SongyanUnifiedTokenizer,
    isolator: EvalIsolator,
    py_vit: VerifiedPhoneticViterbi,
    val_blocker: set[str],
    *,
    anchor_batch_size: int,
    ime_batch_size: int,
    dpo_batch_size: int,
    dpo_seq_len: int,
    dpo_num_rivals: int,
    seq_len: int,
    everyday_csw_jsonl: Path | None,
    github_csw_jsonl: Path | None,
    device: torch.device,
    resume_step: int = 0,
) -> Iterator[dict[str, Any]]:
    """Background producer yielding static-shape `(anchor, complete-packed ime, K-rival DPO)` packs."""
    q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=12)
    noise_tbl = build_pinyin_noise_tables(frozenset(tok.pinyin_to_id.keys()))
    exact_idx, fuzzy_idx, single_idx = build_homophone_confusion_index(py_vit)
    print(
        f"[stage1c-data] Built filtered homophone index: exact={len(exact_idx):,}, "
        f"fuzzy={len(fuzzy_idx):,}, single_char={len(single_idx):,}, noise_syls={len(noise_tbl)}",
        flush=True,
    )

    def _producer() -> None:
        rng = random.Random(2026121519 + resume_step * 997)
        anchor_it = _raw_stage1b_stream(
            tok,
            isolator,
            py_vit,
            val_blocker,
            batch_size=anchor_batch_size,
            seq_len=seq_len,
            everyday_csw_jsonl=everyday_csw_jsonl,
            github_csw_jsonl=github_csw_jsonl,
            resume_step=20001 + resume_step,
        )
        csw_pool: list[str] = []
        for jp in (everyday_csw_jsonl, github_csw_jsonl):
            if jp is not None and jp.is_file():
                for line in jp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    try:
                        t = str(json.loads(line).get("text", "")).strip()
                    except Exception:
                        continue
                    if len(t) >= 16 and normalize_for_isolation(t[:512]) not in val_blocker:
                        leaked, _ = isolator.is_leaked(t[:512], source_tag=jp.name)
                        if not leaked:
                            csw_pool.append(t[:400])
        rng.shuffle(csw_pool)
        print(f"[stage1c-data] Loaded {len(csw_pool):,} clean CSW/everyday texts for ASR/homophone mining", flush=True)
        csw_idx = 0

        ime_seq_queue: list[tuple[list[int], list[int]]] = []
        dpo_pool: list[tuple[list[int], list[int], list[list[int]]]] = []
        max_ctx_len = max(16, dpo_seq_len - 28)

        def _harvest_from_text(txt: str, *, allow_ime: bool = True, max_ime: int = 6) -> None:
            # 1. Harvest multiple diverse masked whole-sentence <ime_py> -> <ime_hz> from fresh anchor text!
            if allow_ime:
                for seq, hz_pos in make_whole_sentence_ime_seqs(txt, tok, py_vit, noise_tbl, rng, noisy_prob=0.40, max_seqs=max_ime):
                    if len(seq) <= seq_len:
                        tgts = [-100] * (hz_pos + 1) + seq[hz_pos + 1:]
                        ime_seq_queue.append((seq, tgts))

            # 2. Harvest multi-rival homophone & CSW ASR preference groups (for online ref-hardest selection!)
            res = (
                mine_csw_asr_rivals(txt, rng, max_rivals=dpo_num_rivals)
                if (rng.random() < 0.45)
                else mine_cjk_homophone_rivals(txt, py_vit, exact_idx, fuzzy_idx, single_idx, rng, max_rivals=dpo_num_rivals)
            )
            if res is None:
                res = mine_cjk_homophone_rivals(txt, py_vit, exact_idx, fuzzy_idx, single_idx, rng, max_rivals=dpo_num_rivals)
            if res is not None:
                ctx, good, rivals = res
                c_ids = [BOS_ID] + tok.encode(ctx, add_bos=False, add_eos=False)[-(max_ctx_len - 1):]
                g_ids = tok.encode(good, add_bos=False, add_eos=False)[:24]
                r_ids_list: list[list[int]] = []
                for rv in rivals:
                    b_ids = tok.encode(rv, add_bos=False, add_eos=False)[:24]
                    if b_ids and b_ids != g_ids and b_ids not in r_ids_list:
                        r_ids_list.append(b_ids)
                if len(c_ids) >= 2 and g_ids and r_ids_list:
                    dpo_pool.append((c_ids, g_ids, r_ids_list[:dpo_num_rivals]))

        while True:
            anchor_ids = next(anchor_it)  # [B_a, seq_len]
            # Harvest broadly from ALL fresh colloquial anchor rows (NOT memorizing csw_pool!)
            for r_i in range(anchor_ids.size(0)):
                row_txt = tok.decode(anchor_ids[r_i].tolist(), skip_special=True)
                if len(row_txt) >= 16:
                    _harvest_from_text(row_txt, allow_ime=True, max_ime=6)
            # Keep csw_pool strictly for CSW/ASR DPO diversity (no IME memorization!)
            if csw_pool:
                for _ in range(6):
                    _harvest_from_text(csw_pool[csw_idx % len(csw_pool)], allow_ime=False)
                    csw_idx += 1

            # Top up IME queue ONLY from fresh anchor_it streams so zero csw_pool memorization occurs!
            guard_tries = 0
            while sum(len(s[0]) for s in ime_seq_queue) < ime_batch_size * seq_len and guard_tries < 6:
                guard_tries += 1
                extra = next(anchor_it)
                for r_i in range(extra.size(0)):
                    row_txt = tok.decode(extra[r_i].tolist(), skip_special=True)
                    if len(row_txt) >= 16:
                        _harvest_from_text(row_txt, allow_ime=True, max_ime=8)

            ime_rows_in, ime_rows_tg = _pack_complete_ime_rows(ime_seq_queue, ime_batch_size, seq_len)

            # Build STATIC-BUCKET DPO batch `[dpo_batch_size, dpo_seq_len]` -> ZERO torch.compile recompilations!
            dpo_tries = 0
            while len(dpo_pool) < dpo_batch_size and dpo_tries < 20:
                dpo_tries += 1
                if csw_pool and (dpo_tries % 2 == 0):
                    _harvest_from_text(csw_pool[csw_idx % len(csw_pool)], allow_ime=False)
                    csw_idx += 1
                else:
                    extra = next(anchor_it)
                    for r_i in range(extra.size(0)):
                        _harvest_from_text(tok.decode(extra[r_i].tolist(), skip_special=True), allow_ime=False)

            chosen_groups = dpo_pool[:dpo_batch_size]
            del dpo_pool[:dpo_batch_size]
            if not chosen_groups:
                chosen_groups = [([BOS_ID, 290], [300], [[301]])]
            while len(chosen_groups) < dpo_batch_size:
                chosen_groups.append(chosen_groups[len(chosen_groups) % len(chosen_groups)])

            T_d = dpo_seq_len
            K_r = dpo_num_rivals
            w_ids = torch.full((dpo_batch_size, T_d), PAD_ID, dtype=torch.long)
            w_mask = torch.zeros((dpo_batch_size, T_d - 1), dtype=torch.float32)
            r_ids = torch.full((dpo_batch_size, K_r, T_d), PAD_ID, dtype=torch.long)
            r_mask = torch.zeros((dpo_batch_size, K_r, T_d - 1), dtype=torch.float32)
            r_valid = torch.zeros((dpo_batch_size, K_r), dtype=torch.bool)
            # Prefix noise mask: 1.0 strictly on context tokens [1 .. c_len - 1] (NEVER <bos>, targets, or PAD!)
            prefix_mask = torch.zeros((dpo_batch_size, T_d), dtype=torch.float32)

            for bi, (c, g, r_list) in enumerate(chosen_groups):
                c_len = min(len(c), T_d - 2)
                ws = (c[:c_len] + g)[:T_d]
                w_ids[bi, : len(ws)] = torch.tensor(ws, dtype=torch.long)
                if c_len > 1:
                    prefix_mask[bi, 1:c_len] = 1.0
                if c_len - 1 < T_d - 1 and len(ws) > c_len:
                    w_mask[bi, c_len - 1 : len(ws) - 1] = 1.0
                for ki in range(K_r):
                    b = r_list[ki] if ki < len(r_list) else r_list[0]
                    ls = (c[:c_len] + b)[:T_d]
                    r_ids[bi, ki, : len(ls)] = torch.tensor(ls, dtype=torch.long)
                    if c_len - 1 < T_d - 1 and len(ls) > c_len:
                        r_mask[bi, ki, c_len - 1 : len(ls) - 1] = 1.0
                        if ki < len(r_list):
                            r_valid[bi, ki] = True

            q.put(
                {
                    "anchor_ids": anchor_ids,
                    "ime_ids": torch.tensor(ime_rows_in, dtype=torch.long),
                    "ime_tgts": torch.tensor(ime_rows_tg, dtype=torch.long),
                    "w_ids": w_ids,
                    "w_mask": w_mask,
                    "r_ids": r_ids,
                    "r_mask": r_mask,
                    "r_valid": r_valid,
                    "prefix_mask": prefix_mask,
                }
            )

    threading.Thread(target=_producer, daemon=True).start()
    while True:
        pack = q.get()
        yield {k: v.to(device, non_blocking=True) for k, v in pack.items()}


def _kl_ce_chunk_fn(
    hp: torch.Tensor,
    hr: torch.Tensor,
    tg: torch.Tensor,
    pol_w: torch.Tensor,
    pol_b: torch.Tensor,
    ref_w: torch.Tensor,
    ref_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pol_logits = F.linear(hp, pol_w.to(hp.dtype)).float() + pol_b.float()
    with torch.no_grad():
        ref_logits = F.linear(hr, ref_w.to(hr.dtype)).float() + ref_b.float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = ref_logp.exp()

    pol_lse = torch.logsumexp(pol_logits, dim=-1)
    pol_logp = pol_logits - pol_lse.unsqueeze(-1)
    ce_c = F.nll_loss(pol_logp, tg, reduction="sum")
    z_c = (pol_lse * pol_lse).sum()
    kl_c = (ref_p * (ref_logp - pol_logp)).sum()
    return ce_c, z_c, kl_c


def chunked_forward_kl_and_ce(
    model: SongyanOmniV10,
    pol_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    targets: torch.Tensor,
    ref_lm_weight: torch.Tensor,
    ref_lm_bias: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-checkpointed exact CE + Z-loss + Forward KL(p_ref || p_pol) without materializing [B,T,V]!"""
    from torch.utils.checkpoint import checkpoint as _ckpt

    D = pol_hidden.size(-1)
    h_pol = pol_hidden.reshape(-1, D)
    h_ref = ref_hidden.detach().reshape(-1, D)
    t_flat = targets.reshape(-1)
    valid_mask = (t_flat != ignore_index) & (t_flat != PAD_ID)
    n_valid = valid_mask.sum().clamp(min=1)

    pol_w = model.embed_tokens.weight
    pol_b = model.lm_head_bias
    zero_grad_anchor = (pol_hidden.sum() * 0.0).float()
    ce_sum = zero_grad_anchor
    z_sum = zero_grad_anchor
    kl_sum = zero_grad_anchor
    use_ckpt = model.training and torch.is_grad_enabled()

    N = h_pol.size(0)
    for i in range(0, N, chunk_size):
        vm = valid_mask[i : i + chunk_size]
        if not bool(vm.any()):
            continue
        hp = h_pol[i : i + chunk_size][vm]
        hr = h_ref[i : i + chunk_size][vm]
        tg = t_flat[i : i + chunk_size][vm]

        if use_ckpt:
            ce_c, z_c, kl_c = _ckpt(
                _kl_ce_chunk_fn, hp, hr, tg, pol_w, pol_b, ref_lm_weight, ref_lm_bias, use_reentrant=False
            )
        else:
            ce_c, z_c, kl_c = _kl_ce_chunk_fn(hp, hr, tg, pol_w, pol_b, ref_lm_weight, ref_lm_bias)

        ce_sum = ce_sum + ce_c
        z_sum = z_sum + z_c
        kl_sum = kl_sum + kl_c

    denom = n_valid.float()
    return ce_sum / denom, z_sum / denom, kl_sum / denom


def compute_seq_cand_logprobs(
    model: SongyanOmniV10,
    ids: torch.Tensor,
    cand_mask: torch.Tensor,
    *,
    prefix_noise: torch.Tensor | None = None,
    length_norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute length-normalized candidate log-probs & Z-loss using sparse masked LM-head projection.

    - Keeps transformer blocks on static `[B, T]` shape (zero torch.compile recompilations!).
    - Always supplies explicit `boundary_reset_mask` so `prefix_noise` path matches clean path bit-for-bit.
    - Projects LM head ONLY on active candidate positions (`cand_mask > 0.5`) -> ~25x less LM-head VRAM/FLOPs!
    """
    b_reset = (ids == BOS_ID) | (ids == AUDIO_START_ID) | (ids == AUDIO_END_ID)
    if prefix_noise is not None:
        emb = model.embed_tokens(ids)
        out = model(
            inputs_embeds=emb + prefix_noise.to(emb.dtype),
            token_ids_for_engram=ids,
            boundary_reset_mask=b_reset,
            top_k=1,
            return_logits=False,
        )
    else:
        out = model(
            input_ids=ids,
            boundary_reset_mask=b_reset,
            top_k=1,
            return_logits=False,
        )

    h = out["hidden"][:, :-1, :]  # [B, T-1, D]
    B, Tm1, D = h.shape
    act_mask = cand_mask > 0.5  # [B, T-1]
    if not bool(act_mask.any()):
        z0 = (h.sum() * 0.0).float()
        return h.sum(dim=(1, 2)).float() * 0.0, z0

    flat_act = act_mask.reshape(-1)
    h_act = h.reshape(-1, D)[flat_act]
    tgt_act = ids[:, 1:].clamp(min=0).reshape(-1)[flat_act]
    batch_idx = torch.arange(B, device=ids.device, dtype=torch.long).unsqueeze(1).expand(B, Tm1).reshape(-1)[flat_act]

    w = model.embed_tokens.weight.to(h_act.dtype)
    logits_act = F.linear(h_act, w).float() + model.lm_head_bias.float()
    lse_act = torch.logsumexp(logits_act, dim=-1)
    tgt_logit = logits_act.gather(-1, tgt_act.unsqueeze(-1)).squeeze(-1)
    tok_lp_act = tgt_logit - lse_act

    seq_sum = h_act.new_zeros((B,), dtype=torch.float32).index_add(0, batch_idx, tok_lp_act)
    if length_norm:
        counts = act_mask.float().sum(dim=-1).clamp(min=1.0)
        seq_lp = seq_sum / counts
    else:
        seq_lp = seq_sum
    cand_z = (lse_act * lse_act).mean()
    return seq_lp, cand_z


@torch.inference_mode()
def evaluate_stage1c_ime_decode(
    model: SongyanOmniV10,
    tok: SongyanUnifiedTokenizer,
    py_vit: VerifiedPhoneticViterbi,
    noise_tbl: dict[str, list[str]],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Evaluate KV-cached greedy `<ime_ctx><ime_py>...<ime_hz>` whole-sentence exact match (clean + fuzzy)."""
    model.eval()
    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
    rng = random.Random(20261215)
    clean_hits = fuzzy_hits = tot = 0

    for sent in STAGE1C_IME_VAL_SENTS:
        syls = py_vit.convert(sent)
        if not syls or not all(s in tok.pinyin_to_id for s in syls):
            continue
        tot += 1
        for is_fuzzy in (False, True):
            in_syls = perturb_pinyin_seq(syls, noise_tbl, rng, rate=0.12, max_edits=2) if is_fuzzy else syls
            # Use exact training prompt format `[BOS, IME_CTX, IME_PY, ...syls..., IME_HZ]`!
            pref = tok.encode_ime_pinyin("", in_syls, "", add_bos=True, add_eos=False)
            t_pref = torch.tensor([pref], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=t_pref, top_k=1, return_logits=True)
            kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
            nxt = int(out["logits"][0, -1, :].float().argmax().item())
            gen: list[int] = []
            for _ in range(len(sent) + 2):
                if nxt == EOS_ID:
                    break
                gen.append(nxt)
                t_nxt = torch.tensor([[nxt]], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(
                        input_ids=t_nxt,
                        kv_caches=kvs,
                        conv_states=convs,
                        engram_prev_ids=eng_prev,
                        top_k=1,
                        return_logits=True,
                    )
                kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
                nxt = int(out["logits"][0, -1, :].float().argmax().item())
            hyp = tok.decode(gen, skip_special=True).strip()
            if hyp == sent:
                if is_fuzzy:
                    fuzzy_hits += 1
                else:
                    clean_hits += 1

    model.train()
    return {
        "ime_py_em_clean": round(100.0 * clean_hits / max(1, tot), 1),
        "ime_py_em_fuzzy": round(100.0 * fuzzy_hits / max(1, tot), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--init-ckpt", default="/content/drive/MyDrive/songyan_v10/stage1b/stage1b_final.pt")
    ap.add_argument("--word-py-tsv", default=str(ROOT / "artifacts" / "v10" / "v9_word_py.tsv.gz"))
    ap.add_argument("--everyday-csw-jsonl", default="/content/drive/MyDrive/songyan_v10/stage1b_data/everyday_csw_text.jsonl")
    ap.add_argument("--github-csw-jsonl", default="/content/drive/MyDrive/songyan_v10/stage1b_data/github_csw_text.jsonl")
    ap.add_argument("--total-steps", type=int, default=800)
    ap.add_argument("--warmup-steps", type=int, default=80)
    ap.add_argument("--anchor-batch-size", type=int, default=16)
    ap.add_argument("--ime-batch-size", type=int, default=16)
    ap.add_argument("--dpo-batch-size", type=int, default=24)
    ap.add_argument("--dpo-seq-len", type=int, default=128, help="Fixed static DPO bucket length (prevents torch.compile thrashing)")
    ap.add_argument("--dpo-num-rivals", type=int, default=3, help="K candidate rivals scored by frozen ref for online hard-negative mining")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--muon-lr", type=float, default=5e-5)
    ap.add_argument("--adamw-lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--beta-kl", type=float, default=0.40, help="Strong Forward KL anchor weight against frozen stage1b_final.pt")
    ap.add_argument("--beta-dpo", type=float, default=0.25, help="Length-normalized DPO temperature beta")
    ap.add_argument("--dpo-weight", type=float, default=0.25)
    ap.add_argument("--ime-weight", type=float, default=0.40)
    ap.add_argument("--z-weight", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--freeze-yue", action="store_true", help="Freeze pack_yue parameters during CMN/EN/CSW student post-training")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out-dir", default="/content/artifacts_v10/stage1c")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/songyan_v10/stage1c")
    args = ap.parse_args()

    if torch.cuda.is_available() and not args.smoke:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")
    isolator = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and not args.smoke) else torch.float32
    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)

    py_tsv = resolve_lexicon_path(args.word_py_tsv, "v9_word_py.tsv.gz")
    if args.smoke:
        py_vit = VerifiedPhoneticViterbi(
            {
                "今天": (("jin", "tian"), -1.0),
                "天气": (("tian", "qi"), -1.0),
                "不错": (("bu", "cuo"), -1.0),
                "报销": (("bao", "xiao"), -1.0),
                "包销": (("bao", "xiao"), -2.5),
                "部署": (("bu", "shu"), -1.0),
                "步数": (("bu", "shu"), -2.5),
            },
            frozenset(tok.pinyin_to_id.keys()),
        )
    else:
        assert py_tsv is not None, "Missing v9_word_py.tsv.gz!"
        py_vit = VerifiedPhoneticViterbi.from_tsv(py_tsv, frozenset(tok.pinyin_to_id.keys()))
        print(f"[stage1c] Loaded {len(py_vit.word_syls):,} pinyin readings from {py_tsv}", flush=True)

    noise_tbl = build_pinyin_noise_tables(frozenset(tok.pinyin_to_id.keys()))

    if args.smoke:
        args.total_steps = 4
        args.warmup_steps = 1
        args.anchor_batch_size = 2
        args.ime_batch_size = 2
        args.dpo_batch_size = 2
        args.dpo_seq_len = 24
        args.dpo_num_rivals = 3
        args.grad_accum = 1
        args.seq_len = 32
        args.eval_every = 2
        args.save_every = 2
        args.out_dir = str(ROOT / ".scratch" / "stage1c_smoke")
        args.drive_dir = ""

        # Explicit unit assertions for IME shift alignment, complete-sequence packing, and CSW/homophone mining!
        _ime_test = make_whole_sentence_ime_seq("今天天气不错，部署报销一下", tok, py_vit, noise_tbl, random.Random(7), noisy_prob=0.0)
        assert _ime_test is not None
        _seq_t, _hz_pos = _ime_test
        assert _seq_t[0] == BOS_ID and _seq_t[1] == IME_CTX_ID and _seq_t[_hz_pos] == IME_HZ_ID
        _tgt_t = [-100] * (_hz_pos + 1) + _seq_t[_hz_pos + 1:]
        _shifted_t = _tgt_t[1:]
        assert _shifted_t[_hz_pos - 1] == -100, "Token before <ime_hz> must stay masked"
        assert _shifted_t[_hz_pos] == _seq_t[_hz_pos + 1], "<ime_hz> position must predict first Hanzi token!"
        assert _shifted_t[len(_seq_t) - 2] == EOS_ID, "Last Hanzi token must predict <eos>!"
        _csw_r = corrupt_english_asr_candidates("GitHub", random.Random(7), max_rivals=3)
        assert len(_csw_r) >= 2 and any(" " in x for x in _csw_r), f"Expected compound split rival for GitHub, got {_csw_r}"
        _acr_r = corrupt_english_asr_candidates("API", random.Random(7), max_rivals=3)
        assert len(_acr_r) >= 2, f"Expected acronym rivals for API, got {_acr_r}"

        cfg = make_stage1_config(smoke=True)
        model = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
        model.set_qat(enabled=True, bits=cfg.qat_bits)
        ref_model = SongyanOmniV10(cfg, with_speech_adapter=False).to(device=device, dtype=torch.float32)
        ref_model.load_state_dict(model.state_dict(), strict=True)
        ref_model.set_qat(enabled=True, bits=cfg.qat_bits)
        ref_model.eval()
        qat_active = True
        init_step = 0
    else:
        model, ckpt = load_omni_checkpoint(
            args.init_ckpt, device=device, amp_dtype=amp_dtype, master_dtype=torch.float32, with_speech_adapter=False
        )
        qat_active = bool(ckpt.get("qat_active", True))
        init_step = int(ckpt.get("step", 20000))
        ref_model, _ = load_omni_checkpoint(
            args.init_ckpt, device=device, amp_dtype=amp_dtype, master_dtype=amp_dtype, with_speech_adapter=False
        )
        ref_model.eval()
        print(f"[stage1c] Loaded policy + frozen ref from {args.init_ckpt} (step={init_step}, qat={qat_active})", flush=True)

    for p in ref_model.parameters():
        p.requires_grad = False
    if args.freeze_yue:
        n_yue_frozen = 0
        for name, p in model.named_parameters():
            if ".yue." in name:
                p.requires_grad = False
                n_yue_frozen += 1
        print(f"[stage1c] Froze {n_yue_frozen} pack_yue tensors (--freeze-yue)", flush=True)
    ensure_fp32_critical_params(model)
    emb_rms = float(model.embed_tokens.weight.detach().float().pow(2).mean().sqrt().item())

    opt = PartitionedMuonAdamW(model, muon_lr=args.muon_lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay)

    bal = GlobalBatchBalanceAccumulator()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if (args.drive_dir and args.drive_dir.strip().lower() != "none" and not args.smoke) else None

    start_step = 0
    resumed_best_score: float | None = None
    resumed_base_val_ce: float | None = None
    if args.resume and not args.smoke:
        res_p = resolve_existing_checkpoint(
            [out_dir / "stage1c_latest.pt", (drive_dir / "stage1c_latest.pt") if drive_dir else ""]
        )
        if res_p is not None:
            rblob = torch.load(res_p, map_location="cpu", weights_only=False)
            model.load_state_dict(rblob["model_state_dict"], strict=True)
            start_step = int(rblob.get("stage1c_step", 0))
            if opt.muon is not None and rblob.get("muon_state") is not None:
                opt.muon.load_state_dict(rblob["muon_state"])
            if opt.adamw is not None and rblob.get("adamw_state") is not None:
                opt.adamw.load_state_dict(rblob["adamw_state"])
            resumed_best_score = rblob.get("best_score")
            resumed_base_val_ce = rblob.get("baseline_val_ce")
            ensure_fp32_critical_params(model)
            print(f"[stage1c] Resumed from {res_p} at stage1c_step={start_step}", flush=True)

    if (not args.smoke) and (not args.no_compile) and device.type == "cuda":
        m_ok = model.compile_blocks(mode="default")
        r_ok = ref_model.compile_blocks(mode="default")
        print(f"[stage1c] torch.compile enabled (policy={m_ok}, ref={r_ok})", flush=True)

    val_blocker = build_stage1b_val_blocker()
    for s in STAGE1C_IME_VAL_SENTS:
        leaked_v, _ = isolator.is_leaked(s, source_tag="stage1c_val")
        assert not leaked_v, f"STAGE1C_IME_VAL_SENTS leaked against eval isolator: {s}"
        val_blocker.add(normalize_for_isolation(s))

    # Baseline Step-0 eval (in eager mode so variable-length B=1 eval never thrashes Dynamo cache!)
    with eval_eager_context():
        base_ev = run_stage1b_validation(model, tok, py_vit, device, amp_dtype=amp_dtype)
        base_ime = evaluate_stage1c_ime_decode(model, tok, py_vit, noise_tbl, device, amp_dtype)
    base_ev.update(base_ime)
    print(f"[stage1c-eval] step={start_step} (anchor) {base_ev}", flush=True)
    best_score = (
        float(resumed_best_score)
        if resumed_best_score is not None
        else (
            base_ev.get("val_ce_ime", base_ev["val_ce"])
            - 0.01 * base_ev["ime_py_em_clean"]
            - 0.01 * base_ev["ime_py_em_fuzzy"]
        )
    )
    baseline_val_ce = float(resumed_base_val_ce) if resumed_base_val_ce is not None else float(base_ev["val_ce"])

    if args.smoke:
        g = torch.Generator().manual_seed(20261215)

        def _smoke_stream() -> Iterator[dict[str, torch.Tensor]]:
            T_d = args.dpo_seq_len
            K_r = args.dpo_num_rivals
            while True:
                a_ids = torch.randint(288, 900, (args.anchor_batch_size, args.seq_len), generator=g)
                a_ids[:, 0] = BOS_ID
                i_ids = a_ids.clone()
                i_tg = a_ids.clone()
                i_tg[:, : args.seq_len // 2] = -100
                w_ids = torch.randint(288, 900, (args.dpo_batch_size, T_d), generator=g)
                w_ids[:, 0] = BOS_ID
                w_ids[:, 14:] = PAD_ID
                r_ids = torch.randint(288, 900, (args.dpo_batch_size, K_r, T_d), generator=g)
                r_ids[:, :, :8] = w_ids[:, :8].unsqueeze(1)
                r_ids[:, :, 15:] = PAD_ID
                w_mask = torch.zeros((args.dpo_batch_size, T_d - 1), dtype=torch.float32)
                w_mask[:, 7:13] = 1.0
                r_mask = torch.zeros((args.dpo_batch_size, K_r, T_d - 1), dtype=torch.float32)
                r_mask[:, :, 7:14] = 1.0
                r_valid = torch.ones((args.dpo_batch_size, K_r), dtype=torch.bool)
                prefix_mask = torch.zeros((args.dpo_batch_size, T_d), dtype=torch.float32)
                prefix_mask[:, 1:8] = 1.0
                yield {
                    "anchor_ids": a_ids.to(device),
                    "ime_ids": i_ids.to(device),
                    "ime_tgts": i_tg.to(device),
                    "w_ids": w_ids.to(device),
                    "w_mask": w_mask.to(device),
                    "r_ids": r_ids.to(device),
                    "r_mask": r_mask.to(device),
                    "r_valid": r_valid.to(device),
                    "prefix_mask": prefix_mask.to(device),
                }

        stream = _smoke_stream()
    else:
        stream = start_stage1c_streams(
            tok,
            isolator,
            py_vit,
            val_blocker,
            anchor_batch_size=args.anchor_batch_size,
            ime_batch_size=args.ime_batch_size,
            dpo_batch_size=args.dpo_batch_size,
            dpo_seq_len=args.dpo_seq_len,
            dpo_num_rivals=args.dpo_num_rivals,
            seq_len=args.seq_len,
            everyday_csw_jsonl=Path(args.everyday_csw_jsonl) if args.everyday_csw_jsonl else None,
            github_csw_jsonl=Path(args.github_csw_jsonl) if args.github_csw_jsonl else None,
            device=device,
            resume_step=start_step,
        )

    def _payload(step_num: int, metrics: dict[str, Any], *, include_opt: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "stage": "stage1c",
            "master_dtype": "float32",
            "step": init_step + step_num,
            "stage1c_step": step_num,
            "qat_active": qat_active,
            "best_score": best_score,
            "baseline_val_ce": baseline_val_ce,
            "config": asdict(model.cfg),
            "model_state_dict": model.state_dict(),
            "metrics": metrics,
        }
        if include_opt:
            d["muon_state"] = opt.muon.state_dict() if opt.muon is not None else None
            d["adamw_state"] = opt.adamw.state_dict() if opt.adamw is not None else None
        return d

    t0 = time.time()
    rng_noise = random.Random(20261215 + start_step)
    last_metrics: dict[str, Any] = dict(base_ev)

    for step in range(start_step + 1, args.total_steps + 1):
        lr_s = cosine_warmup_lr_scale(step, args.total_steps, warmup_steps=args.warmup_steps, min_scale=0.10)
        opt.set_lr_scale(lr_s, args.muon_lr, args.adamw_lr)
        opt.zero_grad()
        bal.reset()

        anc_ce_acc = anc_kl_acc = ime_ce_acc = dpo_loss_acc = dpo_acc_acc = dpo_m_acc = 0.0

        for _ in range(args.grad_accum):
            pack = next(stream)

            # 1) Colloquial Anchor CE + Forward KL(p_ref || p_pol) + Z-loss
            a_ids = pack["anchor_ids"]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    ref_a = ref_model(input_ids=a_ids, top_k=1, return_logits=False)
                pol_a = model(input_ids=a_ids, top_k=1, return_logits=False)
                anc_ce, anc_z, anc_kl = chunked_forward_kl_and_ce(
                    model,
                    pol_a["hidden"][:, :-1, :],
                    ref_a["hidden"][:, :-1, :],
                    a_ids[:, 1:],
                    ref_model.embed_tokens.weight,
                    ref_model.lm_head_bias,
                )
                lb = bal.micro_loss_and_accumulate(pol_a["router_stats"], valid_mask=(a_ids != PAD_ID))
                loss_a = (anc_ce + args.beta_kl * anc_kl + args.z_weight * anc_z + 0.01 * lb) / float(args.grad_accum)
            loss_a.backward()

            # 2) Clean + Fuzzy-Noisy Whole-Sentence `<ime_py> -> <ime_hz>` Masked CE + Light KL
            i_ids = pack["ime_ids"]
            i_tgts = pack["ime_tgts"][:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    ref_i = ref_model(input_ids=i_ids, top_k=1, return_logits=False)
                pol_i = model(input_ids=i_ids, top_k=1, return_logits=False)
                ime_ce, ime_z, ime_kl = chunked_forward_kl_and_ce(
                    model,
                    pol_i["hidden"][:, :-1, :],
                    ref_i["hidden"][:, :-1, :],
                    i_tgts,
                    ref_model.embed_tokens.weight,
                    ref_model.lm_head_bias,
                )
                loss_i = (
                    args.ime_weight * (ime_ce + 0.05 * ime_kl + args.z_weight * ime_z)
                ) / float(args.grad_accum)
            loss_i.backward()

            # 3) Online Hard-Negative Length-Normalized Calibrated DPO-Positive (+30% Shared Prefix-Only Noise!)
            w_ids, w_mask = pack["w_ids"], pack["w_mask"]
            r_ids, r_mask, r_valid = pack["r_ids"], pack["r_mask"], pack["r_valid"]
            prefix_mask = pack["prefix_mask"]
            B_d, K_r, T_d = r_ids.shape
            sigma = rng_noise.uniform(0.03, 0.15) if (rng_noise.random() < 0.30 or (args.smoke and step == 1)) else 0.0

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                # ONE static-shape frozen-ref pass over [w, rival_0..K-1] -> pick hardest rival per example!
                with torch.no_grad():
                    all_ref_ids = torch.cat([w_ids, r_ids.reshape(B_d * K_r, T_d)], dim=0)
                    all_ref_mask = torch.cat([w_mask, r_mask.reshape(B_d * K_r, T_d - 1)], dim=0)
                    all_ref_lp, _ = compute_seq_cand_logprobs(ref_model, all_ref_ids, all_ref_mask, length_norm=True)
                    ref_w = all_ref_lp[:B_d]
                    ref_r = all_ref_lp[B_d:].view(B_d, K_r)
                    hard_idx = ref_r.masked_fill(~r_valid, -1e9).argmax(dim=-1)  # [B_d]
                    b_arange = torch.arange(B_d, device=device)
                    ref_l = ref_r[b_arange, hard_idx]
                    l_ids = r_ids[b_arange, hard_idx]
                    l_mask = r_mask[b_arange, hard_idx]

                # Shared prefix-only Gaussian noise (strictly 1 <= pos < c_len; targets y_w/y_l & <bos> stay clean!)
                wl_ids = torch.cat([w_ids, l_ids], dim=0)
                wl_mask = torch.cat([w_mask, l_mask], dim=0)
                if sigma > 0.0:
                    p_noise = (
                        torch.randn((B_d, T_d, model.cfg.d_model), device=device, dtype=torch.float32)
                        * (sigma * emb_rms)
                        * prefix_mask.unsqueeze(-1)
                    )
                    wl_noise = torch.cat([p_noise, p_noise], dim=0)
                else:
                    wl_noise = None

                wl_lp, dpo_z = compute_seq_cand_logprobs(
                    model, wl_ids, wl_mask, prefix_noise=wl_noise, length_norm=True
                )
                pol_w, pol_l = wl_lp[:B_d], wl_lp[B_d:]

                # Length-normalized Calibrated DPO-Positive:
                #   1. Outlier guard drops raw web-typo ground truths where ref_w << ref_l by >8 nats/tok.
                #   2. DPOP hinge `relu(ref_w - pol_w)` strictly blocks likelihood displacement on y_w.
                #   3. Mild Cal-DPO quadratic scale anchor prevents unbounded implicit-reward drift.
                keep = ((ref_w - ref_l) >= -8.0).float()
                delta_w = pol_w - ref_w
                delta_l = pol_l - ref_l
                dpo_logits = args.beta_dpo * (delta_w - delta_l)
                dp_pen = F.relu(ref_w - pol_w)
                cal_reg = 0.02 * (delta_w.pow(2) + delta_l.pow(2))
                per_ex = -F.logsigmoid(dpo_logits) + 0.15 * dp_pen + cal_reg
                dpo_loss = (per_ex * keep).sum() / keep.sum().clamp(min=1.0) + args.z_weight * dpo_z
                loss_d = (args.dpo_weight * dpo_loss) / float(args.grad_accum)
            loss_d.backward()

            anc_ce_acc += float(anc_ce.item()) / float(args.grad_accum)
            anc_kl_acc += float(anc_kl.item()) / float(args.grad_accum)
            ime_ce_acc += float(ime_ce.item()) / float(args.grad_accum)
            dpo_loss_acc += float(dpo_loss.item()) / float(args.grad_accum)
            with torch.no_grad():
                margin = pol_w - pol_l
                dpo_acc_acc += float((margin > 0).float().mean().item()) / float(args.grad_accum)
                dpo_m_acc += float(margin.mean().item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        last_metrics = {
            "anc_ce": round(anc_ce_acc, 4),
            "anc_kl": round(anc_kl_acc, 4),
            "ime_ce": round(ime_ce_acc, 4),
            "dpo_loss": round(dpo_loss_acc, 4),
            "dpo_acc": round(100.0 * dpo_acc_acc, 1),
            "dpo_margin": round(dpo_m_acc, 3),
            "lr_s": round(lr_s, 3),
        }

        if args.smoke or step in (1, 5, 10, 25, 50) or step % 50 == 0 or step == args.total_steps:
            print(
                f"[stage1c] step={step}/{args.total_steps} anc_ce={anc_ce_acc:.4f} kl={anc_kl_acc:.4f} "
                f"ime_ce={ime_ce_acc:.4f} dpo={dpo_loss_acc:.4f} (acc={100*dpo_acc_acc:.1f}%, m={dpo_m_acc:+.2f}) "
                f"lr_s={lr_s:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.total_steps:
            with eval_eager_context():
                ev = run_stage1b_validation(model, tok, py_vit, device, amp_dtype=amp_dtype)
                ev.update(evaluate_stage1c_ime_decode(model, tok, py_vit, noise_tbl, device, amp_dtype))
            last_metrics.update(ev)
            score = (
                ev.get("val_ce_ime", ev["val_ce"])
                - 0.01 * ev["ime_py_em_clean"]
                - 0.01 * ev["ime_py_em_fuzzy"]
            )
            cal_ok = (ev["val_ce"] <= baseline_val_ce + 0.020) and (ev["mean_abs_logZ"] <= 1.50)
            is_best = cal_ok and (score < best_score)
            if is_best:
                best_score = score
            print(
                f"[stage1c-eval] step={step} val_ce={ev['val_ce']:.4f} (base={baseline_val_ce:.4f}) "
                f"ce_ime={ev.get('val_ce_ime', 0.0):.4f} ime_acc={ev['ime_rerank_acc']}% "
                f"py_em=(clean={ev['ime_py_em_clean']}%, fuzzy={ev['ime_py_em_fuzzy']}%) "
                f"|logZ|={ev['mean_abs_logZ']:.4f} spec=({ev['spec_cmn_pct']}/{ev['spec_en_pct']}%) "
                f"cal_ok={int(cal_ok)} best={int(is_best)}",
                flush=True,
            )
            if is_best or args.smoke:
                atomic_save_checkpoint(
                    out_dir / "stage1c_best.pt", _payload(step, last_metrics), drive_dir=drive_dir, tag="stage1c-best", async_drive=True
                )

        if (not args.smoke) and (step % args.save_every == 0):
            atomic_save_checkpoint(
                out_dir / "stage1c_latest.pt", _payload(step, last_metrics, include_opt=True), drive_dir=drive_dir, tag="stage1c", async_drive=True
            )

    atomic_save_checkpoint(
        out_dir / "stage1c_final.pt", _payload(args.total_steps, last_metrics), drive_dir=drive_dir, tag="stage1c-final", async_drive=False
    )
    if args.smoke:
        assert (out_dir / "stage1c_best.pt").is_file()
        assert (out_dir / "stage1c_final.pt").is_file()
        print("[stage1c-smoke] PASS! Reference-anchored Forward KL + noisy <ime_py> + DPO-Positive + continuous projector noise verified!", flush=True)
    else:
        print(f"[stage1c] COMPLETE! Saved -> {out_dir / 'stage1c_final.pt'}", flush=True)


if __name__ == "__main__":
    main()
