"""Unified EvalIsolator & Upstream License Blacklist Guard for SongyanOmni v10.

Hard invariants:
  1. Training corpora MUST be 100% commercial-permissive (Apache-2.0 / MIT / CC-BY / CC0 /
     ODC-By / SG-OpenData). Any source matching TRAINING_BLACKLIST_PATTERNS is rejected
     immediately at ingestion time.
  2. Every text & audio clip in the Golden Eval Suite (including NC eval benchmarks) is
     registered in EvalIsolator via normalized SHA-256 hash + 12-char/word sliding n-gram
     fingerprints so ZERO evaluation samples can ever leak into training or distillation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unicodedata
from collections.abc import Iterable, Sequence

# Upstream license penetration audit blacklist (NEVER allowed in any training or distillation split)
TRAINING_BLACKLIST_SUBSTRINGS: tuple[str, ...] = (
    "youtube_cantonese_emilia",
    "youtube-cantonese-emilia",
    "wordshk",
    "mdcc",
    "legco",
    "legicost",
    "amphion/emilia-dataset",
    "canclid/gzdd",
    "gzdd",
    "yue_xstory_cloze",
    "humanify/dns-noise",
    "dns-noise",
    "rirmega",
    "wenetspeech",
    "wsyue",
    "wsc-eval",
    "wsc-train",
    "cs-dialogue",
    "switchlingua",
    "caire/ascend",
    "ascend",
    "contextasr-bench",
    "whisper-hallucination",
    "kespeech",
    "magicdata",
    "peoples_speech",  # legacy CC-BY-SA contamination cleaned from v4.3 manifest
    "seame",
    "hk8545_test",
    "st-cmds",  # OpenSLR SLR38: CC-BY-NC-ND-4.0
    "slr38",
    "primewords",  # OpenSLR SLR47: CC-BY-NC-ND-4.0
    "slr47",
    "aidatatang",  # OpenSLR SLR62: CC-BY-NC-ND-4.0
    "slr62",
    "slr68",  # OpenSLR SLR68 MagicData: CC-BY-NC-ND-4.0
    "aishell-4",  # OpenSLR SLR111: CC-BY-SA-4.0 (ShareAlike)
    "slr111",
    "mixed_cantonese_and_english_speech",  # Unlicensed / upstream-restricted HKUST derivative
)

# Exclusively Cantonese characters that MUST NEVER appear when transcribing non-Cantonese Mandarin dialects
CANTONESE_EXCLUSIVE_CHARS: frozenset[str] = frozenset(
    "佢喺唔嘅咗冇嘢咁係啲嗰嚟睇搵諗瞓俾畀擺拎執乜喎㗎喇囉咩嘞咋啩吖咧噃噏哋晒嗮啖嚿"
)

_NORM_STRIP_RE = re.compile(
    r"[\s\.,!?;:\"'`~\-—–…\(\)\[\]\{\}《》「」『』【】、，。！？；：·•/\\|@#$%^&*+=<>]+"
)


def normalize_for_isolation(text: str) -> str:
    """Canonical lowercase punctuation-free string for exact & n-gram leakage detection."""
    s = unicodedata.normalize("NFKC", text).strip().lower()
    return _NORM_STRIP_RE.sub("", s)


def is_blacklisted_source(source_tag: str) -> bool:
    """Return True if a dataset ID or manifest source tag is banned from training."""
    low = source_tag.strip().lower()
    if not low:
        return True
    return any(b in low for b in TRAINING_BLACKLIST_SUBSTRINGS)


def uses_qwen_asr_transcript(row: dict) -> bool:
    # A later agreement check may replace "teacher" without replacing the actual label.
    fields = ("relabelled_by", "relabeled_by", "teacher", "teacher_model", "label_source")
    return any("qwen3asr" in re.sub(r"[^a-z0-9]", "", str(row.get(k, "")).lower()) for k in fields)


def count_cantonese_leak_chars(text: str) -> int:
    """Count exclusive Cantonese characters in a Mandarin-target transcript."""
    return sum(1 for ch in text if ch in CANTONESE_EXCLUSIVE_CHARS)


def _text_sha256(norm: str) -> str:
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _extract_ngrams(norm: str, n: int = 12) -> set[str]:
    if len(norm) < n:
        return set()
    # A one-character offset must not hide a shared phrase from the training filter.
    out = set()
    for i in range(len(norm) - n + 1):
        out.add(hashlib.blake2b(norm[i : i + n].encode("utf-8"), digest_size=8).hexdigest())
    return out


class EvalIsolator:
    """Exact-hash + 12-char n-gram + audio-id leakage blocker shared across all training builders."""

    def __init__(
        self,
        exact_hashes: Iterable[str] = (),
        ngram_hashes: Iterable[str] = (),
        audio_ids: Iterable[str] = (),
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.exact_hashes: set[str] = set(exact_hashes)
        self.ngram_hashes: set[str] = set(ngram_hashes)
        self.audio_ids: set[str] = set(audio_ids)
        self.metadata: dict[str, object] = dict(metadata or {})

    def add_sample(self, text: str, audio_id: str = "") -> None:
        if audio_id:
            self.audio_ids.add(audio_id.strip())
        norm = normalize_for_isolation(text)
        if len(norm) >= 4:
            self.exact_hashes.add(_text_sha256(norm))
        if len(norm) >= 12:
            self.ngram_hashes.update(_extract_ngrams(norm, n=12))

    def is_leaked(self, text: str, source_tag: str = "", audio_id: str = "") -> tuple[bool, str]:
        if source_tag and is_blacklisted_source(source_tag):
            return True, f"blacklisted_source:{source_tag}"
        if audio_id and audio_id.strip() in self.audio_ids:
            return True, f"audio_id_overlap:{audio_id}"
        norm = normalize_for_isolation(text)
        if len(norm) >= 4 and _text_sha256(norm) in self.exact_hashes:
            return True, "exact_text_overlap"
        if len(norm) >= 12:
            for h in _extract_ngrams(norm, n=12):
                if h in self.ngram_hashes:
                    return True, "ngram12_overlap"
        return False, ""

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 10,
            "counts": {
                "exact_hashes": len(self.exact_hashes),
                "ngram_hashes": len(self.ngram_hashes),
                "audio_ids": len(self.audio_ids),
            },
            "metadata": self.metadata,
            "exact_hashes": sorted(self.exact_hashes),
            "ngram_hashes": sorted(self.ngram_hashes),
            "audio_ids": sorted(self.audio_ids),
        }
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EvalIsolator:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            exact_hashes=d.get("exact_hashes", ()),
            ngram_hashes=d.get("ngram_hashes", ()),
            audio_ids=d.get("audio_ids", ()),
            metadata=d.get("metadata", {}),
        )

    def scrub_jsonl_manifest(self, src_path: str | Path, dst_path: str | Path) -> dict[str, int]:
        """Scrub a legacy JSONL manifest, stripping all blacklisted sources and eval overlaps."""
        src_p = Path(src_path)
        dst_p = Path(dst_path)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {"total": 0, "kept": 0, "dropped": 0}
        with src_p.open("r", encoding="utf-8") as fin, dst_p.open("w", encoding="utf-8") as fout:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                counts["total"] += 1
                row = json.loads(s)
                source = str(row.get("source", row.get("dataset", "")))
                text = str(row.get("text", row.get("transcript", row.get("verbatim", ""))))
                aid = str(row.get("id", row.get("audio_id", "")))
                leaked, reason = self.is_leaked(text, source_tag=source, audio_id=aid)
                if uses_qwen_asr_transcript(row):
                    leaked, reason = True, "prior_asr_relabel"
                if leaked:
                    counts["dropped"] += 1
                    key = f"drop_{reason.split(':', 1)[0]}"
                    counts[key] = counts.get(key, 0) + 1
                else:
                    counts["kept"] += 1
                    fout.write(s + "\n")
        return counts
