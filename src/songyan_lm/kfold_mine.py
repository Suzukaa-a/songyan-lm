"""K-Fold Cross-Split Out-Of-Fold (OOF) Hard-Negative Mining for SongyanLM v9.

Why K-Fold Cross-Split?
  If a training sentence S was used to build the lexicon or `.sygr` that decodes S,
  Poet + `.sygr` overestimates S's unigram/n-gram probabilities, producing artificially
  easy negatives that do NOT match unseen user typing errors.

  With deterministic document-level K-fold splitting (e.g. K=5):
    - Every document is assigned `fold = doc_fold_id(doc_text, k=5)` via BLAKE2b hash.
    - Fold-f out-of-fold decoder (`lexicon_not_f` + `sygr_not_f`) is built STRICTLY from
      documents in `{0..K-1} \\ {f}`.
    - Sentences from `fold f` are decoded with `Poet::MakeSentences(max_sentences=5)`
      using the fold-f out-of-fold decoder, yielding genuine unseen-distribution Top-5
      competitors with exact `(text, poet_weight, poet_rank, char_match_ratio)`.

Output JSONL schema (consumed directly by `train_stage2_rank.py --oof-jsonl`):
  {
    "fold": 2,
    "context": "",
    "target": "今天天气真不错",
    "negatives": ["今天天汽真不错", "今天添气真不错"],
    "poet_weights": [-41.2, -40.8, -42.5],
    "poet_ranks": [1, 0, 2],
    "relevances": [1.0, 0.857, 0.714],
    "gold_in_top5": true,
    "gold_rank": 1,
    "kind": "oof_sentence_hard"
  }
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator

from .data import EvalIsolator
from .rerank_losses import char_match_ratio

_CLAUSE_SPLIT_RE = re.compile(r"[。！？；!?;]+")
_PURE_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_STRIP_PUNCT_RE = re.compile(r'[，,、：:""\'\'「」『』（）()\s]')


def doc_fold_id(doc_text: str, num_folds: int = 5, salt: str = "songyan_v9_kfold") -> int:
    """Deterministic document-level fold assignment in [0, num_folds)."""
    h = hashlib.blake2b(f"{salt}:{doc_text}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % num_folds


def iter_fold_docs(
    docs: Iterable[str],
    target_fold: int,
    num_folds: int = 5,
    mode: str = "in_fold",
    isolator: EvalIsolator | None = None,
) -> Iterator[str]:
    """Yield documents either IN `target_fold` (for mining) or OUT OF `target_fold` (for building fold decoder)."""
    assert mode in ("in_fold", "out_of_fold"), f"Invalid mode: {mode}"
    for doc in docs:
        if isolator is not None and isolator.hits(doc):
            continue
        fid = doc_fold_id(doc, num_folds=num_folds)
        if (mode == "in_fold" and fid == target_fold) or (mode == "out_of_fold" and fid != target_fold):
            yield doc


def extract_clean_sentences(
    doc: str,
    min_len: int = 6,
    max_len: int = 36,
) -> list[str]:
    """Split a document into clean pure-Hanzi sentences suitable for full-sentence Poet decoding."""
    out: list[str] = []
    for raw in _CLAUSE_SPLIT_RE.split(doc):
        s = _STRIP_PUNCT_RE.sub("", raw)
        if min_len <= len(s) <= max_len and _PURE_CJK_RE.fullmatch(s):
            out.append(s)
    return out


@dataclass
class OofMineStats:
    total_sentences: int = 0
    skipped_eval_hit: int = 0
    skipped_no_pinyin: int = 0
    gold_rank0_easy_skipped: int = 0
    gold_rank0_close_kept: int = 0
    gold_rank1_4_kept: int = 0
    gold_miss_top5_kept: int = 0


def mine_oof_sentence_negatives(
    fold: int,
    sentences: Iterable[str],
    to_syllables: Callable[[str], list[str] | None],
    decode_top5: Callable[[list[str]], list[tuple[str, float, bool]]],
    isolator: EvalIsolator | None = None,
    close_margin: float = 3.5,
    keep_miss_top5: bool = True,
    max_samples: int = 50_000,
) -> tuple[list[dict], OofMineStats]:
    """Mine hard-negative whole-sentence reranking groups from held-out fold sentences.

    Args:
        fold: Held-out fold index (decoder MUST have been built strictly on folds != `fold`).
        sentences: Clean pure-Hanzi sentences from `fold`.
        to_syllables: Verified pinyin converter (e.g. Qwen+Unihan sentence pinyin, never raw pypinyin in prod).
        decode_top5: Out-of-fold `Poet::MakeSentences(max_sentences=5)` returning `[(text, weight, is_sent), ...]`.
        isolator: EvalIsolator loaded from `eval_blocklist.json` to guarantee 0 eval leakage.
        close_margin: When gold is rank-0, still keep as calibration/margin sample if `w[0] - w[1] <= close_margin`.
        keep_miss_top5: Also keep sentences where gold missed Top-5 (paired against Top-4 Poet confusions).
        max_samples: Cap on mined groups per fold.
    """
    stats = OofMineStats()
    samples: list[dict] = []

    for sent in sentences:
        if len(samples) >= max_samples:
            break
        stats.total_sentences += 1
        if isolator is not None and isolator.hits(sent):
            stats.skipped_eval_hit += 1
            continue
        sylls = to_syllables(sent)
        if not sylls or len(sylls) != len(sent):
            stats.skipped_no_pinyin += 1
            continue

        cands = decode_top5(sylls)
        if not cands:
            continue

        gold_idx = next((i for i, (t, _, _) in enumerate(cands) if t == sent), -1)
        if gold_idx == 0:
            if len(cands) < 2 or (cands[0][1] - cands[1][1]) > close_margin:
                stats.gold_rank0_easy_skipped += 1
                continue
            stats.gold_rank0_close_kept += 1
            gold_w = float(cands[0][1])
            negs = [(t, float(w), idx) for idx, (t, w, _) in enumerate(cands[1:]) if t != sent]
            kind = "oof_close_rank0"
        elif gold_idx > 0:
            stats.gold_rank1_4_kept += 1
            gold_w = float(cands[gold_idx][1])
            negs = [(t, float(w), idx) for idx, (t, w, _) in enumerate(cands) if idx != gold_idx and t != sent]
            kind = "oof_sygr_wrong_in_top5"
        else:
            if not keep_miss_top5:
                continue
            stats.gold_miss_top5_kept += 1
            # Assign conservative synthetic prior slightly below the last Top-5 candidate
            gold_w = float(cands[-1][1]) - 1.0
            negs = [(t, float(w), idx) for idx, (t, w, _) in enumerate(cands[:4]) if t != sent]
            kind = "oof_miss_top5"

        if not negs:
            continue

        # Order: index 0 is ALWAYS gold, followed by negatives
        neg_texts = [t for t, _, _ in negs]
        poet_weights = [gold_w] + [w for _, w, _ in negs]
        poet_ranks = [gold_idx if gold_idx >= 0 else len(cands)] + [r for _, _, r in negs]
        relevances = [1.0] + [round(char_match_ratio(t, sent), 4) for t in neg_texts]

        samples.append({
            "fold": fold,
            "context": "",
            "target": sent,
            "negatives": neg_texts,
            "poet_weights": [round(w, 4) for w in poet_weights],
            "poet_ranks": poet_ranks,
            "relevances": relevances,
            "gold_in_top5": gold_idx >= 0,
            "gold_rank": gold_idx,
            "kind": kind,
        })

    return samples, stats


def load_oof_samples(jsonl_path: str | Path, isolator: EvalIsolator | None = None) -> list[dict]:
    """Load pre-mined K-fold OOF hard-negative JSONL for Stage 2 training with optional re-verification."""
    out: list[dict] = []
    skipped = 0
    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isolator is not None and (isolator.hits(row.get("target", "")) or isolator.hits(row.get("context", ""))):
            skipped += 1
            continue
        if row.get("target") and row.get("negatives"):
            out.append(row)
    print(f"[kfold_mine] Loaded {len(out):,} OOF hard-negative groups from {jsonl_path} (eval_filtered={skipped})", flush=True)
    return out
