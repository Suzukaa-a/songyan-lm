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
from pathlib import Path

from .data import EvalIsolator


def doc_fold_id(doc_text: str, num_folds: int = 5, salt: str = "songyan_v9_kfold") -> int:
    """Deterministic document-level fold assignment in [0, num_folds)."""
    h = hashlib.blake2b(f"{salt}:{doc_text}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % num_folds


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
