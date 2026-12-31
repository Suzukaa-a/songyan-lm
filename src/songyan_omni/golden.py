"""Read full-length Golden recordings and score every model with the same normalizer."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
import gzip
import json
import random
import re

import numpy as np

from .data_utils import compute_normalized_mer, decode_audio_bytes_16k, tokenize_for_mer
from .eval_isolator import count_cantonese_leak_chars

CLEAN_SPLITS = (
    "ascend_zh", "ascend_csw", "cs_dialogue_test", "wsc_chuan_mandarin",
    "wsyue_asr_eval", "contextasr_cmn", "contextasr_en",
)
GOLDEN_COUNTS = {
    "ascend_zh": 111, "ascend_csw": 250, "cs_dialogue_test": 350, "wsc_chuan_mandarin": 120,
    "wsyue_asr_eval": 500, "contextasr_cmn": 200, "contextasr_en": 200, "ascend_en": 29,
    "halluc_nonspeech": 130, "halluc_silence": 18,
}


@dataclass(frozen=True)
class Clip:
    split: str
    uid: str
    path: Path
    lang: str
    seconds: float
    text: str
    context: str = ""
    entities: tuple[str, ...] = ()

    def load(self) -> np.ndarray:
        wave = decode_audio_bytes_16k(self.path.read_bytes())
        if wave is None or not wave.size:
            raise ValueError(f"Cannot decode {self.path}")
        return wave


def dialogue_transcript(text: str) -> str:
    """Discard CS-Dialogue's nonlexical event annotations before language detection."""
    text = re.sub(r"<(?:FIL|SPK|NON|NPS)/>|\*\*", " ", text)
    return " ".join(text.split())


def load_dialogue_references(path: Path) -> list[tuple[int, int, str, str, str]]:
    """Load long CS-Dialogue references with the same scoring rules as Golden."""
    with gzip.open(path, "rt", encoding="utf-8") as source:
        # The supplied language field counts event tags as English words.
        # Apply Mandarin normalization to both sides before measuring switches.
        return [(int(i), int(n), dialogue_transcript(text), "cmn", key)
                for i, n, text, _, key in json.load(source)]


def load_switch_panel(root: Path) -> list[Clip]:
    """Keep targeted switch probes separate from the locked Golden denominators."""
    clips = []
    with (root / "clips.jsonl").open() as source:
        for row in map(json.loads, source):
            clips.append(Clip(row["split"], row["id"], root/row["file"], row["lang"], row["seconds"], row["text"]))
    if not clips:
        raise ValueError("No eligible clips in the code-switching panel")
    return sorted(clips, key=lambda clip: clip.seconds)


def load_clips(root: Path, *, context: bool = False, per_split: int = 0) -> list[Clip]:
    hotwords = {}
    if context:
        with (root / "contextasr_hotwords.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                key = row.get("clip_id") or row["id"]
                positive = tuple(row["positive_entities"])
                terms = list(positive) + list(row["distractor_entities"])
                random.Random(key).shuffle(terms)
                hotwords[key] = (", ".join(terms), positive)
    splits = defaultdict(list)
    with (root / "golden_eval_v10.tsv").open() as f:
        for line in f:
            sp, uid, raw, lang, duration, ref = line.rstrip("\n").split("\t", 5)
            if sp == "split":
                continue
            path = Path(raw)
            path = root / "wavs" / path.parent.name / path.name
            if sp == "cs_dialogue_test":
                ref = dialogue_transcript(ref)
            ctx, positive = hotwords[uid] if context and sp.startswith("contextasr_") else ("", ())
            if sp.startswith("ascend") or sp in ("cs_dialogue_test", "wsc_chuan_mandarin"):
                lang = "en" if sp == "ascend_en" else "cmn"
            splits[sp].append(Clip(sp, uid, path, lang, float(duration), ref.strip(), ctx, positive))
    counts = {sp: len(rows) for sp, rows in splits.items()}
    if counts != GOLDEN_COUNTS:
        raise ValueError(f"Expected the full Golden v10 manifest, found {counts}")
    clips = []
    for sp in GOLDEN_COUNTS:
        rows = splits[sp]
        if 0 < per_split < len(rows):
            rows = [rows[i * len(rows) // per_split] for i in range(per_split)]
        clips.extend(rows)
    return sorted(clips, key=lambda c: c.seconds)


def score(clips: Sequence[Clip], hypotheses: Sequence[str]) -> dict:
    by_split = defaultdict(list)
    for clip, hyp in zip(clips, hypotheses, strict=True):
        by_split[clip.split].append((clip, hyp.strip()))
    metrics = {}
    for sp, items in by_split.items():
        split = {"n": len(items)}
        metrics[sp] = split
        if sp.startswith("halluc_"):
            split["nonempty"] = sum(bool(h) for _, h in items)
            split["hallucination_pct"] = 100 * split["nonempty"] / len(items)
            continue
        errors, units, raw, relaxed = 0, 0, [], []
        hits = total = 0
        for clip, hyp in items:
            lang = clip.lang
            n = len(tokenize_for_mer(clip.text, lang=lang))
            mer = compute_normalized_mer(clip.text, hyp, lang=lang, yue_semantic_parity=False)
            raw.append(mer)
            relaxed.append(compute_normalized_mer(clip.text, hyp, lang=lang) if lang == "yue" else mer)
            units += max(1, n)
            errors += round(mer * max(1, n))
            if clip.entities:
                hits += sum(e.casefold() in hyp.casefold() for e in clip.entities)
                total += len(clip.entities)
        split.update(mer_pct=100 * sum(raw) / len(items), micro_mer_pct=100 * errors / units,
                     relaxed_mer_pct=100 * sum(relaxed) / len(items), errors=errors, ref_units=units)
        if sp == "wsc_chuan_mandarin":
            split["cantonese_leak_count"] = sum(count_cantonese_leak_chars(h) > 0 for _, h in items)
        if total:
            split["entity_recall_pct"] = 100 * hits / total
    result = {"clips": len(clips), "splits": metrics}
    aggregates = {}
    for group, names in (("clean7", CLEAN_SPLITS),
                         ("csw", ("ascend_csw", "cs_dialogue_test")),
                         ("cmn", ("ascend_zh", "contextasr_cmn"))):
        if not all(name in metrics for name in names):
            continue
        parts = [metrics[name] for name in names]
        count = sum(p["n"] for p in parts)
        units = sum(p["ref_units"] for p in parts)
        aggregates[group] = {
            "clips": count, "ref_units": units,
            "equal_split_mer_pct": sum(p["mer_pct"] for p in parts) / len(parts),
            "equal_utterance_mer_pct": sum(p["mer_pct"]*p["n"] for p in parts) / count,
            "pooled_token_mer_pct": 100 * sum(p["errors"] for p in parts) / units,
        }
    result["aggregates"] = aggregates
    # Historical clean7 keys weight every split equally, including its micro MER.
    if all(sp in metrics for sp in CLEAN_SPLITS):
        for field in ("mer_pct", "relaxed_mer_pct", "micro_mer_pct"):
            result["clean7_" + field] = sum(metrics[sp][field] for sp in CLEAN_SPLITS) / len(CLEAN_SPLITS)
    return result
