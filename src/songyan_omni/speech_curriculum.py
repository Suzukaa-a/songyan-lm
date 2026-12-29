"""Introduce conversational speech after a saved batch without rewinding the base stream."""
from collections import Counter
import gzip
import json
from pathlib import Path
import random

from .data_utils import tokenize_for_mer
from .eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from .unified_batches import bucket, csw_profile


def short_recordings(expanded, index):
    """Resolve reviewed offsets against the original training manifest."""
    with gzip.open(index, "rt") as f:
        ids = {i: (key, kind) for i, key, kind in map(json.loads, f)}
    with (expanded/"train.jsonl").open() as f:
        for i, line in enumerate(f):
            if i not in ids:
                continue
            key, kind = ids.pop(i)
            r = json.loads(line)
            if (r["member"] != key or r["group"] != "cmn" or bucket(r) != "cmn"
                    or r["source"] != "yodas2_zh000_exp" or uses_qwen_asr_transcript(r)
                    or r.get("val_bucket") or r.get("is_synth") or "turn" in r or "span" in r):
                raise ValueError("Expected an intact Mandarin recording from the reviewed training split")
            yield i, key, kind, r
    if ids:
        raise ValueError("The recovered training manifest is incomplete")


class ShortCaptions:
    def __init__(self, args):
        self.rng = random.Random(args.seed + 28049)
        self.share, self.after = args.short_share, args.short_after
        self.items = []
        for _, _, _, row in short_recordings(args.expanded, args.short_captions):
            row["tar"] = str((args.expanded / "real_shards" / row["tar"]).resolve(strict=True))
            self.items.append(row)
        if not self.items:
            raise ValueError("No eligible short recordings")
        self.remaining = []

    def include(self, step, records):
        if step <= self.after:
            return 0
        count = 0
        for group in records:
            if len(group) != 1 or bucket(group[0]) != "cmn" or self.rng.random() >= self.share:
                continue
            if not self.remaining:
                self.remaining = self.items.copy()
                self.rng.shuffle(self.remaining)
            group[0] = self.remaining.pop()
            count += 1
        return count


class WholeSwitches:
    """Replace a fraction of mixed draws with two complete, isolated utterances."""

    def __init__(self, args):
        self.rng = random.Random(args.seed + 8923)
        self.share, self.after = args.context_share, args.context_after
        with gzip.open(args.whole_pairs, "rt") as f:
            pairs = list(map(json.loads, f))
        wanted = {n for pair in pairs for n, _ in pair}
        labels = {}
        with (args.speech/"train.jsonl").open() as f:
            for i, line in enumerate(f):
                if i not in wanted:
                    continue
                row = json.loads(line)
                if (row["group"] != row["lang"] or row.get("is_synth") or row.get("val_bucket")
                        or "turn" in row or "span" in row or is_blacklisted_source(row["source"])
                        or uses_qwen_asr_transcript(row)):
                    raise ValueError("Expected intact monolingual training utterances")
                units = tokenize_for_mer(row["text"])
                row["text"] = (" " if row["lang"] == "en" else "").join(units)
                labels[i] = row
        self.items = []
        for pair in pairs:
            if any(labels[i]["member"] != key for i, key in pair):
                raise ValueError("Bilingual pairs belong to another training split")
            a, b = (labels[i] for i, _ in pair)
            if {a["lang"], b["lang"]} != {"en", "cmn"}:
                raise ValueError("Expected one utterance in each language")
            self.items.append((a, b))
        self.remaining = []

    def include(self, step, records):
        if step <= self.after:
            return
        for group in records:
            if not group or bucket(group[0]) != "csw" or self.rng.random() >= self.share:
                continue
            if not self.remaining:
                self.remaining = self.items.copy()
                self.rng.shuffle(self.remaining)
            group[:] = self.remaining.pop()


def caption_changes(path):
    if not path:
        return {}
    with gzip.open(path, "rt") as rows:
        return {(source, uid): (original, replacement, additions)
                for source, uid, original, replacement, additions in map(json.loads, rows)}


def revised_record(row, change):
    original, replacement, additions = change
    if row["text"] != original:
        raise ValueError("The reviewed words belong to a different training transcript")
    return dict(row, text=replacement, caption_additions=additions,
                label_source="published transcript + FireRedASR2-CTC and Paraformer agreement")


class SpokenCurriculum:
    def __init__(self, args):
        self.after = args.dialogue_after
        self.step = 0
        self.rng = random.Random(args.seed + 4491)
        self.book_share = args.book_share
        self.probability = {"csw": args.dialogue_mix, "en": args.dialogue_en}
        self.pool = {"csw": [], "en": []}
        self.offset = Counter()
        self.count = Counter()
        self.context = WholeSwitches(args) if getattr(args, "whole_pairs", None) else None
        self.short = ShortCaptions(args) if getattr(args, "short_captions", None) else None
        self.reviewed = caption_changes(getattr(args, "reviewed_switches", None))
        if args.dialogue:
            with (args.dialogue / "train.jsonl").open() as f:
                for row in map(json.loads, f):
                    k = bucket(row)
                    if row.get("val_bucket") or row["group"] != k or row["is_synth"]:
                        raise ValueError("Only real training turns are eligible")
                    row["tar"] = str((args.dialogue / "real_shards" / row["tar"]).resolve(strict=True))
                    if k == "csw":
                        row["mix"] = csw_profile(row["text"])
                    self.pool[k].append(row)
            for key, records in self.pool.items():
                if not records and self.probability[key]:
                    raise ValueError("No dialogue records for " + key)
                self.rng.shuffle(records)

    def advance(self, stream):
        self.step += 1
        if self.step == self.after + 1 and self.book_share is not None:
            # Change only the English sources. The language probabilities stay fixed.
            english = [i for i, (_, group) in enumerate(stream.groups) if group == "en"]
            book = stream.groups.index(("book_en", "en"))
            total = sum(stream.probs[i] for i in english)
            other = total - stream.probs[book]
            for i in english:
                stream.probs[i] = (total*self.book_share if i == book else
                                   stream.probs[i]/other*total*(1.-self.book_share))

    def include(self, records):
        if self.step <= self.after:
            return
        # Replacement happens after the original draw and pending-batch shuffle. An
        # introduction at step N therefore leaves all of the first N batches unchanged.
        for group in records:
            if not group:
                continue
            key = bucket(group[0])
            pool = self.pool.get(key)
            if not pool or self.rng.random() >= self.probability[key]:
                continue
            if self.offset[key] == len(pool):
                self.rng.shuffle(pool)
                self.offset[key] = 0
            group[:] = [pool[self.offset[key]]]
            self.offset[key] += 1
            self.count[key] += 1
        if self.context:
            self.context.include(self.step, records)
        if self.short:
            self.count['short_cmn'] += self.short.include(self.step, records)
        if self.reviewed:
            # A cropped utterance can share an ID with its source. Its offsets are different.
            for group in records:
                if len(group) != 1:
                    continue
                row = group[0]
                if not row["is_csw"] or "turn" in row or "span" in row or row.get("is_synth"):
                    continue
                change = self.reviewed.get((row["source"], row["id"]))
                if change:
                    revised = revised_record(row, change)
                    group[0] = dict(revised, mix=csw_profile(revised["text"]))
                    self.count["reviewed_csw"] += 1


def curriculum_options(parser):
    parser.add_argument("--dialogue", type=Path)
    parser.add_argument("--dialogue-after", type=int, default=0)
    parser.add_argument("--dialogue-mix", type=float, default=.08)
    parser.add_argument("--dialogue-en", type=float, default=.04)
    parser.add_argument("--book-share", type=float)



def continuous_training(roots, corrections=None):
    # Different ASR reads of a caption can admit the same passage. Source ID
    # wins over archive name so one recording contributes at most one slot.
    revised = caption_changes(corrections)
    seen = set()
    for directory in roots:
        root = Path(directory)
        with (root/"train.jsonl").open() as rows:
            for r in map(json.loads, rows):
                label = bucket(r)
                if (label not in ("en", "cmn", "csw") or r["group"] != label or r["is_synth"]
                        or r.get("val_bucket") or "span" in r or "turn" in r
                        or r["label_source"] != "published transcript"
                        or not 22 <= r["duration"] <= 35 or uses_qwen_asr_transcript(r)
                        or is_blacklisted_source(r["source"])):
                    raise ValueError("Expected a full original training recording with published words")
                key = r["source"], r["id"]
                if key in seen:
                    continue
                seen.add(key)
                if key in revised:
                    r = revised_record(r, revised.pop(key))
                if label == "csw":
                    r["mix"] = csw_profile(r["text"])
                r["tar"] = str((root/"real_shards"/r["tar"]).resolve(strict=True))
                yield label, r
    if revised:
        raise ValueError("Some reviewed recordings are missing from the selected training sources")


class SustainedSpeech:
    """Read selected complete training passages without crossing source splits."""

    def __init__(self, args):
        self.rng = random.Random(args.seed + 27847)
        self.rate = args.sustained_rate
        self.narration_share = args.narration_share
        if not 0. <= self.narration_share <= 1.:
            raise ValueError("Expected --narration-share in [0,1]")
        self.batch = args.sustained_batch
        self.switches = getattr(args, "long_switches", 1)
        if not 1 <= self.switches < self.batch-1:
            raise ValueError("Leave room for both Mandarin and English in each long batch")
        self.steps = 0
        self.count = Counter()
        self.position = Counter()
        self.groups = {k+"_"+lang: [] for k in ("real", "narrated") for lang in ("cmn", "en")}
        with gzip.open(args.sustained, "rt") as f:
            table = list(map(json.loads, f))
        continuous = getattr(args, "continuous", None)
        if continuous:
            table = [(label, keys) for label, keys in table if label.startswith("narrated_") and len(keys) == 1]
            for lang, row in continuous_training(continuous, getattr(args, "reviewed_words", None)):
                self.groups.setdefault("real_"+lang, []).append([row])
        index = {tuple(key): None for _, keys in table for key in keys}
        for root, narrated in ((args.speech, False), (args.narration, True)):
            if continuous and not narrated:
                continue
            with (root/"train.jsonl").open() as f:
                for r in map(json.loads, f):
                    if narrated != r["group"].startswith("narrated_"):
                        continue
                    key = r["tar"], r["member"]
                    if key not in index:
                        continue
                    if (r.get("val_bucket") or r.get("is_synth", False) != narrated
                            or uses_qwen_asr_transcript(r) or is_blacklisted_source(r["source"])
                            or "turn" in r or "span" in r or index[key] is not None):
                        raise ValueError("Invalid source in the long-form training index")
                    if narrated:
                        r["tar"] = str((root/"real_shards"/r["tar"]).resolve(strict=True))
                    index[key] = r
        for label, keys in table:
            group = [index[tuple(key)] for key in keys]
            if not group or any(not r or bucket(r) != label.split("_")[-1] for r in group):
                raise ValueError("Mismatched long-form archive or language")
            duration = sum(r["duration"] for r in group)
            if duration + (len(group)-1)*.42 > 35 or duration + (len(group)-1)*.42 < 22:
                raise ValueError("Long-form group outside the speech window")
            self.groups[label].append(group)
        for label, items in self.groups.items():
            if label.startswith("real_") and not items:
                raise ValueError("Missing real long speech for "+label)
            self.rng.shuffle(items)
        print("Long training groups", {k: len(v) for k,v in self.groups.items()}, flush=True)

    def draw(self):
        # Start with a long batch so the preflight measures memory on long audio.
        self.steps += 1
        if self.steps > 1 and self.rng.random() >= self.rate:
            return
        result = []
        for i in range(self.batch):
            lang = "en" if i % 3 == 1 else "cmn"
            if i < self.switches and "real_csw" in self.groups:
                lang = "csw"
            synth = "narrated_"+lang
            label = synth if self.groups.get(synth) and self.rng.random() < self.narration_share else "real_"+lang
            rows = self.groups[label]
            pos = self.position[label]
            if pos == len(rows):
                self.rng.shuffle(rows)
                pos = 0
            result.append(rows[pos])
            self.position[label] = pos + 1
            self.count[label] += 1
        return result
