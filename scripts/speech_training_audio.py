"""Read labeled training audio and apply microphone effects without constructing a model."""

from collections import Counter
import gzip
import json
import re

import numpy as np

from pack_training_backup import packed_records, require_training
from prepare_commute_audio import opus
from select_training_speech import selected_ids
from songyan_omni.data_utils import caption_units
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import bucket, read_record

SOURCES = {"aishell1": "openslr/slr33_aishell1", "thchs30": "changelinglab/thchs30-segment:slr18"}


def permitted(row):
    return (not row.get("is_synth") and not row.get("val_bucket") and
            not is_blacklisted_source(row["source"]) and not uses_qwen_asr_transcript(row))


def utterance(clips):
    parts = [read_record(root,r) for root,r in clips]
    # Chinese character boundaries don't imply spaces in the transcript.
    text = "。".join(r["text"].strip() for _,r in clips)
    if clips[0][1]["source"] in SOURCES.values():
        text += "。"
    return (np.concatenate(parts) if len(parts)>1 else parts[0]),text


def reference_audio(row):
    # Limit word-level supervision to read speech with published source texts.
    return (row["source"].startswith("fsicoli/common_voice_22_0:zh-") or
            row["source"] == "google/fleurs:cmn_hans_cn/train") and permitted(row)


def reference_recordings(rows):
    """Keep recordings with their own published text, dropping caption replay."""
    return [(duration, clips) for duration, clips in rows
            if len(clips) == 1 and reference_audio(clips[0][1])]


def packed_recordings(archive, selection, eligible):
    """Take only the screened training IDs from the recovered shards."""

    rows = []
    mix = Counter()
    for root, r in packed_records(archive, selection):
        if (r["source"], r["id"]) not in eligible:
            continue
        lang = bucket(r)
        if (lang not in ("cmn", "regional_cmn", "csw") or not 1. <= r["duration"] <= 34.
                or r.get("review") in ("rejected", "filtered_batch")
                or re.search(r"[<>\[\]{}]", r["text"])):
            continue
        rows.append((r["duration"], [(root, r)]))
        mix[root.name, lang] += 1
    print("Reader examples", dict(mix), "hours", round(sum(d for d, _ in rows)/3600, 2), flush=True)
    return rows


def indexed_replies(rows, index, *, switches=False):
    # A crop is relative to its parent turn, which can itself be part of a
    # longer recording. Keep the original shard offset and decode only once.
    parents = {(r["source"], r["id"]): (root, r)
               for seconds, clips in rows if len(clips) == 1 and 4 <= seconds <= 34
               for root, r in clips}
    with gzip.open(index, "rt") as f:
        for reply in map(json.loads, f):
            root, r = parents[reply["source"], reply["id"]]
            if bucket(r) not in (("en", "csw") if switches else ("cmn", "csw")):
                continue
            a, b = reply["start"], reply["end"]
            base = r.get("turn", r.get("span", (0,)))[0]
            text = reply["text"]
            parent = " " + " ".join(caption_units(r["text"])[0]) + " "
            phrase = " " + " ".join(caption_units(text)[0]) + " "
            if not 0 <= a < b <= round((r["duration"]+.25)*16000) or phrase not in parent:
                raise ValueError("A short reply must be a span of its approved parent recording")
            # A reply can be monolingual even when its full recording switches languages.
            lang = "en" if text.isascii() else "cmn"
            mixed = lang == "cmn" and bool(re.search("[a-z]", text))
            item = dict(r, text=text, turn=[base+a, base+b], duration=(b-a)/16000,
                        recording_duration=r.get("recording_duration", r["duration"]),
                        lang=lang, is_csw=mixed, group="csw" if mixed else lang)
            yield item["duration"], [(root, item)]


def spoken_turns(rows, index):
    # The same recording can supply several independent risk targets. Preserve
    # the parent ID for the audio loader and disambiguate by absolute samples.
    selected = []
    for duration, [(root, row)] in indexed_replies(rows, index):
        row["choice_id"] = (row["id"], *row["turn"])
        selected.append((duration, [(root, row)]))
    return selected


def read(group, *, channel=None, seed=0, step=0, turns=False):
    waves,texts = zip(*(utterance(clips) for _,clips in group),strict=True)
    if turns:
        from songyan_omni.acoustic_channel import join_turns
        waves, texts = join_turns(waves, texts, seed, step)
    if channel is not None:
        waves = channel.augment(waves, seed, step)
    return waves,texts


def sources(args):
    data = packed_recordings(args.packed.parent, json.loads(args.packed.read_text()), selected_ids(args.eligible))
    # Keep the crop and its full context together if the training set is
    # subsequently split. A crop alone is not an independent recording.
    parents = {}
    rows = []
    for source in [reference_recordings(data), *(spoken_turns(data, p) for p in args.turns)]:
        for seconds, [(root, entry)] in source:
            if .6 <= seconds <= 24.:
                identity = entry["source"], entry["id"]
                parent = parents.setdefault(identity, len(parents))
                rows.append((seconds, [(root, entry)], parent, bucket(entry)))
    rows.sort(key=lambda r:r[0])
    print("Training", len(rows), len(parents), "parents", Counter(r[-1] for r in rows),
          "hours", round(sum(r[0] for r in rows)/3600, 3), flush=True)
    return rows


def restore_entries(packed, labels):
    """Resolve saved training phrases against the original archive, in saved order."""

    keys = {key for _, key, _, _ in labels}
    if not keys:
        return
    parents = {}
    for root, row in packed_records(packed.parent, json.loads(packed.read_text())):
        key = row["source"]+"\t"+str(row["id"])
        if key in keys:
            parents[key] = root, row
    # The read-speech shards sit beside the dialogue packs and use their own
    # reader split. Restore only the recorded training IDs, never an entire tar.
    books = {k for k in keys if k.startswith("openslr/librispeech_asr:")}
    if books:
        root = packed.parent/"approvedBooks"
        with gzip.open(root/"train.jsonl.gz", "rt") as f:
            for row in map(json.loads, f):
                key = row["source"]+"\t"+str(row["id"])
                if key in books:
                    require_training(row)
                    parents[key] = root, row
    for location, key, group, text in labels:
        root, row = parents[key]
        if isinstance(location, list):
            # Saved bounds are absolute even for a parent clipped from a longer file.
            lo, hi = location
            base = row.get("turn", row.get("span", (0,)))[0]
            parent = " " + " ".join(caption_units(row["text"])[0]) + " "
            phrase = " " + " ".join(caption_units(text)[0]) + " "
            if not base <= lo < hi <= base + round((row["duration"]+.25)*16000) or phrase not in parent:
                raise ValueError("Short answer no longer matches the original recording")
            row = dict(row, turn=location, text=text, duration=(hi-lo)/16000,
                       recording_duration=row.get("recording_duration", row["duration"]))
        elif row["text"].strip().rstrip("。") != text.strip().rstrip("。"):
            raise ValueError("Training transcript changed")
        yield root, row, group


def corrupt(waves, rooms, seed, step, *, include_clean=True):
    """Keep the transcript and all timing, including leading and trailing pauses."""
    if rooms is None:
        return waves
    rng = np.random.default_rng([seed, step, 13911])
    result = []
    for i, x in enumerate(waves):
        # The paired objective already includes every original waveform.
        u = rng.random() if include_clean else rng.uniform(.25, 1.)
        if u < .25:
            result.append(x)
            continue
        if u < .9:
            other = None
            speaker = rng.random() < .28
            if speaker and len(waves)>1 and rng.random() < .5:
                j = (i+int(rng.integers(1, len(waves))))%len(waves)
                partner = waves[j]
                # Avoid presenting a second foreground or repeating a short
                # interfering voice. Never use an evaluation clip as a donor.
                delta = abs(len(partner)-len(x))
                offset = int(rng.integers(delta+1))
                if len(partner) < len(x):
                    other = np.pad(partner, (offset, delta-offset))
                else:
                    other = partner[offset:offset+len(x)]
                if np.mean(other**2) < 1.e-10:
                    other = None
            x = rooms.mix(x, rng, competing=speaker, other=other,
                          snr_db=rng.uniform(7., 17.) if speaker else rng.uniform(2., 18.),
                          wet=rng.uniform(.45, 1.))
        if u >= .9 or rng.random() < .18:
            x = opus(x, int(rng.choice([10, 14, 16, 20, 28])))
        # The far microphone and the headset need not have matching gain.
        result.append((x*np.float32(10.**rng.uniform(-.8, 0.))).astype(np.float32))
    return result
