#!/usr/bin/env python3
"""Create an ASR calibration panel with held-out short, long and nonspeech conditions.

Usage: PYTHONPATH=src python scripts/prepare_speech_validation.py --speech DIR \
  --common-voice DIR --golden DIR --out DIR
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import tarfile

import numpy as np
import soundfile as sf

from prepare_common_voice import transcripts
from songyan_omni.data_utils import decode_audio_bytes_16k, is_wild_csw, to_simplified, tokenize_for_mer
from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.golden import load_clips
from songyan_omni.utterance import development_clips, join_text


def normalized(text):
    return normalize_for_isolation(to_simplified(text))


def grams(value):
    for i in range(len(value)-11):
        yield value[i:i+12]


def independent(rows, golden, index):
    members, exact, substrings = set(), set(), set()
    candidates = {normalized(r["text"]) for r in rows}
    wanted = {g for t in candidates for g in grams(t)}

    def exclude(text, member):
        value = normalized(text)
        if value in candidates:
            exact.add(value)
        substrings.update(g for g in grams(value) if g in wanted)
        if "common_voice" in member:
            members.add(member.rsplit("/", 1)[-1])

    for clip in load_clips(golden):
        exclude(clip.text, clip.uid)
    for source in (index / "train.jsonl", index / "val.jsonl"):
        with source.open() as f:
            for record in map(json.loads, f):
                exclude(record["text"], record["member"])
    for row in rows:
        text = normalized(row["text"])
        if text in exact or row["name"] in members or any(g in substrings for g in grams(text)):
            continue
        exact.add(text)
        yield row


def common_voice(directory, rng):
    candidates = []
    for name, lang in (("zh-CN", "cmn"), ("zh-TW", "cmn"), ("yue", "yue"), ("en", "en")):
        labels = {r["path"]: r["sentence"].strip() for r in
                  transcripts(directory/"transcript"/name/"dev.tsv")
                  if int(r["up_votes"]) >= 2 and int(r["down_votes"]) == 0}
        archive = directory/"audio"/name/"dev"/f"{name}_dev_0.tar"
        pools = defaultdict(list)
        with tarfile.open(archive) as tar:
            for member in tar:
                key = Path(member.name).name
                text = labels.get(key)
                if not text or not tokenize_for_mer(text):
                    continue
                group = "csw" if is_wild_csw(text) else lang
                pools[group].append(dict(name=key, archive=archive, size=member.size, offset=member.offset_data,
                                         text=text, group=group, lang=lang))
        for group, pool in pools.items():
            rng.shuffle(pool)
            # A tiny file can be either a short phrase or a truncated sentence.
            # Use the label length to sample, and PCM duration to assign each clip.
            threshold = 6 if group == "en" else 10
            concise = [r for r in pool if len(tokenize_for_mer(r["text"])) <= threshold]
            candidates.extend(concise[:1600] + pool[:2400])
    rng.shuffle(candidates)
    return candidates


def usable_duration(text, lang, seconds):
    # A broad physical bound only. No hypothesis participates in deciding whether a clip is valid.
    n = len(tokenize_for_mer(text, lang=lang))
    rate = n / seconds
    return (.6 <= rate <= 5.) if lang == "en" else (.8 <= rate <= 8.)


def interference(rng, k):
    n = int(rng.uniform(.6, 9.)*16000)
    t = np.arange(n)/16000.
    if k%4 == 0:
        return np.zeros(n, dtype=np.float32)
    if k%4 == 1:
        # Damped impacts with independent intervals.
        a = rng.exponential(.18, int(14*t[-1])).cumsum()
        pulses = np.zeros(n)
        pulses[(a[a < t[-1]]*16000).astype(int)] = 1.
        h = np.exp(-t[:1400]*rng.uniform(35, 120))*np.sin(2*np.pi*t[:1400]*rng.uniform(100, 2300))
        z = np.convolve(pulses, h, mode="full")[:n]
    elif k%4 == 2:
        z = np.sin(t*2*np.pi*(rng.uniform(200, 2000)+t*rng.uniform(30, 320)))
        z *= np.minimum(1., 4.*np.maximum(0., np.sin(2*np.pi*t*rng.uniform(1., 7.))))
    else:
        z = rng.normal(size=n)
        z = np.convolve(z, np.hanning(rng.integers(9, 201)), mode="same")
    return (z*rng.uniform(.008, .45)/max(.001, np.abs(z).max())).astype(np.float32)


def build(args):
    rng = random.Random(216721)
    proposed = common_voice(args.common_voice, rng)
    print("CV candidates", len(proposed), flush=True)
    clean = list(independent(proposed, args.golden, args.speech))
    print("Disjoint", len(clean), flush=True)
    args.out.mkdir(exist_ok=False, parents=True)
    manifest, counts, bins = [], Counter(), defaultdict(list)

    def add(split, uid, lang, text, wave):
        filename = f"{len(manifest):05d}.flac"
        sf.write(args.out/filename, wave, 16000, subtype="PCM_16")
        manifest.append(dict(split=split, id=uid, lang=lang, text=text, file=filename, seconds=len(wave)/16000))
        counts[split] += 1

    for clip in development_clips(args.speech, independent=True):
        if clip.text and clip.split.startswith("short_"):
            add(clip.split, clip.uid, clip.lang, clip.text, clip.load())
    excluded = Counter()
    for r in clean:
        if r["group"] in ("en", "cmn") and len(bins[r["group"]]) >= 580:
            if len(tokenize_for_mer(r["text"])) > 16:
                continue
        with r["archive"].open("rb") as f:
            f.seek(r["offset"])
            pcm = decode_audio_bytes_16k(f.read(r["size"]))
        if pcm is None or len(pcm) < 8000 or len(pcm) > 15*16000:
            continue
        if np.max(abs(pcm)) < .01:
            continue
        g = r["group"]
        if not usable_duration(r["text"], r["lang"], len(pcm)/16000):
            excluded[g] += 1
            continue
        if len(pcm) < 2*16000 and counts["brief_"+g] < 128:
            add("brief_"+g, r["name"], r["lang"], r["text"], pcm)
        elif g == "csw" and counts["cv_csw"] < 128:
            add("cv_csw", r["name"], r["lang"], r["text"], pcm)
        elif 4*16000 <= len(pcm) and g in ("cmn", "en") and len(bins[g]) < 580:
            bins[g].append((r["name"], r["text"], pcm))
    print("Outside duration bounds", dict(excluded), flush=True)
    for group, pool in bins.items():
        items, samples = [], 0
        for record in pool:
            if counts["joined_"+group] == 80:
                break
            if samples+len(record[2]) > 34*16000:
                continue
            items.append(record)
            samples += len(record[2])
            if samples >= 24*16000:
                keys, words, audio = zip(*items)
                add("joined_"+group, "+".join(keys), group, join_text(words), np.concatenate(audio))
                items, samples = [], 0
    generator = np.random.default_rng(20146)
    for i in range(96):
        add("halluc_synthetic", str(i), "cmn", "", interference(generator, i))
    with (args.out/"clips.jsonl").open("x") as f:
        for row in manifest:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print("Split counts", dict(counts), "seconds", round(sum(r["seconds"] for r in manifest), 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("speech", "golden", "common-voice", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    build(p.parse_args())
