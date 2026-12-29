#!/usr/bin/env python3
"""Index verified real speech in uncompressed tar shards and isolate typing and speech tests.

Usage: PYTHONPATH=src python scripts/prepare_unified_speech.py --golden DIR --sources DIR ... --out DIR
"""

import argparse
import json
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from songyan_omni.data_utils import to_simplified, decode_audio_bytes_16k, is_wild_csw
from songyan_omni.eval_isolator import EvalIsolator, uses_qwen_asr_transcript
from songyan_omni.golden import load_clips
from songyan_omni.train_utils import ShardedSpeechCorpus


# Only accept audited manifest names. The YouTube-Cantonese-Emilia card licenses code only.
APPROVED = {
    "openslr/slr33_aishell1", "openslr/slr93_aishell3", "changelinglab/thchs30-segment:slr18",
    "liugztat/Southwestern_Mandarin_Dialectal_Expressions_Speech",
    "fsicoli/common_voice_22_0:zh-CN", "fsicoli/common_voice_22_0:zh-TW",
    "fsicoli/common_voice_22_0:en", "fsicoli/common_voice_22_0:yue", "espnet/yodas3.1:yue",
    "cantonese-dev/cantonese-hk-8545:train", "espnet/yodas-granary:en",
    "TTS-AGI/emilia-yodas:CMN", "TTS-AGI/emilia-yodas:EN", "TTS-AGI/emilia-yodas:ZH",
    "emilia_yodas_real_csw", "emilia_yodas_wild_zh", "yodas31_wild_zh", "yodas31_zh_real_csw",
    "yodas2_zh000_real_csw", "yodas2_zh000_exp", "yodas2_zh000_exp_csw",
}


def isolate(golden: Path, ime: Path) -> EvalIsolator:
    iso = EvalIsolator.load(golden / "eval_isolator_v10.json")
    for clip in load_clips(golden):
        iso.add_sample(clip.text, clip.uid)
        iso.add_sample(to_simplified(clip.text))
    for name in ("benchmark_cases", "benchmark_v2", "benchmark_slang_long"):
        for group in json.loads((ime / f"{name}.json").read_text()).values():
            if isinstance(group, list):
                for row in group:
                    ctx = row["context"]
                    iso.add_sample(ctx)
                    for ans in row.get("acceptable", row.get("expected_any", [row.get("target", "")])):
                        iso.add_sample(ctx + ans)
    for layout in json.loads((ime / "typo_benchmark_v1.json").read_text())["splits"].values():
        for rows in layout.values():
            for row in rows:
                iso.add_sample(row["text"])
    print("Isolated", len(iso.audio_ids), "recording IDs,", len(iso.exact_hashes), "texts,",
          len(iso.ngram_hashes), "phrases", flush=True)
    return iso


def stage(dirs, output):
    dest = output / "real_shards"
    dest.mkdir(parents=True, exist_ok=False)
    excluded = Counter()
    for path in sorted(p for d in dirs for p in (d / "real_shards").glob("*.jsonl")):
        tar = path.with_suffix(".tar")
        if not tar.is_file():
            raise FileNotFoundError(tar)
        keep = []
        for line in path.open():
            row = json.loads(line)
            if uses_qwen_asr_transcript(row):
                excluded["prior_asr_relabel"] += 1
                continue
            if row["source"] not in APPROVED:
                excluded[row["source"]] += 1
                continue
            # Web captions sometimes cover only part of the audio even at 15–20% MER.
            if row["source"] == "espnet/yodas3.1:yue" and not 0 <= row["teacher_mer"] <= .08:
                excluded["yue_caption_disagreement"] += 1
                continue
            duration = float(row.get("dur") or row.get("duration") or 0)
            if not 0.3 <= duration <= 35:
                excluded["duration"] += 1
                continue
            if row.get("is_csw") and not is_wild_csw(row["text"]):
                row["is_csw"] = False
                line = json.dumps(row, ensure_ascii=False) + "\n"
            keep.append(line)
        if keep:
            (dest / tar.name).symlink_to(tar.resolve())
            (dest / path.name).write_text("".join(keep))
    print("Excluded", dict(excluded), flush=True)


def index(corpus, out):
    records = defaultdict(list)
    for key, pool in corpus.train_by_source.items():
        for item in pool:
            records[item["tar"]].append((key, item))
    for item in corpus.val_items:
        records[item["tar"]].append(("val", item))

    by_source, seconds, text_checks = Counter(), Counter(), {}
    sample_rng = random.Random(174)
    with (out / "train.jsonl").open("w") as train, (out / "val.jsonl").open("w") as val:
        for name, rows in records.items():
            with tarfile.open(name, "r:") as tf:
                pos = {m.name: (m.offset_data, m.size) for m in tf if m.isfile()}
            tar = Path(name)
            with tar.open("rb") as f:
                for _, row in sample_rng.sample(rows, min(6, len(rows))):
                    offset, n = pos[row["member"]]
                    f.seek(offset)
                    wave = decode_audio_bytes_16k(f.read(n))
                    if wave is None or abs(len(wave) / 16000 - row["duration"]) > 0.2:
                        raise ValueError(f"Bad recording or duration {name} {row['member']}")
            for group, row in rows:
                offset, size = pos[row["member"]]
                row.update(offset=offset, size=size, tar=tar.name, group=group)
                if group != "val":
                    source = row["source"]
                    by_source[source] += 1
                    seconds[source] += row["duration"]
                    text_checks.setdefault(source, row["text"][:110])
                print(json.dumps(row, ensure_ascii=False), file=val if group == "val" else train)

    weights = dict(zip(corpus._source_keys, corpus._source_weights, strict=True))
    report = dict(counts=by_source, hours={k: round(v / 3600, 2) for k, v in seconds.items()},
                  total_hours=sum(seconds.values()) / 3600, stats=corpus.stats, weights=weights,
                  shares=corpus.compute_bucket_shares()[0], samples=text_checks)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    (out / "speech.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--ime", type=Path, default=Path("eval"))
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    iso = isolate(args.golden, args.ime)
    stage(args.sources, args.out)
    corpus = ShardedSpeechCorpus(args.out, iso, max_val_samples=500, csw_boost=1.45,
                                 source_weight_mults={"real:yue:": 1.65, "southwestern": 1.6})
    index(corpus, args.out)


if __name__ == "__main__":
    main()
