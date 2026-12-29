#!/usr/bin/env python3
"""Audit TaiMECS and clean YODAS mixed speech against the Songyan ASR training sets.

Usage: PYTHONPATH=src python scripts/prepare_switch_panel.py --input extdata \
  --base corpus_plus_fixed corpus_hy4 --out switch_panel --typing typing_clean/full_typing.jsonl \
  --extra typing_fixed --tokenizer tokenizer_v10.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from songyan_omni.data_utils import decode_audio_bytes_16k, to_simplified
from songyan_omni.eval_isolator import normalize_for_isolation


def norm(text):
    return normalize_for_isolation(to_simplified(text))


def phrases(text):
    return {text[i:i+12] for i in range(len(text)-11)}


def source_ids(rows):
    ids = set()
    for row in rows:
        # Older Emilia manifests keep the video key between underscores.
        for name in ("original_id", "id"):
            value = row.get(name, "")
            ids.update(re.findall(r"(?:^|[:_])([\w-]{11})(?=[:_-]|$)", value, re.ASCII))
    return ids


def read_panel(root):
    import pyarrow.parquet as pq

    for line in (root / "tai" / "metadata.jsonl").open():
        item = json.loads(line)
        key = Path(item["file_name"]).name
        yield dict(split="tai_"+item["source"], id="tai_"+Path(key).stem, lang="cmn", text=item["text"],
                   file=key, source="JacobLinCool/TaiMECS", license="CC-BY-4.0")
    for file in sorted((root/"yodas"/"clean").glob("*.parquet")):
        split = file.stem.split("-")[0]
        rows = pq.read_table(file, columns=["id", "session_id", "text"])
        for row in rows.to_pylist():
            if re.search("[A-Za-z]{2}", row["text"]) and re.search(r"[\u3400-\u9fff]", row["text"]):
                yield dict(split="yodas_"+split, id=row["id"], lang="cmn", text=row["text"],
                           session=row["session_id"], source="georgechang8/code_switch_yodas_zh",
                           license="CC-BY-3.0")


def typing_targets(manifest, extra, tokenizer):
    with manifest.open() as f:
        for r in map(json.loads, f):
            yield r["text"]
    if extra:
        import numpy as np
        from songyan_omni.tokenizer import SongyanUnifiedTokenizer

        tok = SongyanUnifiedTokenizer.load(tokenizer)
        info = json.loads((extra/"typing.json").read_text())
        count = sum(info["extension"]["sequences"].values())
        seq = np.memmap(extra/"ids.u16", mode="r", dtype="<u2")
        index = np.memmap(extra/"index.u32", mode="r", dtype="<u4").reshape(-1, 4)
        for a, length, start, _ in index[len(index)-count:]:
            yield tok.decode(seq[a+start:a+length].tolist())


def blocked_by_training(candidates, roots, typing=()):
    exact, grams = defaultdict(set), defaultdict(set)
    for row in candidates:
        text = norm(row["text"])
        exact[text].add(row["id"])
        for phrase in phrases(text):
            grams[phrase].add(row["id"])
    seen, overlap, videos, files = set(), set(), set(), set()
    for root in roots:
        # Include source IDs from the raw shard lists even when an older index
        # kept only the audio archive member. A stricter holdout is preferable.
        for path in sorted((root/"real_shards").glob("*.jsonl")):
            resolved = path.resolve()
            if resolved in files:
                continue
            files.add(resolved)
            with path.open() as f:
                videos.update(source_ids(map(json.loads, f)))
        with (root/"train.jsonl").open() as f:
            for row in map(json.loads, f):
                text = norm(row["text"])
                seen.update(exact.get(text, ()))
                for phrase in phrases(text):
                    overlap.update(grams.get(phrase, ()))
        print("Checked", root.name, len(seen), "exact", len(overlap), "phrase", len(videos), "IDs", flush=True)
    for item in typing:
        text = norm(item)
        seen.update(exact.get(text, ()))
        for i in range(len(text)-11):
            if match := grams.get(text[i:i+12]):
                overlap.update(match)
    return seen, overlap, videos


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, nargs="+", required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--typing", type=Path, required=True)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    args = ap.parse_args()
    if args.extra and not args.tokenizer:
        ap.error("Specify the matching tokenizer for the extended keyboard data")
    candidates = list(read_panel(args.input))
    counts = defaultdict(Counter)
    for r in candidates:
        counts[r["split"]]["raw"] += 1
    print("Panel", dict(counts), flush=True)
    targets = typing_targets(args.typing, args.extra, args.tokenizer)
    seen, overlap, videos = blocked_by_training(candidates, args.base, targets)
    chosen, distinct = {}, set()
    for row in candidates:
        key, split = row["id"], row["split"]
        session = row.get("session")
        stats = counts[split]
        if session and session in videos:
            stats["same_video"] += 1
        if key in seen:
            stats["exact"] += 1
        elif key in overlap:
            stats["shared_phrase"] += 1
        elif session and session in videos:
            stats["video_only"] += 1
        elif norm(row["text"]) in distinct:
            stats["duplicate"] += 1
        else:
            distinct.add(norm(row["text"]))
            stats["eligible"] += 1
            chosen[key] = row

    dest = args.out
    dest.mkdir(exist_ok=False, parents=True)
    (dest/"audio").mkdir()
    evals = []
    with (dest/"new_train_candidates.jsonl").open("w") as f:
        for key, row in chosen.items():
            if row["split"] == "yodas_train":
                print(json.dumps(row, ensure_ascii=False), file=f)
            elif row["split"].startswith("tai_"):
                raw = (args.input/"tai"/row["file"]).read_bytes()
                row["file"] = "audio/"+row["file"]
                (dest/row["file"]).write_bytes(raw)
                evals.append(row)
    for file in sorted((args.input/"yodas"/"clean").glob("test-*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(64, columns=["id", "audio"]):
            for source in batch.to_pylist():
                row = chosen.get(source["id"])
                if not row:
                    continue
                key = Path(row["id"]).name
                row["file"] = "audio/"+key+".wav"
                (dest/row["file"]).write_bytes(source["audio"]["bytes"])
                evals.append(row)
    with (dest/"clips.jsonl").open("w") as out:
        for row in evals:
            wav = decode_audio_bytes_16k((dest/row["file"]).read_bytes())
            if wav is None or len(wav) < 6400 or len(wav) > 35*16000:
                counts[row["split"]]["length_or_decode"] += 1
                continue
            row["seconds"] = len(wav)/16000
            counts[row["split"]]["evaluated"] += 1
            print(json.dumps(row, ensure_ascii=False), file=out)
    report = json.dumps(counts, indent=2)
    (dest/"audit.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()

