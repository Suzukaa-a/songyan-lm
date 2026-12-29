#!/usr/bin/env python3
"""Rebuild the training offsets from the isolated labels and the original uncompressed tar files.

Usage: python scripts/recover_speech_offsets.py --labels training/strict/real.jsonl.gz \
       --archives original_audio --out pool
"""
import argparse
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import tarfile

import soundfile as sf


def restore_archive(path, labels):
    """Repackaging may change a filename extension and invalidates any saved byte offsets."""
    matches = {}
    for row in labels:
        key = Path(row["member"]).with_suffix("")
        if key in matches:
            raise ValueError(f"{path.name}: multiple training labels for {key}")
        matches[key] = row
    seen = set()
    with tarfile.open(path, mode="r:") as archive:
        for item in archive:
            if not item.isfile() or not item.name.endswith((".ogg", ".flac", ".wav", ".mp3", ".opus")):
                continue
            key = Path(item.name).with_suffix("")
            if key not in matches:
                continue
            if key in seen:
                raise ValueError(f"{path.name}: ambiguous recordings for {key}")
            seen.add(key)
            label = matches[key]
            data = archive.extractfile(item).read()
            with sf.SoundFile(io.BytesIO(data)) as clip:
                delta = abs(len(clip)/clip.samplerate-label["duration"])
                if delta > .25:
                    raise ValueError(f"{path.name}: duration mismatch for {item.name}")
            yield dict(label, member=item.name, size=item.size, offset=item.offset_data)
    if len(seen) != len(matches):
        raise ValueError(f"{path.name}: missing {len(matches)-len(seen)} recordings")


def recover(opts):
    from collections import defaultdict
    by_file = defaultdict(list)
    names = {p.name for p in opts.archives.glob("*.tar")}
    with gzip.open(opts.labels, "rt") as source:
        for row in map(json.loads, source):
            if row["tar"] in names:
                by_file[row["tar"]].append(row)
    if not by_file:
        raise ValueError("No input archive matches the selected training labels")
    opts.out.mkdir(parents=True,exist_ok=True)
    stats = Counter()
    for name, labels in sorted(by_file.items()):
        src = (opts.archives / name).resolve(strict=True)
        link = opts.out / name
        if not link.exists():
            link.symlink_to(src)
        elif not link.samefile(src):
            raise ValueError(f"{link} already exists with different audio.")
        dest = link.with_suffix(".jsonl")
        if dest.exists():
            raise FileExistsError(dest)
        tmp = dest.with_suffix(".pending")
        with tmp.open("w") as output:
            for row in restore_archive(src,labels):
                print(json.dumps(row, ensure_ascii=False, separators=(",",":")), file=output)
                stats[name] += 1
        tmp.replace(dest)
        print(name,stats[name],flush=True)
    print("Indexed",sum(stats.values()),"recordings in",len(stats),"archives")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("labels","archives","out"):
        p.add_argument("--"+key,type=Path,required=True)
    recover(p.parse_args())
