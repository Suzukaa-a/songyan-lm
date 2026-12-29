#!/usr/bin/env python3
"""Synthesize selected passages in stock Kokoro voices. No reference audio is used.

Usage: python scripts/read_encyclopedia.py --input public_text/passages --out narration \
    --edition en --lane 0 --lanes 2 --count 2400
"""

import argparse
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import random
import tarfile
import time

import numpy as np
import soundfile as sf
import torch

from songyan_omni.data_utils import check_audio_hygiene

MODEL = "hexgrad/Kokoro-82M"
TRAIN = {"en": ["af_heart", "am_michael", "am_fenrir", "bf_emma", "bm_george"],
         "zh": ["zf_xiaobei", "zm_yunxi", "zf_xiaoxiao"]}
HELD = {"en": "af_bella", "zh": "zm_yunjian"}


def inputs(args):
    selected = set(json.load(gzip.open(args.input/"eligible.json.gz"))[args.edition])
    with gzip.open(args.input/(args.edition+".jsonl.gz")) as f:
        rows = [json.loads(line) for i, line in enumerate(f) if i in selected]
    # Prefer full clauses. The validation voice and article identifiers occur only on this side.
    rows = [r for r in rows if (len(r["text"].split()) >= 16 if args.edition == "en" else len(r["text"]) >= 40)]
    dev = rows[:args.validation] if args.lane == 0 else []
    train = rows[args.validation:][args.lane::args.lanes]
    return [("held", dev), ("train", train[args.start:args.start+args.count])]


# Approximate written units per second at each stock voice's default pace.
PACE = {"af_heart": 2.5, "am_michael": 2.5, "am_fenrir": 3.15, "bf_emma": 3., "bm_george": 2.65,
        "zf_xiaobei": 6., "zm_yunxi": 6.5, "zf_xiaoxiao": 6.1}


def paragraph_speed(voice, text, seconds):
    units = len(text) if voice.startswith("z") else len(text.split())
    return round(max(.68, min(1.14, units / (PACE[voice]*seconds))), 3)


def render(engine, voice, text, speed, lang):
    from scipy.signal import resample_poly

    audio = [r.audio.numpy() for r in engine(text, voice=voice, speed=speed, split_pattern=None)
             if r.audio is not None]
    if not audio:
        return None, "empty"
    y = resample_poly(np.concatenate(audio), 2, 3).astype("float32")
    ok, reason, _ = check_audio_hygiene(y, min_dur=2., max_dur=33.)
    if not ok:
        return None, reason
    rate = (len(text.split()) if lang == "en" else len(text)) * 16000 / len(y)
    limits = (1.1,4.9) if lang == "en" else (2.1,8.8)
    if not limits[0] <= rate <= limits[1]:
        return None, "rate"
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="OGG", subtype="OPUS")
    return (buf.getvalue(), len(y)/16000.), "ok"


def write(archive, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    offset = archive.offset + 512
    archive.addfile(member, io.BytesIO(data))
    return offset


@torch.inference_mode()
def main(args):
    from kokoro import KModel, KPipeline
    args.out.mkdir(parents=True, exist_ok=True)
    edition = args.edition
    model = KModel(repo_id=MODEL).cuda().eval()
    ids = "ab" if edition == "en" else "z"
    pipes = {k: KPipeline(lang_code=k, repo_id=MODEL, model=model) for k in ids}
    print("Ready", edition, args.lane, torch.cuda.get_device_name(), flush=True)
    credit = (args.input/"source.json").read_bytes()
    for split, rows in inputs(args):
        names = [HELD[edition]] if split == "held" else TRAIN[edition]
        for block in range(0, len(rows), args.shard):
            shard = rows[block:block+args.shard]
            stem = f"{split}_{edition}_{args.lane}_{shard[0]['id']}"
            dest = args.out/(stem+".tar")
            if dest.exists():
                print("Present", dest, flush=True)
                continue
            counts, seconds, labels = Counter(), 0., []
            tmp = dest.with_suffix(".partial")
            start = time.monotonic()
            with tarfile.open(tmp, mode="w:", format=tarfile.GNU_FORMAT) as archive:
                for i, row in enumerate(shard):
                    seed = int(row["id"]) + (400000000 if edition=="zh" else 0)
                    rng = random.Random(seed)
                    voice = rng.choice(names)
                    speed = (paragraph_speed(voice, row["text"], rng.uniform(25., 29.))
                             if args.long_readings and split == "train" else round(rng.uniform(.91,1.13), 3))
                    torch.manual_seed(seed)
                    sample, reason = render(pipes[voice[0]], voice, row["text"], speed, edition)
                    counts[reason] += 1
                    if sample:
                        blob, duration = sample
                        member = f"wiki_{edition}_{row['id']}.ogg"
                        offset = write(archive, member, blob)
                        language = "en" if edition == "en" else "cmn"
                        record = dict(row, lang=language, source=f"wikimedia/wikipedia:{edition}:kokoro",
                                      voice=voice, speed=speed, seed=seed, member=member, tar=dest.name,
                                      size=len(blob), offset=offset, duration=duration, is_synth=True,
                                      is_csw=False, is_regional=False, group=language)
                        labels.append(json.dumps(record,ensure_ascii=False,separators=(",",":")))
                        seconds += duration
                    if i in (0, 15) or (i+1)%100==0:
                        print("Reading", stem, i+1, round(seconds,1), round(time.monotonic()-start,1),flush=True)
                write(archive, "rows.jsonl", ("\n".join(labels)+"\n").encode())
                write(archive, "source.json", credit)
            if not labels:
                raise ValueError("No usable speech in "+stem)
            tmp.replace(dest)
            print("Complete", dest.name, dest.stat().st_size, len(labels), round(seconds,1),
                  dict(counts), round(seconds/(time.monotonic()-start),1),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--edition", choices=["en","zh"], required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--lanes", type=int, default=2)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1800)
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--shard", type=int, default=320)
    parser.add_argument("--long-readings", action="store_true",
                        help="Set the speaking rate for a connected training passage of about 27 seconds")
    main(parser.parse_args())

