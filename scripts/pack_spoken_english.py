#!/usr/bin/env python3
"""Verify continuous English training captions against speech and pack the original labels.

Usage: python scripts/pack_spoken_english.py --labels englishTrial --asr /dev/shm/songyan/refEnglish \
    --scratch /dev/shm/songyan --out englishContinuous --batch 12
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic

import numpy as np
import requests
import torch

from fetch_conversation_training import fetch
from pack_continuous_speech import ORIGIN, save, selections_for
from pack_dialogue_training import lines
from songyan_omni.data_utils import (check_audio_hygiene, compute_normalized_mer,
                                     encode_opus_16k, tokenize_for_mer)

CREDIT = dict(ORIGIN["zh"], subset="data/en")
LABEL = "Moonshine Streaming"


def read_windows(fd, member, windows, scratch):
    # Process the original WebM once. A long talk can exceed a gigabyte in
    # float PCM. Retain only the selected windows when the decoder exits.
    stats = Counter()
    kept = []
    with TemporaryFile(dir=scratch) as pcm:
        end = max(b for _, b, _, _ in windows)
        command = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", "pipe:0",
                   "-t", str(end/1000), "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"]
        raw = os.pread(fd, member.size, member.offset_data)
        result = subprocess.run(command, input=raw, stdout=pcm, stderr=subprocess.PIPE, timeout=240)
        if result.returncode:
            stats["decoder_failure"] += len(windows)
            return kept, stats
        for a, b, text, group in windows:
            if group != "en" or a < 0 or not (7000 <= b-a <= 16000 or 22000 <= b-a <= 34800):
                raise ValueError("Expected an uninterrupted English caption window")
            data = os.pread(pcm.fileno(), (b-a)*64, a*64)
            if len(data) < (b-a)*64-3200:
                stats["timestamp"] += 1
                continue
            clip = np.frombuffer(data, dtype="<f4")
            ok, reason, _ = check_audio_hygiene(clip, min_dur=7. if b-a < 22000 else 22., max_dur=35.)
            if ok:
                kept.append((a, b, text, clip))
            else:
                stats[reason] += 1
    return kept, stats


def extract_windows(path, selections, shard, args, stats):
    from itertools import batched

    with tarfile.open(path, "r:") as pack, ThreadPoolExecutor(args.workers) as pool:
        members = [(Path(f.name).stem, f) for f in pack if f.isfile() and Path(f.name).suffix == ".webm"
                   and Path(f.name).stem in selections]
        for group in batched(members, 2*args.workers):
            results = [(key, pool.submit(read_windows, pack.fileobj.fileno(), f, selections.pop(key), args.scratch))
                       for key, f in group]
            for key, task in results:
                clips, counts = task.result()
                stats.update(counts)
                for a, b, text, clip in clips:
                    yield f"en_{shard:04d}_{key}_{a}_{b}", text, clip
    if selections:
        raise ValueError(f"{len(selections)} English videos missing from {path.name}")


def get_recordings(args, stats):
    index = selections_for(args.labels)
    repo, revision = CREDIT["source"], CREDIT["revision"]
    response = requests.get(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/data/en/audio?limit=1000",
                            timeout=30)
    response.raise_for_status()
    records = {x["path"]: x for x in response.json()}
    for (source, shard), selections in sorted(index.items()):
        if source != "en":
            raise ValueError("Expected the English training selection")
        name = f"data/en/audio/{shard:04d}.tar"
        start = monotonic()
        with TemporaryDirectory(dir=args.scratch) as directory:
            size = fetch(Path(directory), records[name], repository=repo, revision=revision)
            print("English source", shard, size, "videos", len(selections),
                  "seconds", round(monotonic()-start, 2), flush=True)
            yield from extract_windows(Path(directory)/Path(name).name, selections, shard, args, stats)


def agrees(text, hypothesis, *, short=False):
    truth, guess = (tokenize_for_mer(t, lang="en") for t in (text, hypothesis))
    return (len(truth) >= (9 if short else 16) and .90 <= len(guess)/len(truth) <= 1.10
            and compute_normalized_mer(text, hypothesis, lang="en") <= .16)


def readout(args):
    if args.screen:
        from songyan_omni.cross_tokenizer import FireRedAcoustics
        teacher = FireRedAcoustics(args.asr, torch.device("cuda"))
        return "FireRedASR2-AED-CTC", lambda audio: teacher.transcribe_ctc(audio, None)

    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration
    processor = AutoProcessor.from_pretrained(args.asr, local_files_only=True, trust_remote_code=False)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        args.asr, local_files_only=True, dtype=torch.float32, use_kernels=False).cuda().eval()

    def transcribe(audio):
        inputs = processor(audio, sampling_rate=16000, padding=True, return_attention_mask=True,
                           return_tensors="pt").to("cuda")
        cap = int(inputs.attention_mask.sum(-1).max().item()*6.5/16000)
        words = model.generate(**inputs, max_length=cap, do_sample=False)
        return processor.batch_decode(words, skip_special_tokens=True)
    return LABEL, transcribe


def by_length(records, size):
    groups = [[], []]
    for row in records:
        group = groups[len(row[-1]) >= 22*16000]
        group.append(row)
        if len(group) == size:
            yield tuple(group)
            group.clear()
    for group in groups:
        if group:
            yield tuple(group)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.20)
    (args.out/"real_shards").mkdir(parents=True, exist_ok=True)
    reviewer, transcribe = readout(args)
    prefix = "varied" if args.screen else "enraw"
    stats = Counter()
    records, pending = [], []
    seq = size = 0
    t = monotonic()
    with ThreadPoolExecutor(4) as pool:
        for i, batch in enumerate(by_length(get_recordings(args, stats), args.batch)):
            hypotheses = transcribe([w for _, _, w in batch])
            accepted = []
            for (key, text, clip), hyp in zip(batch, hypotheses, strict=True):
                short = len(clip) < 22*16000
                if not agrees(text, hyp, short=short):
                    stats["disagreement"] += 1
                    continue
                stats["short" if short else "long"] += 1
                item = dict(id=key, text=text, lang="en", group="en", is_csw=False,
                            is_regional=False, is_synth=False, duration=len(clip)/16000,
                            source=CREDIT["source"]+":en", review=reviewer, label_source="published transcript")
                accepted.append((item, clip))
            payloads = pool.map(encode_opus_16k, [x for _, x in accepted])
            for (item, _), data in zip(accepted, payloads, strict=True):
                pending.append((item, data))
                size += len(data)+1800
                if size >= 19*1024**2:
                    records.extend(save(args.out, seq, pending, prefix=prefix, credit=CREDIT))
                    pending, size, seq = [], 0, seq+1
            if i % 20 == 0:
                print("English review", i, dict(stats), round(monotonic()-t, 2), flush=True)
    if pending:
        records.extend(save(args.out, seq, pending, prefix=prefix, credit=CREDIT))
    if not records:
        raise ValueError("No matching captions on the selected English recordings")
    (args.out/"train.jsonl").write_bytes(lines(records))
    print("English complete", dict(stats), "hours", round(sum(r["duration"] for r in records)/3600, 3),
          "videos", len({r["id"].split("_")[2] for r in records}), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("labels", "asr", "scratch", "out"):
        p.add_argument("--"+option, type=Path, required=True)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--screen", action="store_true", help="Check the captions with the FireRed acoustic readout")
    run(p.parse_args())
