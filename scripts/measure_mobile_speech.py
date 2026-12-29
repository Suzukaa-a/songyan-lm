#!/usr/bin/env python3
"""Measure a release keyboard → speech → keyboard round trip in a fresh process per clip.

Usage: PYTHONPATH=src python scripts/measure_mobile_speech.py --build build --bundle mobile \
    --tier S --recordings DIR
The layout is the one produced by package_mobile.py. Run without other CPU workloads.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from platform import machine, system
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

from songyan_omni.golden import load_clips


def samples(recordings):
    by_group = defaultdict(list)
    for c in load_clips(recordings):
        by_group[c.split].append(c)
    english = [by_group["contextasr_en"][i] for i in (1, 31, 78)]
    mandarin = by_group["contextasr_cmn"][1]
    for c in (*english, mandarin, by_group["ascend_csw"][1]):
        yield [c]
    for name in ("ascend_zh", "ascend_csw", "cs_dialogue_test", "wsyue_asr_eval",
                 "contextasr_cmn", "wsc_chuan_mandarin"):
        for i in (5, 17, 52):
            yield [by_group[name][i]]
    # These exercise multiple windows and PCM storage. They have no accuracy labels.
    yield english
    yield [mandarin] * 3


def compare(reference, build, files, recordings, tier):
    """Check the decoded text, end condition and language decision in live sessions."""
    from contextlib import ExitStack
    from eval_mobile_runtime import Session

    library = "libsongyan_mobile.dylib" if system() == "Darwin" else "libsongyan_mobile.so"
    with ExitStack() as stack:
        sessions = []
        for path in (reference, build):
            session = Session(path/library, files["keyboard.sym"], 1024)
            stack.callback(session.close)
            session.attach(files["audio.syma"])
            session.attach_english(files["english.syen"])
            session.attach_phrase_index(files["phrases.sypi"])
            if tier == "M":
                session.attach_mandarin(files["mandarin.symr"].parent)
                session.attach_mandarin_gate(files["mandarin.syrg"])
            sessions.append(session)
        count = english = 0
        for group in samples(recordings):
            pcm = np.concatenate([clip.load() for clip in group])
            old, new = [s.transcribe_routed(pcm) for s in sessions]
            if new != old:
                raise RuntimeError(f"Output changed in {group[0].split} on example {count+1}")
            count += 1
            english += new[2]
        print("Matched", tier, count, "English", english, flush=True)


def measure(build, files, recordings, tier):
    print("Engine", system(), machine(), tier, flush=True)
    rows = defaultdict(list)
    suffix = ["spelling.sykl", "pronunciations.syph", "english.syen", "phrases.sypi"]
    if tier == "M":
        suffix.extend(["mandarin.symr", "mandarin.syma", "mandarin.syrg"])
    for group in samples(recordings):
        with NamedTemporaryFile(suffix=".pcm") as rec:
            for clip in group:
                rec.write(clip.load().astype("<f4", copy=False).tobytes())
            rec.flush()
            cmd = [build/"test_mobile"]
            if "keyboard.syla" in files:
                cmd.extend(["--prior", files["keyboard.syla"]])
            cmd.extend([files["keyboard.sym"], files["audio.syma"], rec.name, "routed",
                        *(files[name] for name in suffix)])
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
            report = json.loads(result.stdout.splitlines()[-1])
        if report["stop"]:
            raise RuntimeError(f"Output truncated in {group[0].split}")
        audio = report["samples"]/16000.
        seconds = report["total_ms"]/1000.
        peak = report["peak"]/2**20
        rows[len(group)].append((audio, seconds, seconds/audio, peak))
        print("Roundtrip", tier, group[0].split, len(group), round(audio, 3),
              round(seconds, 3), round(seconds/audio, 4), round(peak, 3), flush=True)
    for parts, measures in rows.items():
        sound, elapsed, ratio, peak = np.asarray(measures).T
        print("Measured", tier, parts, len(measures), "audio", round(float(sound.sum()), 3),
              "inference", round(float(elapsed.sum()), 3), "RTF", round(float(elapsed.sum()/sound.sum()), 4),
              "p50/p90", np.quantile(ratio, [.5, .9]).round(4), "peak MiB",
              round(float(peak.max()), 3) if peak.max() else "unavailable", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("build", "bundle", "recordings"):
        p.add_argument("--"+option, type=Path, required=True)
    p.add_argument("--tier", required=True, choices=("M", "S"))
    p.add_argument("--compare-build", type=Path, help="Also compare recognition with this Release build")
    args = p.parse_args()
    resources = {file.name: file for folder in [args.bundle, args.bundle/args.tier]
                 for file in folder.iterdir() if file.is_file()}
    measure(args.build, resources, args.recordings, args.tier)
    if args.compare_build:
        compare(args.compare_build, args.build, resources, args.recordings, args.tier)

