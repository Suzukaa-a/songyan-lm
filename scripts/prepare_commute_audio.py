#!/usr/bin/env python3
"""Make paired noise and codec conditions from mono 16 kHz float PCM.

Usage: python scripts/prepare_commute_audio.py --root panel --conditions metro10 road5 opus12
Store concatenated audio in original.f32 and utterance lengths in sizes.npy.
Use channel 1 from the DEMAND 16 kHz TMETRO and STRAFFIC archives.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np
import soundfile as sf

SCENES = {"metro": "TMETRO.wav", "road": "STRAFFIC.wav"}
CONDITIONS = ("metro10", "road10", "metro5", "road5", "opus12", "opus24", "metro5opus12", "road5opus12")


def transit_recordings(root):
    scenes = []
    for name in ("TBUS", "PSTATION", "PCAFETER"):
        wave, rate = sf.read(root/(name+".wav"), dtype="float32")
        if rate != 16000 or wave.ndim != 1 or len(wave) < 16000*13:
            raise ValueError(f"Use a mono 16 kHz training recording for {name}")
        scenes.append(wave)
    return scenes


def levels(x, db):
    x = x.astype(np.float32)
    x = x*np.float32(10.**(db/20.)/max(1.e-8,np.sqrt(np.mean(x*x))))
    return x/max(1.,np.max(np.abs(x))/.98)


def excerpts(root, condition):
    sizes = np.load(root/"sizes.npy", allow_pickle=False)
    signal = np.memmap(root/(condition+".f32"), dtype="<f4", mode="c")
    if sizes.ndim != 1 or sizes.min() <= 0 or sizes.sum() != len(signal):
        raise ValueError("Utterance lengths do not match the PCM stream")
    return np.split(signal, sizes.cumsum()[:-1])


def at_snr(speech, ambient, snr):
    # Estimate power over the same active 20 ms intervals in the two signals.
    # Long pauses should not entitle quiet speakers to a quieter background.
    samples = len(speech)
    frames = np.pad(speech, (0, -samples % 320)).reshape(-1, 320)
    power = np.mean(np.square(frames, dtype=np.float64), axis=1)
    live = np.repeat(power > power.max()*1.e-3, 320)[:samples]
    if not np.any(live):
        raise ValueError("Expected an audible foreground")
    noise = ambient[live].astype(np.float64)
    energy = noise @ noise
    if energy <= 1.e-12:
        raise ValueError("Expected an audible ambient recording")
    foreground = speech[live].astype(np.float64)
    gain = np.sqrt((foreground @ foreground) / energy) * 10.**(-snr/20.)
    mixed = speech + np.float32(gain)*ambient
    return mixed/np.float32(max(1., np.max(np.abs(mixed))/.98))


def opus(wave, rate):
    # Ogg carries the encoder pre-skip and final granule. Decoding raw
    # packets without these would shift every utterance and pad its tail.
    common = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1"]
    raw = ["-f", "f32le", "-ac", "1", "-ar", "16000"]
    bitstream = subprocess.run(common+raw+["-i", "-", "-c:a", "libopus", "-b:a", f"{rate}k",
                               "-vbr", "off", "-application", "voip", "-f", "ogg", "-"],
                               input=wave.astype("<f4", copy=False).tobytes(), check=True, stdout=subprocess.PIPE)
    decoded = subprocess.run(common+["-i", "-"]+raw+["-"], input=bitstream.stdout,
                             check=True, stdout=subprocess.PIPE)
    result = np.frombuffer(decoded.stdout, dtype="<f4")
    if len(result) != len(wave):
        raise ValueError(f"Unexpected Opus delay or padding: {len(result)} vs {len(wave)}")
    return result


def make(root, conditions, workers, seed):
    start = time.monotonic()
    originals = excerpts(root, "original")
    for name in conditions:
        out = root/(name+".f32")
        if out.exists():
            raise FileExistsError(out)
        base, _, rate = name.partition("opus")
        if base:
            scene = next(k for k in SCENES if base.startswith(k))
            signal, hz = sf.read(root/SCENES[scene], dtype="float32")
            if signal.ndim != 1 or hz != 16000 or not np.isfinite(signal).all():
                raise ValueError("Expected one channel of the 16 kHz field recording")
            snr = int(base[len(scene):])
            # Use the same stretch of sound at each level and before encoding.
            rng = np.random.default_rng([seed, list(SCENES).index(scene)])
            offsets = rng.integers(0, len(signal)+1-np.array(list(map(len, originals))))

        def transform(item):
            i, wave = item
            if base:
                off = offsets[i]
                wave = at_snr(wave, signal[off:off+len(wave)], snr)
            return opus(wave, int(rate)) if rate else wave

        tmp = out.with_suffix(".partial")
        with ThreadPoolExecutor(workers) as pool, tmp.open("wb") as f:
            for wave in pool.map(transform, enumerate(originals)):
                f.write(wave.astype("<f4", copy=False).tobytes())
        tmp.replace(out)
        print("Ready", name, len(originals), out.stat().st_size, round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=26618)
    args = p.parse_args()
    make(**vars(args))
