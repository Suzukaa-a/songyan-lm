#!/usr/bin/env python3
"""Compare recognizers on the same noisy audio without prompts or known language.

Usage: python scripts/validate_mobile_noise.py --bank acoustic_bank --golden public_eval \
    --native native --model mobileM --out noisy_m.npz
Use --expert, --phrases and --mandarin for the complete model. Use --official DIR
alone for an official Qwen baseline or --fire DIR for the AED baseline.
Use --dev-cache DIR/devOnly --noise turns for paired multi-speaker development.
Use --dev-cache DIR/devOnly --noise mandarin to mix in other Mandarin utterances.
Use --noise mandarin-range for the remaining foregrounds at 5, 10, 15 and 20 dB.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from songyan_omni.acoustic_channel import MobileChannel
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import CLEAN_SPLITS, load_clips


def recordings(stem):
    data = np.memmap(stem.with_suffix(".f32"), mode="c", dtype="<f4")
    rows = json.loads(stem.with_suffix(".json").read_text())
    end = np.cumsum([n for n, *_ in rows])
    if end[-1] != len(data):
        raise ValueError("Unmatched PCM and development labels")
    return [(data[stop-n:stop], text, lang, key)
            for stop, (n, text, lang, key) in zip(end, rows, strict=True)]


def development(stem):
    yield from foregrounds(recordings(stem))


def foregrounds(rows):
    rng = np.random.default_rng(18561)
    limits = {"asc_zh": 100, "variedRouteSpeech_cmn": 100, "read_zh": 80,
              "spokenPassage_cmn": 60, "wildPassage_cmn": 60,
              "asc_mixed": 150, "variedRouteSpeech_csw": 150,
              "variedRouteSpeech_yue": 60, "asc_en": 60}
    for name, count in limits.items():
        possible = [i for i, r in enumerate(rows) if r[-1] == name]
        for i in rng.choice(possible, count, replace=False):
            yield int(i), *rows[i]


def competing_mandarin(rows, selected):
    """Draw background turns outside the foreground panel, with no repeated loops."""
    keys = {"read_zh", "asc_zh", "variedRouteSpeech_cmn", "spokenPassage_cmn", "wildPassage_cmn"}
    held = {i for i, *_ in selected}
    donors = [w for i, (w, _, _, key) in enumerate(rows) if i not in held and key in keys]
    for i, wave, *_ in selected:
        rng = np.random.default_rng([21897, i])
        parts = []
        size = 0
        while size < len(wave):
            segment = donors[rng.integers(len(donors))]
            parts.append(segment)
            size += len(segment)
        yield np.concatenate(parts) if len(parts) > 1 else parts[0]


def paired_turns(rows, bank):
    """Use the same utterances for equal levels, alternating levels and reverb."""
    from songyan_omni.train_utils import _fft_convolve_rir

    rng = np.random.default_rng(73804)
    for group, keys in [("casual", {"asc_zh", "wildPassage_cmn"}),
                        ("reading", {"read_zh", "variedRouteSpeech_cmn"})]:
        valid = [i for i, (w, _, _, k) in enumerate(rows)
                 if k in keys and 1. <= len(w)/16000 <= 11.8]
        rng.shuffle(valid)
        for _ in range(96):
            pool = []
            total = 0
            while valid and total < 20*16000:
                i = valid.pop()
                pool.append(i)
                total += len(rows[i][0])+3200
            if total < 18*16000:
                break
            text = "。".join(rows[i][1].strip() for i in pool)
            variants = [[], [], []]
            responses = [bank.rooms[rng.integers(len(bank.rooms))] for _ in range(2)]
            first = int(rng.integers(2))
            for n, i in enumerate(pool):
                w = rows[i][0]
                near = w*np.float32(min(8., .065/max(1.e-5, np.mean(w*w)**.5)))
                seat = (n+first) % 2
                distant = near if seat == 0 else near*np.float32(.25)
                room = _fft_convolve_rir(distant, responses[seat],
                                         wet_mix=.68 if seat == 0 else .83, prealigned=True)
                for parts, frame in zip(variants, [near, distant, room], strict=True):
                    if parts:
                        parts.append(np.zeros(3200, np.float32))
                    parts.append(frame)
            for name, parts in zip(("level", "distant", "reverb"), variants, strict=True):
                wave = np.concatenate(parts)
                wave /= np.float32(max(1., np.abs(wave).max()/.98))
                yield wave, text, "cmn", group+"_"+name


def range_snr(index):
    return (5., 10., 15., 20.)[index % 4]


def prepare(args):
    if args.noise == "turns":
        bank = MobileChannel.load(args.bank, "dev")
        items = sorted(enumerate(paired_turns(recordings(args.dev_cache), bank)),
                       key=lambda x: -len(x[1][0]))
        print("Paired speech", Counter(r[-1] for i, r in items), flush=True)
        return zip(*items, strict=True)
    donors = None
    sweep = args.noise == "mandarin-range"
    if args.noise == "mandarin" or sweep:
        cached = recordings(args.dev_cache)
        rows = list(foregrounds(cached))
        if sweep:
            original = {i for i, *_ in rows}
            rows = [(i, *row) for i, row in enumerate(cached) if i not in original]
        donors = competing_mandarin(cached, rows)
    elif args.golden:
        clips = sorted(load_clips(args.golden), key=lambda c: (c.split, c.uid))
        rows = ((i, c.load(), c.text, c.lang, c.split)
                for i, c in enumerate(clips) if c.split in CLEAN_SPLITS)
    else:
        rows = development(args.dev_cache)
    bank = MobileChannel.load(args.bank, "test" if args.golden else "dev")
    items = []
    for i, wave, ref, lang, k in rows:
        rng = np.random.default_rng([73177 if sweep else 94723, i])
        snr = range_snr(i) if sweep else args.snr
        mixed = bank.mix(wave, rng, competing=args.noise != "ambient", snr_db=snr,
                         other=next(donors) if donors is not None else None)
        items.append((i, (mixed, ref, lang, k)))
    items.sort(key=lambda x: -len(x[1][0]))
    print("Mixed", args.noise, "5–20 dB" if sweep else args.snr, Counter(r[-1] for i, r in items),
          "seconds", round(sum(len(r[0]) for i, r in items)/16000, 2), flush=True)
    return zip(*items, strict=True)


def evaluate(args, cases):
    if args.native:
        from validate_mobile_branches import recognize
        if args.mandarin:
            args.mandarin_gate = args.mandarin/"mandarin.syrg"
        return recognize(args, cases)
    from eval_unified_asr import official_reference
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    if args.official:
        engine = official_reference(str(args.official), args.batch)
    else:
        from clean_and_distill_phase1 import _build_firered_transcribe_fn
        transcribe = _build_firered_transcribe_fn(str(args.fire), args.batch, beam_size=3)

        def engine(waves, contexts):
            return transcribe(waves)
    out = []
    start = time.monotonic()
    with torch.inference_mode():
        for p in range(0, len(cases), args.batch):
            waves = [c[0] for c in cases[p:p+args.batch]]
            out.extend(engine(waves, [""]*len(waves)))
            if p % (args.batch * 12) == 0:
                print("Measured", len(out), len(cases), round(time.monotonic()-start, 1), flush=True)
    return out


def run(args):
    torch.set_num_threads(2)
    indices, cases = prepare(args)
    predictions = evaluate(args, cases)
    errors = [100*compute_normalized_mer(r, h, lang=l, yue_semantic_parity=False)
              for (w, r, l, k), h in zip(cases, predictions, strict=True)]
    keys = np.array([k for w, t, l, k in cases])
    snr = np.nan if args.noise == "turns" else args.snr
    if args.noise == "mandarin-range":
        snr = [range_snr(i) for i in indices]
    np.savez_compressed(args.out, errors=errors, keys=keys, indices=indices,
                        sizes=[len(w) for w, t, l, k in cases], snr=snr, noise=args.noise)
    for key in sorted(set(keys)):
        print(key, int((keys == key).sum()), round(float(np.mean(np.array(errors)[keys == key])), 4))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("bank", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--dev-cache", type=Path, help="Stem for development audio (.f32) and labels (.json)")
    data.add_argument("--golden", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    for key in ("native", "official", "fire"):
        source.add_argument("--"+key, type=Path)
    for key in ("model", "expert", "mandarin", "phrases"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--snr", type=float, default=10.)
    p.add_argument("--noise", choices=["ambient", "speech", "turns", "mandarin", "mandarin-range"], default="ambient")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--memory-fraction", type=float, default=.14)
    args = p.parse_args()
    if args.noise in ("turns", "mandarin", "mandarin-range") and not args.dev_cache:
        p.error("Paired turns and competing Mandarin use --dev-cache")
    if args.native and not args.model:
        p.error("The native decoder needs a --model directory")
    run(args)
