#!/usr/bin/env python3
"""Decode unprompted PCM conditions with the same mobile or reference ASR.

Usage: python scripts/eval_commute_audio.py --root panel --conditions original road5 \
    --mobile mobileM --native build --label M
Use --official 0.6B or --fire FireRedASR2-AED instead of --mobile and --native.
Use --reader bilingualReader [--update microphone/step_000500.pt] to isolate
the primary speech projection from the deployed routing and lexical decisions.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from time import monotonic
import sys

import numpy as np

from prepare_commute_audio import CONDITIONS, excerpts


def load_mobile(build, model):
    from eval_mobile_runtime import Session
    lib = "libsongyan_mobile.dylib" if sys.platform == "darwin" else "libsongyan_mobile.so"
    engine = Session(build/lib, model/"keyboard.sym", 1024)
    try:
        if (model/"keyboard.syla").exists():
            engine.attach_syllable_prior(model/"keyboard.syla")
        engine.attach(model/"audio.syma")
        engine.attach_english(model/"english.syen")
        engine.attach_phrase_index(model/"phrases.sypi")
        if (model/"mandarin.symr").exists():
            engine.attach_mandarin(model)
            engine.attach_mandarin_gate(model/"mandarin.syrg")
        return engine
    except BaseException:
        engine.close()
        raise


def decode(args):
    import torch
    torch.set_num_threads(2)
    start = monotonic()
    if not args.mobile:
        torch.cuda.set_per_process_memory_fraction(.22)
        if args.prefix:
            from eval_keyboard_audio_prefix import transcriber
            infer = transcriber(args.prefix)
        elif args.reader:
            from train_microphone_encoder import fold, setup
            from songyan_omni.train_utils import MelExtractor
            reader = setup(args.reader)
            if args.update:
                state = torch.load(args.update, map_location="cpu", weights_only=True)
                fold(reader, state)
                print("Microphone update", args.update, state["step"], flush=True)
            mel = MelExtractor(torch.device("cuda"))
            infer = lambda wav: reader.transcribe(wav, [""]*len(wav), mel, max_new=384)
        elif args.official:
            from eval_unified_asr import official_reference
            official = official_reference(str(args.official), args.batch)
            infer = lambda wav: official(wav, [""]*len(wav))
        else:
            from clean_and_distill_phase1 import _build_firered_transcribe_fn
            from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors

            def prepare(model):
                quantize_aed(model, args.fire_bits, encoder_bits=args.fire_encoder_bits,
                             calibration=args.fire_calibration)
                restore_aed_vectors(model, args.fire_vectors, args.fire_calibration)
                if args.fire_activation:
                    enable_aed_activation8(model)
                if args.fire_adapter:
                    from songyan_omni.aed_adaptation import load_speech_adapter
                    load_speech_adapter(model,args.fire_adapter,args.fire_vectors,args.fire_calibration)

            infer = _build_firered_transcribe_fn(
                str(args.fire), args.batch, beam_size=args.fire_beam, prepare=prepare)
    active = local()
    sessions = []

    def recognize(signal):
        if not hasattr(active, "model"):
            active.model = load_mobile(args.native, args.mobile)
            sessions.append(active.model)
        text, end, used = active.model.transcribe_routed(signal, weight=args.ctc_lm_weight, limit=1024)
        return text, int(end), int(used)

    if args.highpass:
        from scipy.signal import butter, sosfilt, sosfilt_zi
        sections = butter(4, args.highpass, btype="highpass", fs=16000, output="sos")
        initial = sosfilt_zi(sections)

        def filtered(wave):
            # A cut can start on a pressure offset. Avoid adding an artificial
            # onset, future samples or extra padding to the reference waveform.
            clean, _ = sosfilt(sections, wave, zi=initial * wave[0])
            return clean.astype(np.float32)

    signals = {c: excerpts(args.root, c) for c in args.conditions}
    length = len(next(iter(signals.values())))
    order = np.random.default_rng(71852).permutation(length)
    if args.limit:
        order = order[:args.limit]
    step = 192
    print("Start", args.label, length, args.conditions, flush=True)
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for first in range(0, len(order), step):
                block = order[first:first+step]
                for c, data in signals.items():
                    dest = args.root/f"{args.label}_{c}_{first:05d}.npz"
                    if dest.exists():
                        with np.load(dest, allow_pickle=False) as z:
                            if not np.array_equal(z["ids"], block) or int(z.get("highpass", 0)) != args.highpass:
                                raise ValueError("Select a new label for a different recording order or filter")
                        continue
                    waves = [data[i] for i in block]
                    if args.highpass:
                        waves = [filtered(w) for w in waves]
                    if args.mobile:
                        items = list(pool.map(recognize, waves))
                    else:
                        # Short and long recordings in one batch inflate padding.
                        sequence = np.argsort(list(map(len, waves)), kind="stable")
                        items = [None]*len(block)
                        with torch.inference_mode():
                            for j in range(0, len(block), args.batch):
                                positions = sequence[j:j+args.batch]
                                texts = infer([waves[i] for i in positions])
                                for i, text in zip(positions, texts, strict=True):
                                    items[i] = (text, -1, -1)
                    words, stops, english = zip(*items, strict=True)
                    tmp = dest.with_suffix(".partial")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f, ids=block, sizes=list(map(len, waves)), words=words,
                                            stops=stops, english=english, highpass=args.highpass)
                    tmp.replace(dest)
                    print("Scored", args.label, c, first+len(block), "empty", sum(not s.strip() for s in words),
                          "time", round(monotonic()-start, 1), flush=True)
    finally:
        for session in sessions:
            session.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--conditions", choices=("original", "close", *CONDITIONS), required=True, nargs="+")
    p.add_argument("--native", type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    for name in ("mobile", "official", "fire", "reader", "prefix"):
        choice.add_argument("--"+name, type=Path)
    p.add_argument("--update", type=Path)
    p.add_argument("--fire-bits", type=int, choices=(4, 8, 16), default=16)
    p.add_argument("--fire-encoder-bits", type=int, choices=(4, 8, 16))
    p.add_argument("--fire-calibration", type=Path)
    p.add_argument("--fire-vectors", type=Path)
    p.add_argument("--fire-activation", action="store_true", help="Round projection inputs to 8 bits")
    p.add_argument("--fire-adapter", type=Path, help="Speech decoder update paired with its acoustic vectors")
    p.add_argument("--fire-beam", type=int, default=3)
    p.add_argument("--label", required=True)
    p.add_argument("--ctc-lm-weight", type=float, default=.1,
                   help="First-pass keyboard score only. Use a separately fitted acoustic gate for a full ablation.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--limit", type=int)
    p.add_argument("--highpass", type=int, default=0, metavar="HZ",
                   help="Apply a causal 16 kHz high-pass filter before recognition")
    args = p.parse_args()
    if not 0 <= args.highpass < 8000:
        p.error("Select a cutoff below the Nyquist frequency, or zero to disable filtering")
    if args.mobile and not args.native:
        p.error("Select the mobile build to evaluate")
    if args.update and not args.reader:
        p.error("Select the base speech reader for the microphone update")
    decode(args)
