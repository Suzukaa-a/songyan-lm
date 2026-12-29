#!/usr/bin/env python3
"""Replay the deployed speech bundle on complete Golden recordings.

Usage: python scripts/eval_native_golden.py --native build --bundle speechM \
    --golden eval_audio --keep unseen.npy --out results.npz
Add --editor-library build/libeditor.dylib to score the standalone editor in
the unpacked voice package on the same recognizer output.
Use --recording to include the keyboard's PCM16 ingress, pause cuts and finalizer.
This replays packets offline. No toolbar, microphone or UI timing is measured.

The optional boolean mask follows recordings sorted by (split, uid). Exclusion
only affects reporting. The recognizer has access to audio alone.
"""
from argparse import ArgumentParser
from contextlib import ExitStack, closing
import ctypes as c
import json
from pathlib import Path
from time import monotonic

import numpy as np

from eval_native_aed import Automatic, Native
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips, score


def pcm16(wave):
    return np.rint(np.clip(wave, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()


class RecordingLimit(ValueError):
    """The keyboard discards the entire take on SYM_LIMIT, even after a partial result."""


class Recording:
    """Use the same PCM16 ingress, pause cuts, router and final beam as the keyboard."""

    def __init__(self, model):
        self.primary = getattr(model, "primary", model).weights
        self.router = getattr(model, "router", None)
        self.lib = lib = model.lib
        ptr = c.c_void_p
        lib.sym_recording_open.argtypes = (ptr, ptr, c.POINTER(ptr))
        lib.sym_recording_append.argtypes = (ptr, ptr, c.c_size_t)
        lib.sym_recording_finish.argtypes = (ptr, ptr, c.c_size_t)
        lib.sym_recording_close.argtypes = (ptr,)
        lib.sym_recording_close.restype = None

    def __call__(self, pcm):
        take = c.c_void_p()
        out = c.create_string_buffer(65536)
        buf = c.create_string_buffer(pcm)
        lib = self.lib
        rc = lib.sym_recording_open(self.primary, self.router, c.byref(take))
        if rc < 0:
            raise ValueError(f"Could not open the recording ({rc})")
        try:
            start = monotonic()
            # 40 ms per packet, offline. This measures decoder work, not wall-clock UI latency.
            for pos in range(0, len(pcm), 1280):
                rc = lib.sym_recording_append(take, c.byref(buf, pos), min(1280, len(pcm) - pos))
                if rc == -4:
                    raise RecordingLimit(f"Recording limit reached at PCM byte {pos}")
                if rc < 0:
                    raise ValueError(f"Could not append PCM at byte {pos} ({rc})")
            stop = monotonic()
            size = lib.sym_recording_finish(take, out, len(out) - 1)
            end = monotonic()
            if size == -4:
                raise RecordingLimit("Recording limit reached during finalization")
            if size < 0:
                raise ValueError(f"Could not finish the recording ({size})")
            return out.raw[:size].decode(), end - start, end - stop
        finally:
            lib.sym_recording_close(take)


class Editor:
    def __init__(self, library, weights):
        self.lib = lib = c.CDLL(str(library.absolute()))
        lib.syasr_postproc_open.argtypes = (c.c_char_p, c.c_char_p, c.c_size_t)
        lib.syasr_postproc_open.restype = c.c_void_p
        lib.syasr_postproc_close.argtypes = (c.c_void_p,)
        lib.syasr_postproc_close.restype = None
        lib.syasr_postproc_apply.argtypes = (c.c_void_p, c.c_void_p, c.c_char_p, c.c_char_p, c.c_size_t)
        lib.syasr_postproc_apply.restype = c.c_size_t
        error = c.create_string_buffer(256)
        self.model = lib.syasr_postproc_open(bytes(weights), error, len(error))
        if not self.model:
            raise ValueError(f"Cannot load {weights}: {error.value.decode(errors='replace')}")

    def close(self):
        self.lib.syasr_postproc_close(self.model)

    def __call__(self, text):
        if not text:
            return text
        buf = c.create_string_buffer(131072)
        count = self.lib.syasr_postproc_apply(None, self.model, text.encode(), buf, len(buf))
        # The keyboard keeps the original words if editing fails or overflows.
        return buf.raw[:count].decode() if 0 < count < len(buf)-1 else text


def open_bundle(native, bundle):
    profile = json.loads((bundle / "profile.json").read_text())
    options = profile["options"]
    if profile["component"] != "speech":
        raise ValueError("Select a speech bundle")
    weights, activity = bundle / "mandarin.syad", bundle / "voice.syav"
    if options["routing"] == "auto":
        if (options["window_seconds"], options["kv_bits"]) != (35, 8):
            raise ValueError("Unsupported automatic routing configuration")
        return Automatic(native, weights, bundle / "voice.syat", bundle / "speech.sydr",
                         bundle / "mandarin.syma", options["beam"], activity=activity)
    if options["routing"] != "none":
        raise ValueError("Unknown routing mode")
    return Native(native, weights, options["beam"], options["window_seconds"],
                  reader_bits=options["kv_bits"], activity=activity)


def evaluate(recognizer, clips, out, keep=None, editor=None):
    if keep is not None and (keep.shape != (len(clips),) or keep.dtype != np.bool_):
        raise ValueError("Expected one boolean selection per recording in split and uid order")
    recording = isinstance(recognizer, Recording)
    results = {k: np.empty(len(clips)) for k in
               ("mer", "relaxed", "wall", "budget", "length", "empty")}
    # The recording API does not expose the final language route.
    if not recording:
        results["routed"] = np.empty(len(clips))
    hypotheses = []
    edited = []
    if editor is not None:
        results["edited_mer"] = np.empty(len(clips))
        results["editor_wall"] = np.empty(len(clips))
    start = monotonic()
    for i, clip in enumerate(clips):
        pcm = clip.load()
        if recording:
            packet = pcm16(pcm)
            t = monotonic()
            try:
                text, elapsed, _ = recognizer(packet)
                stop = False
            except RecordingLimit:
                text, elapsed, stop = "", monotonic() - t, True
        elif isinstance(recognizer, Native):
            text, stop, elapsed, route = recognizer.routed(pcm)
        else:
            t = monotonic()
            text, stop, route = recognizer(pcm)
            elapsed = monotonic() - t
        results["wall"][i] = elapsed
        results["length"][i] = len(pcm) / 16000
        results["budget"][i] = bool(stop)
        if not recording:
            results["routed"][i] = route
        if editor is not None:
            t = monotonic()
            final = editor(text).strip()
            results["editor_wall"][i] = monotonic() - t
            edited.append(final)
            results["edited_mer"][i] = (bool(final) if clip.split.startswith("halluc_") else
                                        100 * compute_normalized_mer(
                                            clip.text, final, lang=clip.lang, yue_semantic_parity=False))
        text = text.strip()
        results["empty"][i] = not text
        hypotheses.append(text)
        if clip.split.startswith("halluc_"):
            results["mer"][i] = results["relaxed"][i] = bool(text)
        else:
            results["mer"][i] = 100 * compute_normalized_mer(
                clip.text, text, lang=clip.lang, yue_semantic_parity=False)
            results["relaxed"][i] = (100 * compute_normalized_mer(clip.text, text, lang="yue")
                                     if clip.lang == "yue" else results["mer"][i])
        if (i+1) % 64 == 0 or i+1 == len(clips):
            print("Scored", i+1, "of", len(clips), "seconds", round(monotonic()-start, 1), flush=True)
    np.savez(out, **results)
    report = {"full": score(clips, hypotheses),
              "input": "keyboard_pcm16_offline" if recording else "whole_waveform",
              "recording_limits" if recording else "budget_stops": int(results["budget"].sum()),
              "rtf": float(results["wall"].sum()/results["length"].sum())}
    if editor is not None:
        report["edited"] = score(clips, edited)
        report["editor_p99_ms"] = float(np.percentile(results["editor_wall"], 99) * 1000)
    if keep is not None:
        ids = np.flatnonzero(keep)
        report["selected"] = score([clips[i] for i in ids], [hypotheses[i] for i in ids])
        if editor is not None:
            report["selected_edited"] = score([clips[i] for i in ids], [edited[i] for i in ids])
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("native", "bundle", "golden", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--keep", type=Path)
    parser.add_argument("--recording", action="store_true",
                        help="Replay PCM16 through the keyboard's pause detector and finalizer")
    parser.add_argument("--editor-library", type=Path)
    args = parser.parse_args()
    rows = sorted(load_clips(args.golden), key=lambda c: (c.split, c.uid))
    selection = np.load(args.keep, allow_pickle=False) if args.keep else None
    with ExitStack() as stack:
        model = stack.enter_context(closing(open_bundle(args.native, args.bundle)))
        editor = None
        if args.editor_library:
            editor = stack.enter_context(closing(Editor(args.editor_library, args.bundle / "voice.sypost")))
        reader = Recording(model) if args.recording else model
        metrics = evaluate(reader, rows, args.out, selection, editor)
    print(json.dumps(metrics, indent=2))
