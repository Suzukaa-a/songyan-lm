#!/usr/bin/env python3
"""Measure TinyASR with a language detector and a preset language on the same recordings.

Build the upstream runtime with cargo rustc --release --lib --features c-api
--crate-type cdylib. Put the three uncompressed TZF files, Silero VAD,
TinyLID and TinyPar in one directory. Run with PYTHONPATH=src and --help
for evaluation options. Streaming uses a preset language, one session per
recording and 20 ms packets. Optional contextual biasing is scored separately
on the ContextASR recordings using the supplied mixed list of hints.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
from time import perf_counter

import numpy as np


PACKS = {"zh-Hans": "zh.tzf", "en": "en-ru-uk.tzf", "yue": "yue.tzf"}
LANGUAGES = ",".join(PACKS).encode("ascii")


def _bind(path: Path):
    lib = c.CDLL(str(path.resolve()))
    p, u, n, s = c.c_void_p, c.c_uint32, c.c_size_t, c.c_char_p

    def declare(name, result, *types):
        fn = getattr(lib, name)
        fn.restype = result
        fn.argtypes = types

    declare("tinyasr_version", u)
    if lib.tinyasr_version() != 10:
        raise ValueError("Expected TinyASR C API v10")
    declare("tinyasr_load", p, p, n, p, n, p, n)
    declare("tinyasr_free", None, p)
    declare("tinyasr_set_para", c.c_int, p, p, n, p, n)
    declare("tinyasr_set_threads", None, p, u)
    declare("tinyasr_file_new", p, p, s, u, p, n)
    declare("tinyasr_file_set_context", None, p, s, s, s, c.c_float)
    declare("tinyasr_file_push", None, p, p, n)
    declare("tinyasr_file_finish", None, p)
    declare("tinyasr_file_next", s, p)
    declare("tinyasr_file_free", None, p)
    declare("tinyasr_session_new", p, p, s, p, u, c.c_int, p, n)
    declare("tinyasr_session_push", s, p, p, n)
    declare("tinyasr_session_finish", s, p)
    declare("tinyasr_session_free", None, p)
    declare("tinylid_load", p, p, n)
    declare("tinylid_free", None, p)
    declare("tinylid_set_threads", None, p, u)
    declare("tinylid_set_vad", c.c_int32, p, p, n)
    declare("tinylid_detect", c.c_int32, p, p, n, s, p, n, c.POINTER(c.c_float))
    return lib


def compose(words):
    text = []
    for word in words:
        if text and not word.get("join", False):
            text.append(" ")
        text.append(word["text"])
    return "".join(text).strip()


class Recognizer(ExitStack):
    def __init__(self, library, read, threads=1, beam=4):
        super().__init__()
        self.lib = lib = _bind(library)
        self.beam = beam
        self.packs = {}
        vad, par = read("silero_vad.onnx"), read("tinypar.tpar")
        lid = read("tinylid.bin")
        self.detector = lib.tinylid_load(lid, len(lid))
        if not self.detector:
            raise ValueError("Failed to load TinyLID")
        with ExitStack() as cleanup:
            cleanup.callback(lib.tinylid_free, self.detector)
            if lib.tinylid_set_vad(self.detector, vad, len(vad)) != 0:
                raise ValueError("Failed to attach Silero to TinyLID")
            lib.tinylid_set_threads(self.detector, threads)
            for lang, filename in PACKS.items():
                blob = read(filename)
                error = c.create_string_buffer(512)
                m = lib.tinyasr_load(blob, len(blob), vad, len(vad), error, len(error))
                if not m:
                    raise ValueError(error.value.decode())
                cleanup.callback(lib.tinyasr_free, m)
                if not lib.tinyasr_set_para(m, par, len(par), error, len(error)):
                    raise ValueError(error.value.decode())
                lib.tinyasr_set_threads(m, threads)
                self.packs[lang] = m
                del blob
            self.enter_context(cleanup.pop_all())

    def detect(self, audio):
        code = c.create_string_buffer(32)
        prob = c.c_float()
        status = self.lib.tinylid_detect(
            self.detector, audio.ctypes.data, len(audio), LANGUAGES, code, len(code), c.byref(prob)
        )
        if status < 0:
            raise ValueError("TinyLID rejected the audio")
        return (code.value.decode() if status else None), prob.value

    def transcribe(self, audio, lang, context=""):
        lib = self.lib
        error = c.create_string_buffer(512)
        f = lib.tinyasr_file_new(self.packs[lang], lang.encode(), self.beam, error, len(error))
        if not f:
            raise ValueError(error.value.decode())
        words = []

        def drain():
            while (block := lib.tinyasr_file_next(f)) is not None:
                words.extend(json.loads(block))

        try:
            if context:
                lib.tinyasr_file_set_context(f, None, None, context.encode(), 1.5)
            for start in range(0, len(audio), 16000):
                x = audio[start:start + 16000]
                lib.tinyasr_file_push(f, x.ctypes.data, len(x))
                drain()
            lib.tinyasr_file_finish(f)
            drain()
        finally:
            lib.tinyasr_file_free(f)
        return compose(words)

    def stream(self, pcm, lang):
        audio = _audio(pcm)
        lib = self.lib
        error = c.create_string_buffer(512)
        t0 = perf_counter()
        session = lib.tinyasr_session_new(
            self.packs[lang], lang.encode(), None, self.beam, 0, error, len(error)
        )
        if not session:
            raise ValueError(error.value.decode())
        words = []
        first = None

        def consume(events, position=None):
            nonlocal first
            for event in json.loads(events):
                kind = event["type"]
                if kind == "commit":
                    words.extend(event["words"])
                elif kind == "replace":
                    words[:] = event["words"]
                # A partial may disappear at finish. Record when it became visible,
                # but only committed words contribute to the final transcript.
                if first is None and position is not None:
                    shown = (event["open"] + event["tail"]) if kind == "partial" else words
                    if compose(shown):
                        first = position / 16000

        try:
            for start in range(0, len(audio), 320):
                block = audio[start:start + 320]
                consume(lib.tinyasr_session_push(session, block.ctypes.data, len(block)), start + len(block))
            end = perf_counter()
            consume(lib.tinyasr_session_finish(session))
            text = compose(words)
            done = perf_counter()
        finally:
            lib.tinyasr_session_free(session)
        return dict(sec=len(audio) / 16000, preset=lang, stream=text, first_audio_s=first,
                    finish_s=done - end, compute_s=done - t0)

    def paired(self, pcm, preset):
        audio = _audio(pcm)
        t0 = perf_counter()
        detected, prob = self.detect(audio)
        t1 = perf_counter()
        # Use the user's primary language if VAD found no speech. The ASR must
        # still process the clip so hallucinations are counted in both modes.
        route = detected or "zh-Hans"
        auto = self.transcribe(audio, route)
        t2 = perf_counter()
        fixed = self.transcribe(audio, preset) if preset != route else auto
        return dict(sec=len(audio) / 16000, language=detected, probability=prob,
                    route=route, preset=preset, auto=auto, fixed=fixed,
                    lid_s=t1 - t0, decode_s=t2 - t1,
                    fixed_s=perf_counter() - t2 if preset != route else t2 - t1)


def _audio(pcm):
    audio = np.ascontiguousarray(pcm, dtype=np.float32)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono PCM at 16 kHz")
    return audio


def preset_for(language):
    return {"en": "en", "yue": "yue"}.get(language, "zh-Hans")


def evaluate(reader, root, out, *, save_predictions=False, mode="file"):
    from songyan_omni.golden import load_clips, score

    clips = sorted(load_clips(root, context=mode == "context"), key=lambda clip: (clip.split, clip.uid))
    if mode == "context":
        clips = [clip for clip in clips if clip.split.startswith("contextasr_")]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ExitStack() as stack:
        dest = None
        if save_predictions:
            dest = stack.enter_context((out / "predictions.jsonl").open("x"))
        for i, clip in enumerate(clips):
            pcm, lang = clip.load(), preset_for(clip.lang)
            if mode == "stream":
                r = reader.stream(pcm, lang)
            elif mode == "context":
                if not clip.context:
                    raise ValueError(f"Missing hints for {clip.uid}")
                text = reader.transcribe(_audio(pcm), lang, clip.context)
                r = dict(sec=len(pcm) / 16000, preset=lang, context=text)
            else:
                r = reader.paired(pcm, lang)
            rows.append(r)
            if dest is not None:
                print(json.dumps(dict(i=i, **r), ensure_ascii=False), file=dest)
            if (i + 1) % 64 == 0 or i + 1 == len(clips):
                if dest is not None:
                    dest.flush()
                print("Decoded", i + 1, "of", len(clips), flush=True)

    seconds = sum(r["sec"] for r in rows)
    report = {"beam": reader.beam, "audio_seconds": seconds, "context": mode == "context", "mode": mode}
    if mode == "context":
        report["fixed"] = score(clips, [r["context"] for r in rows])
        return report
    if mode == "stream":
        result = score(clips, [r["stream"] for r in rows])
        result["rtf"] = sum(r["compute_s"] for r in rows) / seconds
        result["finish_ms"] = percentiles([r["finish_s"] * 1000 for r in rows])
        speech = [r for clip, r in zip(clips, rows) if not clip.split.startswith("halluc_")]
        visible = [r["first_audio_s"] for r in speech if r["first_audio_s"] is not None]
        result["preview_count"] = len(visible)
        result["speech_count"] = len(speech)
        result["first_audio_s"] = percentiles(visible) if visible else None
        report["fixed"] = result
        return report
    for name in ("auto", "fixed"):
        result = score(clips, [r[name] for r in rows])
        times = np.array([r["decode_s"] + r["lid_s"] if name == "auto" else r["fixed_s"] for r in rows])
        result["rtf"] = float(times.sum() / seconds)
        result["latency_ms"] = percentiles(times * 1000)
        report[name] = result
    report["languages"] = {
        split: Counter(r["language"] or "undetected" for clip, r in zip(clips, rows) if clip.split == split)
        for split in report["auto"]["splits"]
    }
    return report


def percentiles(times):
    return dict(zip(("p50", "p95", "p99"), np.percentile(times, [50, 95, 99]).tolist()))


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("library", "models", "golden", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--mode", choices=("file", "stream", "context"), default="file")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.threads <= 64 and 1 <= args.beam <= 64):
        parser.error("threads and beam must be between 1 and 64")
    with Recognizer(args.library, lambda name: (args.models / name).read_bytes(), args.threads, args.beam) as reader:
        result = evaluate(reader, args.golden, args.out, save_predictions=args.save_predictions, mode=args.mode)
    result["threads"] = args.threads
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
