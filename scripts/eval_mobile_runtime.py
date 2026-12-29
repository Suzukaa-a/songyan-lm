#!/usr/bin/env python3
"""Check the mmap model without a Python audio or transformer dependency.

Usage: python scripts/eval_mobile_runtime.py --lib LIB --keyboard FILE --typing DIR/typing_predictions.json --out DIR
"""

from __future__ import annotations

import argparse
import ctypes as c
import json
import math
from pathlib import Path
from time import perf_counter_ns


def ms(values):
    v = sorted(t / 1.e6 for t in values)
    return dict(n=len(v), p50=v[len(v)//2], p95=v[math.ceil(len(v)*.95)-1], max=v[-1]) if v else {}


def check(status):
    if status < 0:
        raise RuntimeError(f"Songyan mobile returned {status}")
    return status


def array(row):
    return (c.c_uint32 * len(row))(*row)


class Reading(c.Structure):
    _fields_ = [("token", c.c_uint32), ("code", c.c_char * 8)]


class Phrase(c.Structure):
    _fields_ = [("text", c.c_char_p), ("size", c.c_size_t)]


class Pronunciations:
    def __init__(self, lib, path):
        self.api = c.CDLL(str(Path(lib).resolve()))
        self.table = c.c_void_p()
        self.api.sym_pronunciations_open.argtypes = (c.c_char_p, c.POINTER(c.c_void_p))
        self.api.sym_pronunciations_close.argtypes = (c.c_void_p,)
        self.api.sym_pronunciations_close.restype = None
        self.api.sym_apply_spoken_phrases.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(Phrase), c.c_size_t,
                                                       c.c_double, c.c_float, c.c_void_p, c.c_size_t)
        self.api.sym_apply_phrases.argtypes = (c.c_void_p, c.c_char_p, c.c_size_t, c.POINTER(Phrase),
                                               c.c_size_t, c.c_double, c.c_void_p, c.c_size_t)
        check(self.api.sym_pronunciations_open(bytes(path), c.byref(self.table)))

    def apply(self, text, terms, threshold=.24, *, session=None, penalty=3.):
        words = [term.encode() for term in terms]
        hints = (Phrase*len(words))(*(Phrase(w, len(w)) for w in words))
        raw = text.encode()
        out = c.create_string_buffer(len(raw)+sum(map(len, words)))
        if session is None:
            n = check(self.api.sym_apply_phrases(self.table, raw, len(raw), hints, len(hints),
                                                 threshold, out, len(out)))
        else:
            n = check(self.api.sym_apply_spoken_phrases(session.ctx, self.table, hints, len(hints),
                                                        threshold, penalty, out, len(out)))
        return out.raw[:n].decode()

    def close(self):
        self.api.sym_pronunciations_close(self.table)


class SpellingChoice(c.Structure):
    _fields_ = [("distance", c.c_float), ("text", c.c_char*528)]


class SpellingRanker(c.Structure):
    _fields_ = [(key, c.c_float) for key in
                ("per_character", "total", "edit", "scaled_edit", "exact", "log_rank", "reciprocal_rank", "first")]


class Spelling:
    @staticmethod
    def layout_id(layout):
        from songyan_omni.tokenizer import LAYOUT_TOKEN
        return 32 if layout == "nine" else LAYOUT_TOKEN[layout]

    def __init__(self, lib, path):
        self.api = c.CDLL(str(Path(lib).resolve()))
        self.index = c.c_void_p()
        self.api.sym_spelling_open.argtypes = (c.c_char_p, c.POINTER(c.c_void_p))
        self.api.sym_spelling_search.argtypes = (c.c_void_p, c.c_int, c.c_char_p, c.c_size_t,
                                                  c.POINTER(SpellingChoice), c.c_uint32)
        self.api.sym_suggest.argtypes = (c.c_void_p, c.c_uint32, c.c_void_p, c.c_int, c.c_char_p,
                                        c.c_size_t, c.POINTER(SpellingRanker), c.c_int,
                                        c.POINTER(SpellingChoice), c.c_uint32)
        self.api.sym_compose.argtypes = (c.c_void_p, c.c_void_p, c.c_int, c.c_char_p, c.c_size_t,
                                         c.POINTER(SpellingChoice), c.c_uint32)
        self.api.sym_spelling_close.argtypes = (c.c_void_p,)
        self.api.sym_spelling_close.restype = None
        check(self.api.sym_spelling_open(bytes(path), c.byref(self.index)))

    def search(self, layout, keys, capacity=4):
        raw = keys.encode()
        out = (SpellingChoice*capacity)()
        n = check(self.api.sym_spelling_search(self.index, self.layout_id(layout), raw, len(raw), out, capacity))
        return [(v.text.decode(), v.distance) for v in out[:n]]

    def compose(self, session, layout, keys, capacity=4):
        raw = keys.encode()
        out = (SpellingChoice*capacity)()
        n = check(self.api.sym_compose(session.ctx, self.index, self.layout_id(layout), raw, len(raw), out, capacity))
        return [(v.text.decode(), v.distance) for v in out[:n]]

    def suggest(self, session, prefix, layout, keys, params):
        raw = keys.encode()
        weights = SpellingRanker(**params["weights"])
        width = params["width"]
        out = (SpellingChoice*width)()
        n = check(self.api.sym_suggest(session.ctx, prefix, self.index, self.layout_id(layout), raw, len(raw),
                                       c.byref(weights), params["normalize"], out, width))
        return [(v.text.decode(), v.distance) for v in out[:n]]

    def close(self):
        self.api.sym_spelling_close(self.index)


class Session:
    def __init__(self, lib, keyboard, max_tokens=512):
        self.api = api = c.CDLL(str(Path(lib).resolve()))
        ptr = c.c_void_p
        u32 = c.c_uint32
        api.sym_open.argtypes = (c.c_char_p, c.POINTER(ptr))
        api.sym_close.argtypes = (ptr,)
        api.sym_close.restype = None
        api.sym_create.argtypes = (ptr, u32, c.POINTER(ptr))
        api.sym_free.argtypes = (ptr,)
        api.sym_free.restype = None
        api.sym_encode.argtypes = (ptr, c.c_char_p, c.c_size_t, c.POINTER(u32), c.c_size_t)
        api.sym_decode.argtypes = (ptr, c.POINTER(u32), c.c_size_t, ptr, c.c_size_t)
        api.sym_begin_keys.argtypes = (ptr, c.c_int, c.c_char_p, c.c_size_t)
        api.sym_forward.argtypes = (ptr, u32, c.POINTER(u32), u32)
        api.sym_score.argtypes = (ptr, u32, c.POINTER(u32), u32, c.c_int, c.POINTER(c.c_float))
        api.sym_rank.argtypes = (ptr, u32, c.POINTER(u32), u32, c.POINTER(u32), u32, c.c_int, c.POINTER(c.c_float))
        api.sym_next.argtypes = (ptr, c.POINTER(u32))
        api.sym_generate.argtypes = (ptr, c.POINTER(u32), u32, c.POINTER(c.c_float))
        api.sym_keyboard_beam.argtypes = (ptr, u32, u32, c.c_float, c.POINTER(u32), c.POINTER(u32), c.POINTER(c.c_float))
        api.sym_logits.argtypes = (ptr, c.POINTER(c.c_float), u32)
        if hasattr(api, "sym_attach_audio"):
            api.sym_transcribe.argtypes = (ptr, c.c_char_p, c.c_size_t, c.POINTER(u32), u32, c.POINTER(c.c_int))
            api.sym_transcribe_beam.argtypes = (ptr, c.c_char_p, c.c_size_t, u32, u32, c.c_float, c.POINTER(u32),
                                                c.POINTER(u32), c.POINTER(c.c_float), c.POINTER(c.c_int))
            api.sym_attach_audio.argtypes = (ptr, c.c_char_p)
            api.sym_prepare_audio.argtypes = (ptr, c.POINTER(c.c_float), u32)
            api.sym_clear_audio.argtypes = (ptr,)
            api.sym_clear_audio.restype = None
            api.sym_detach_audio.argtypes = (ptr,)
            api.sym_detach_audio.restype = None
        self.model, self.ctx = ptr(), ptr()
        check(api.sym_open(bytes(keyboard), c.byref(self.model)))
        try:
            check(api.sym_create(self.model, max_tokens, c.byref(self.ctx)))
        except Exception:
            api.sym_close(self.model)
            raise

    def new_context(self, max_tokens):
        s = object.__new__(Session)
        s.api, s.model, s.ctx = self.api, self.model, c.c_void_p()
        check(self.api.sym_create(self.model, max_tokens, c.byref(s.ctx)))
        s.parent = self
        return s

    def close(self):
        for table in getattr(self, "readings", {}).values():
            self.api.sym_free_readings(table)
        self.api.sym_free(self.ctx)
        if not hasattr(self, "parent"):
            self.api.sym_close(self.model)

    def encode(self, text):
        data = text.encode("utf-8")
        ids = (c.c_uint32 * len(data))()
        n = check(self.api.sym_encode(self.model, data, len(data), ids, len(data)))
        return ids[:n]

    def decode(self, ids, *, errors="replace"):
        values = array(ids)
        n = check(self.api.sym_decode(self.model, values, len(ids), None, 0))
        out = c.create_string_buffer(n)
        check(self.api.sym_decode(self.model, values, len(ids), out, n))
        return out.raw.decode("utf-8", errors=errors)

    def forward(self, ids, prefix=0):
        check(self.api.sym_forward(self.ctx, prefix, array(ids), len(ids)))
        return prefix + len(ids)

    def score(self, prefix, ids, normalize=False):
        v = c.c_float()
        check(self.api.sym_score(self.ctx, prefix, array(ids), len(ids), normalize, c.byref(v)))
        return v.value

    def rank(self, prefix, candidates, normalize=False, eos=False):
        ids, offsets = [], [0]
        for text in candidates:
            ids.extend(self.encode(text))
            if eos:
                ids.append(2)
            offsets.append(len(ids))
        result = (c.c_float * len(candidates))()
        check(self.api.sym_rank(self.ctx, prefix, array(ids), len(ids), array(offsets),
                                len(candidates), normalize, result))
        return list(result)

    def begin_keys(self, layout, keys):
        from songyan_omni.tokenizer import LAYOUT_TOKEN
        raw = keys.encode()
        return check(self.api.sym_begin_keys(self.ctx, LAYOUT_TOKEN[layout], raw, len(raw)))

    def transcribe(self, context="", limit=512):
        raw = context.encode()
        ids = (c.c_uint32 * limit)()
        reason = c.c_int()
        size = check(self.api.sym_transcribe(self.ctx, raw, len(raw), ids, limit, c.byref(reason)))
        return self.decode(ids[:size]), reason.value

    def transcribe_ranked(self, width, weight, bonus, conditioned=False, limit=512, *, max_gap=0.):
        fn = self.api.sym_transcribe_pruned
        fn.argtypes = (c.c_void_p, c.c_uint32, c.c_float, c.c_float, c.c_int, c.c_float,
                       c.POINTER(c.c_uint32), c.c_uint32, c.POINTER(c.c_int))
        ids = (c.c_uint32 * limit)()
        reason = c.c_int()
        size = check(fn(self.ctx, width, weight, bonus, conditioned, max_gap, ids, limit, c.byref(reason)))
        return self.decode(ids[:size]), reason.value

    def attach_syllable_prior(self, file):
        self.api.sym_attach_syllable_prior.argtypes = (c.c_void_p, c.c_char_p)
        check(self.api.sym_attach_syllable_prior(self.ctx, bytes(file) if file else None))

    def attach_key_encoder(self, file, weight=0.):
        self.api.sym_attach_key_encoder.argtypes = (c.c_void_p, c.c_char_p, c.c_float)
        check(self.api.sym_attach_key_encoder(self.ctx, bytes(file) if file else None, weight))

    def key_scores(self, layout, keys, candidates):
        from songyan_omni.tokenizer import LAYOUT_TOKEN
        fn = self.api.sym_key_scores
        fn.argtypes = (c.c_void_p, c.c_int, c.c_char_p, c.c_size_t, c.POINTER(Phrase),
                       c.c_size_t, c.POINTER(c.c_float))
        encoded = [word.encode() for word in candidates]
        words = (Phrase*len(encoded))(*(Phrase(v, len(v)) for v in encoded))
        scores = (c.c_float*len(words))()
        raw = keys.encode()
        check(fn(self.ctx, 32 if layout == "nine" else LAYOUT_TOKEN[layout],
                 raw, len(raw), words, len(words), scores))
        return list(scores)

    def attach_phrase_index(self, file):
        self.api.sym_attach_phrase_index.argtypes = (c.c_void_p, c.c_char_p)
        check(self.api.sym_attach_phrase_index(self.ctx, bytes(file) if file else None))

    def review_transcript(self, text, samples):
        fn = self.api.sym_review_transcript
        fn.argtypes = (c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint32, c.c_void_p, c.c_size_t)
        raw = text.encode()
        out = c.create_string_buffer(len(raw))
        size = check(fn(self.ctx, raw, len(raw), samples, out, len(raw)))
        return out.raw[:size].decode()

    def attach_mandarin(self, folder):
        self.api.sym_attach_mandarin.argtypes = (c.c_void_p, c.c_char_p, c.c_char_p)
        reader = bytes(folder / "mandarin.symr") if folder else None
        encoder = bytes(folder / "mandarin.syma") if folder else None
        check(self.api.sym_attach_mandarin(self.ctx, reader, encoder))

    def attach_mandarin_gate(self, path):
        self.api.sym_attach_mandarin_gate.argtypes = (c.c_void_p, c.c_char_p)
        check(self.api.sym_attach_mandarin_gate(self.ctx, bytes(path) if path else None))

    def attach_english(self, file):
        self.api.sym_attach_english.argtypes = (c.c_void_p, c.c_char_p)
        check(self.api.sym_attach_english(self.ctx, bytes(file)))

    def transcribe_routed(self, pcm, width=12, weight=.1, bonus=8., limit=512, *, max_gap=2.):
        import numpy as np

        samples = np.ascontiguousarray(pcm, dtype=np.float32)
        if samples.ndim != 1 or len(samples) > 0xffffffff:
            raise ValueError("Use mono PCM at 16 kHz within the native sample count")
        fn = self.api.sym_transcribe_routed
        fn.argtypes = (c.c_void_p, c.POINTER(c.c_float), c.c_uint32, c.c_uint32, c.c_float, c.c_float,
                       c.c_float, c.POINTER(c.c_uint32), c.c_uint32, c.POINTER(c.c_int), c.POINTER(c.c_int))
        ids = (c.c_uint32 * limit)()
        reason, used = c.c_int(), c.c_int()
        size = check(fn(self.ctx, samples.ctypes.data_as(c.POINTER(c.c_float)), len(samples), width,
                        weight, bonus, max_gap, ids, limit, c.byref(reason), c.byref(used)))
        return self.decode(ids[:size]), reason.value, bool(used.value)

    def transcribe_recording(self, pcm, width=12, weight=.1, bonus=8., conditioned=False,
                             limit=4096, *, max_gap=2.):
        import numpy as np

        samples = np.ascontiguousarray(pcm, dtype=np.float32)
        if samples.ndim != 1 or len(samples) > 0xffffffff:
            raise ValueError("Use mono PCM at 16 kHz within the native sample count")
        fn = self.api.sym_transcribe_recording
        fn.argtypes = (c.c_void_p, c.POINTER(c.c_float), c.c_uint32, c.c_uint32, c.c_float, c.c_float,
                       c.c_int, c.c_float, c.POINTER(c.c_uint32), c.c_uint32, c.POINTER(c.c_int))
        ids = (c.c_uint32 * limit)()
        reason = c.c_int()
        size = check(fn(self.ctx, samples.ctypes.data_as(c.POINTER(c.c_float)), len(samples), width,
                        weight, bonus, conditioned, max_gap, ids, limit, c.byref(reason)))
        return self.decode(ids[:size]), reason.value

    def transcribe_beam(self, context="", width=4, limit=512, margin=0.):
        raw = context.encode()
        ids = (c.c_uint32 * (limit * width))()
        lengths, scores, stops = (c.c_uint32 * width)(), (c.c_float * width)(), (c.c_int * width)()
        count = check(self.api.sym_transcribe_beam(self.ctx, raw, len(raw), width, limit, margin,
                                                  ids, lengths, scores, stops))
        return [(self.decode(ids[j*limit:j*limit+lengths[j]]), scores[j], stops[j], lengths[j])
                for j in range(count)]

    def attach(self, file):
        check(self.api.sym_attach_audio(self.ctx, bytes(file)))

    def prepare_audio(self, pcm, *, review=None):
        import numpy as np
        w = np.ascontiguousarray(pcm, dtype=np.float32)
        if w.ndim != 1:
            raise ValueError("Use mono PCM at 16 kHz")
        source = w.ctypes.data_as(c.POINTER(c.c_float))
        if review:
            fn = self.api.sym_prepare_audio_reviewed
            fn.argtypes = (c.c_void_p, c.POINTER(c.c_float), c.c_uint32, c.c_int)
            check(fn(self.ctx, source, len(w), {"offset": 1, "mandarin": 2, "adaptive": 3, "extended": 4}[review]))
        else:
            check(self.api.sym_prepare_audio(self.ctx, source, len(w)))

    def clear_audio(self):
        self.api.sym_clear_audio(self.ctx)

    def detach(self):
        self.api.sym_detach_audio(self.ctx)

    def next_token(self):
        token = c.c_uint32()
        check(self.api.sym_next(self.ctx, c.byref(token)))
        return token.value

    def logits(self):
        buf = (c.c_float * 24576)()
        check(self.api.sym_logits(self.ctx, buf, len(buf)))
        return buf

    def add_readings(self, layout, pairs):
        from songyan_omni.tokenizer import LAYOUT_TOKEN
        if not hasattr(self, "readings"):
            self.readings = {}
            ptr, u32 = c.c_void_p, c.c_uint32
            self.api.sym_create_readings.argtypes = (c.c_int, c.POINTER(Reading), u32, c.POINTER(ptr))
            self.api.sym_free_readings.argtypes = (ptr,)
            self.api.sym_free_readings.restype = None
            self.api.sym_match_keys.argtypes = (ptr, ptr, c.c_char_p, c.c_size_t, c.c_float, u32,
                                                 u32, c.c_float, c.POINTER(u32), c.POINTER(u32),
                                                 c.POINTER(c.c_float))
        readings = (Reading * len(pairs))(*(Reading(t, s.encode("ascii")) for t, s in pairs))
        handle = c.c_void_p()
        check(self.api.sym_create_readings(LAYOUT_TOKEN[layout], readings, len(pairs), c.byref(handle)))
        if layout in self.readings:
            self.api.sym_free_readings(self.readings[layout])
        self.readings[layout] = handle

    def keyboard_beam(self, width, limit, margin=0., *, phonetic=None):
        ids = (c.c_uint32 * (width*limit))()
        lengths = (c.c_uint32 * width)()
        logps = (c.c_float * width)()
        if phonetic:
            layout, keys, cost = phonetic
            raw = keys.encode("ascii")
            count = check(self.api.sym_match_keys(self.ctx, self.readings[layout], raw, len(raw), cost,
                                                   width, limit, margin, ids, lengths, logps))
        else:
            count = check(self.api.sym_keyboard_beam(self.ctx, width, limit, margin, ids, lengths, logps))
        return [(ids[j*limit:j*limit+lengths[j]], logps[j]) for j in range(count)]

    def generate_ids(self, limit, *, score=False):
        result = (c.c_uint32 * limit)()
        logp = c.c_float()
        count = check(self.api.sym_generate(self.ctx, result, limit, c.byref(logp) if score else None))
        return result[:count], logp.value

    def generate(self, prompt, limit):
        self.forward(prompt)
        result, _ = self.generate_ids(limit)
        return self.decode(result), len(result) == limit


def evaluate(session, path, out, normalized=False):
    data = json.loads(path.read_text())
    keys, times, prefill, report = [], [], [], {}
    prefix = session.forward([1])
    for group, rows in data.items():
        penalty = 0. if "rerank" in group else .15
        ref = "normalized" if normalized else "unnormalized"
        gold = old = same = correct = changes = gained = lost = 0
        for r in rows:
            candidates = r["candidates"]
            if len(candidates) < 2:
                r["native"] = candidates[0] if candidates else ""
            else:
                t = perf_counter_ns()
                if r["context"]:
                    prefix = session.forward([1, *session.encode(r["context"])])
                else:
                    prefix = 1
                ready = perf_counter_ns()
                values = session.rank(prefix, candidates, normalized)
                end = perf_counter_ns()
                times.append(end-ready)
                if r["context"]:
                    prefill.append(ready-t)
                if len(candidates) > 1:
                    keys.append(end-t)
                if not all(map(math.isfinite, values)):
                    raise ValueError("Nonfinite native score")
                i = max(range(len(candidates)), key=lambda k: values[k] - k*penalty)
                r["native"], r["native_scores"] = candidates[i], values
            ok, before = r["native"] == r["ref"], r[ref] == r["ref"]
            gold += before
            old += r["v9"] == r["ref"]
            same += r["native"] == r[ref]
            correct += ok
            gained += ok and not before
            lost += before and not ok
            changes += len(candidates) > 1
        report[group] = dict(n=len(rows), choice=changes, v9=old, torch=gold, native=correct,
                             unchanged=same, gained=gained, lost=lost)
        print(group, report[group], flush=True)
    latency = dict(ranking_only_ms=ms(times), multiple_incl_context_ms=ms(keys), context_ms=ms(prefill))
    print("latency", latency, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    (out/"runtime_metrics.json").write_text(json.dumps(dict(groups=report, normalize=normalized, latency=latency), indent=2))
    (out/"runtime_predictions.json").write_text(json.dumps(data, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    for name in ("lib", "keyboard", "typing", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--normalize", action="store_true")
    opts = p.parse_args()
    t = perf_counter_ns()
    s = Session(opts.lib, opts.keyboard)
    print("Open ms", (perf_counter_ns()-t)/1.e6)
    try:
        evaluate(s, opts.typing, opts.out, opts.normalize)
    finally:
        s.close()


if __name__ == "__main__":
    main()
