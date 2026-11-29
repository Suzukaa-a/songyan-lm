"""Verify C++ INT8 runtime outputs and inspect per-case diagnostics on SongyanLM-v1."""

import ctypes
import json
from pathlib import Path
import time

class SylmPrediction(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char * 64), ("score", ctypes.c_float)]

def load_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    lib.sylm_model_load_mmap.argtypes = [ctypes.c_char_p]
    lib.sylm_model_load_mmap.restype = ctypes.c_void_p
    lib.sylm_model_free.argtypes = [ctypes.c_void_p]
    lib.sylm_session_create.argtypes = [ctypes.c_void_p]
    lib.sylm_session_create.restype = ctypes.c_void_p
    lib.sylm_session_free.argtypes = [ctypes.c_void_p]
    lib.sylm_session_set_context.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.sylm_session_set_context.restype = ctypes.c_int
    lib.sylm_score_candidates.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.sylm_score_candidates.restype = ctypes.c_int
    lib.sylm_predict_next.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(SylmPrediction),
    ]
    lib.sylm_predict_next.restype = ctypes.c_int
    lib.sylm_complete_prefix.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(SylmPrediction),
    ]
    lib.sylm_complete_prefix.restype = ctypes.c_int
    return lib

def main():
    root = Path(__file__).resolve().parent.parent
    lib = load_lib(str(root / "build/libsongyan_lm.dylib"))
    model = lib.sylm_model_load_mmap(str(root / "artifacts/v1/songyan_lm_v1_int8.sylm").encode())
    assert model, "Failed to load .sylm"
    sess = lib.sylm_session_create(model)

    data = json.loads((root / "eval/benchmark_cases.json").read_text(encoding="utf-8"))

    for split in ("rerank_cn", "rerank_csw", "rerank_t9"):
        ok = 0
        misses = []
        t0 = time.perf_counter()
        for item in data[split]:
            ctx = item["context"].encode("utf-8")
            lib.sylm_session_set_context(sess, ctx, len(ctx))
            cands = item["candidates"]
            arr = (ctypes.c_char_p * len(cands))(*[c.encode("utf-8") for c in cands])
            scores = (ctypes.c_float * len(cands))()
            lib.sylm_score_candidates(sess, arr, len(cands), scores, 0)
            best_i = max(range(len(cands)), key=lambda i: scores[i])
            if cands[best_i] == item["target"]:
                ok += 1
            else:
                misses.append((item["target"], cands[best_i], [(c, round(scores[i], 2)) for i, c in enumerate(cands)]))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[C++ INT8] {split:12s}: {ok}/{len(data[split])} ({ok/len(data[split])*100:.1f}%) | avg {dt_ms/len(data[split]):.2f} ms/case")
        for t, p, sc in misses:
            print(f"    MISS target={t!r} pred={p!r} scores={sc}")

    # Next-word prediction
    nw_ok = 0
    for item in data["next_word"]:
        ctx = item["context"].encode("utf-8")
        lib.sylm_session_set_context(sess, ctx, len(ctx))
        preds = (SylmPrediction * 8)()
        n = lib.sylm_predict_next(sess, 6, 3, 8, preds)
        got = [preds[i].text.decode("utf-8", errors="ignore") for i in range(n)]
        hit = any(any(p.startswith(acc) or acc.startswith(p) for acc in item["acceptable"] if p) for p in got[:6])
        if hit:
            nw_ok += 1
        print(f"  [Next] {item['context']!r} -> {got[:6]} (hit={hit})")
    print(f"[C++ INT8] next_word   : {nw_ok}/{len(data['next_word'])} ({nw_ok/len(data['next_word'])*100:.1f}%)")

    # Punctuation
    p_ok = 0
    for item in data["punctuation"]:
        ctx = item["context"].encode("utf-8")
        lib.sylm_session_set_context(sess, ctx, len(ctx))
        preds = (SylmPrediction * 5)()
        n = lib.sylm_predict_next(sess, 5, 1, 5, preds)
        got = [preds[i].text.decode("utf-8", errors="ignore") for i in range(n)]
        if any(p in item["expected"] for p in got[:3]):
            p_ok += 1
    print(f"[C++ INT8] punctuation : {p_ok}/{len(data['punctuation'])} ({p_ok/len(data['punctuation'])*100:.1f}%)")

    # Completion demo
    for ctx_s, pref in [
        ("大模型时代的", "人工"),
        ("服务器跑了一晚上突然", "内存"),
        ("这个 token 已经过期了，帮我 ", "ref"),
    ]:
        ctx = ctx_s.encode("utf-8")
        lib.sylm_session_set_context(sess, ctx, len(ctx))
        pb = pref.encode("utf-8")
        preds = (SylmPrediction * 5)()
        n = lib.sylm_complete_prefix(sess, pb, len(pb), 2, 5, preds)
        got = [pref + preds[i].text.decode("utf-8", errors="ignore") for i in range(n)]
        print(f"  [Complete] {ctx_s!r} + {pref!r} -> {got}")

    lib.sylm_session_free(sess)
    lib.sylm_model_free(model)

if __name__ == "__main__":
    main()
