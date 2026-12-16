"""End-to-end Python-to-C++ numerical parity and fail-closed verification for SongyanOmni v10."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from songyan_omni.config import SongyanOmniConfig
from songyan_omni.export_v10 import export_syasr, export_sybase, export_sypack
from songyan_omni.model import SongyanOmniV10
from songyan_omni.tokenizer import (
    AUDIO_END_ID,
    AUDIO_START_ID,
    BOS_ID,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)

SYV10_OK = 0
SYV10_ERR_INTEGRITY = -4
SYV10_ERR_ARCH_MISMATCH = -5

SYV10_LOAD_DEFAULT = 0
SYV10_LOAD_VERIFY_CRC32 = 1 << 0
SYV10_LOAD_VERIFY_SHA256 = 1 << 1


class Syv10BaseInfo(ctypes.Structure):
    _fields_ = [
        ("format_magic", ctypes.c_char * 4),
        ("format_version", ctypes.c_uint32),
        ("tier", ctypes.c_char * 16),
        ("capabilities", ctypes.c_uint32),
        ("file_bytes", ctypes.c_uint64),
        ("est_active_ram_bytes", ctypes.c_uint64),
        ("vocab_size", ctypes.c_uint32),
        ("d_model", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("shared_ffn_dim", ctypes.c_uint32),
        ("pack_ffn_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("mhc_streams", ctypes.c_uint32),
        ("qat_bits", ctypes.c_uint32),
        ("num_embedded_packs", ctypes.c_uint32),
        ("arch_hash", ctypes.c_uint8 * 32),
    ]


class Syv10RouterPrior(ctypes.Structure):
    _fields_ = [
        ("pack_name", ctypes.c_char_p),
        ("bias", ctypes.c_float),
    ]


class Syv10Prediction(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char * 64),
        ("score", ctypes.c_float),
    ]


class Syv10Hypothesis(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char * 192),
        ("score", ctypes.c_float),
    ]


SYV10_SCORE_SELF_NORM = 0
SYV10_SCORE_EXACT = 1


def _load_lib() -> ctypes.CDLL:
    override = os.environ.get("SYV10_LIB_PATH", "").strip()
    if override:
        lib_path = Path(override)
        if not lib_path.is_file():
            raise FileNotFoundError(f"SYV10_LIB_PATH not found: {lib_path}")
    else:
        build_dir = ROOT / "runtime" / "build"
        candidates = [
            build_dir / "libsongyan_omni_v10.dylib",
            build_dir / "libsongyan_omni_v10.so",
        ]
        lib_path = next((p for p in candidates if p.is_file()), None)
        if lib_path is None:
            raise FileNotFoundError(f"Shared library not found in {build_dir}. Build runtime/build first.")
    lib = ctypes.CDLL(str(lib_path))

    c_vp = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_i32 = ctypes.c_int32
    c_sz = ctypes.c_size_t
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_str_p = ctypes.POINTER(ctypes.c_char_p)

    lib.syv10_inspect_file_mmap.argtypes = [ctypes.c_char_p, ctypes.POINTER(Syv10BaseInfo)]
    lib.syv10_inspect_file_mmap.restype = ctypes.c_int

    lib.syv10_base_load_mmap.argtypes = [ctypes.c_char_p, c_u32, ctypes.POINTER(c_vp)]
    lib.syv10_base_load_mmap.restype = ctypes.c_int

    lib.syv10_base_load_fd.argtypes = [ctypes.c_int, c_u64, c_u64, c_u32, ctypes.POINTER(c_vp)]
    lib.syv10_base_load_fd.restype = ctypes.c_int

    lib.syv10_base_free.argtypes = [c_vp]
    lib.syv10_base_free.restype = None

    lib.syv10_base_get_info.argtypes = [c_vp, ctypes.POINTER(Syv10BaseInfo)]
    lib.syv10_base_get_info.restype = ctypes.c_int

    lib.syv10_pack_load_mmap.argtypes = [ctypes.c_char_p, c_u32, ctypes.POINTER(c_vp)]
    lib.syv10_pack_load_mmap.restype = ctypes.c_int

    lib.syv10_pack_free.argtypes = [c_vp]
    lib.syv10_pack_free.restype = None

    lib.syv10_asr_load_mmap.argtypes = [ctypes.c_char_p, c_u32, ctypes.POINTER(c_vp)]
    lib.syv10_asr_load_mmap.restype = ctypes.c_int

    lib.syv10_asr_free.argtypes = [c_vp]
    lib.syv10_asr_free.restype = None

    lib.syv10_session_create.argtypes = [c_vp]
    lib.syv10_session_create.restype = c_vp

    lib.syv10_session_free.argtypes = [c_vp]
    lib.syv10_session_free.restype = None

    lib.syv10_session_reset.argtypes = [c_vp]
    lib.syv10_session_reset.restype = None

    lib.syv10_session_trim_memory.argtypes = [c_vp]
    lib.syv10_session_trim_memory.restype = None

    lib.syv10_session_set_num_threads.argtypes = [c_vp, ctypes.c_int]
    lib.syv10_session_set_num_threads.restype = ctypes.c_int

    lib.syv10_session_mount_pack.argtypes = [c_vp, c_vp]
    lib.syv10_session_mount_pack.restype = ctypes.c_int

    lib.syv10_session_unmount_pack.argtypes = [c_vp, ctypes.c_char_p]
    lib.syv10_session_unmount_pack.restype = ctypes.c_int

    lib.syv10_session_attach_asr.argtypes = [c_vp, c_vp]
    lib.syv10_session_attach_asr.restype = ctypes.c_int

    lib.syv10_session_set_asr_mode.argtypes = [c_vp, ctypes.c_int]
    lib.syv10_session_detach_asr.argtypes = [c_vp]
    lib.syv10_session_detach_asr.restype = None

    lib.syv10_session_set_asr_mode.restype = None

    lib.syv10_session_set_allowed_packs.argtypes = [c_vp, c_str_p, c_sz]
    lib.syv10_session_set_allowed_packs.restype = ctypes.c_int

    lib.syv10_session_set_router_priors.argtypes = [c_vp, ctypes.POINTER(Syv10RouterPrior), c_sz]
    lib.syv10_session_set_router_priors.restype = ctypes.c_int

    lib.syv10_tokenize.argtypes = [c_vp, ctypes.c_char_p, c_sz, ctypes.c_int, ctypes.c_int, c_i32_p, c_sz]
    lib.syv10_tokenize.restype = ctypes.c_int

    lib.syv10_detokenize.argtypes = [c_vp, c_i32_p, c_sz, ctypes.c_int, ctypes.c_char_p, c_sz]
    lib.syv10_detokenize.restype = ctypes.c_int

    lib.syv10_forward_tokens.argtypes = [c_vp, c_i32_p, c_sz, c_f32_p, ctypes.c_int]
    lib.syv10_forward_tokens.restype = ctypes.c_int

    lib.syv10_forward_embeds.argtypes = [
        c_vp, c_f32_p, c_i32_p, c_u8_p, c_u8_p, c_sz, c_f32_p, ctypes.c_int
    ]
    lib.syv10_forward_embeds.restype = ctypes.c_int

    lib.syv10_session_set_context.argtypes = [c_vp, ctypes.c_char_p, c_sz]
    lib.syv10_session_set_context.restype = ctypes.c_int

    lib.syv10_score_candidates.argtypes = [c_vp, c_str_p, c_sz, c_f32_p, ctypes.c_int]
    lib.syv10_score_candidates.restype = ctypes.c_int

    lib.syv10_score_candidates_ex.argtypes = [c_vp, c_str_p, c_sz, c_f32_p, ctypes.c_int, c_u32]
    lib.syv10_score_candidates_ex.restype = ctypes.c_int

    lib.syv10_score_ime_phonetic.argtypes = [
        c_vp, ctypes.c_char_p, c_sz, ctypes.c_int, c_str_p, c_sz, c_str_p, c_sz, c_f32_p, ctypes.c_int
    ]
    lib.syv10_score_ime_phonetic.restype = ctypes.c_int

    lib.syv10_predict_next.argtypes = [c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Prediction)]
    lib.syv10_predict_next.restype = ctypes.c_int

    lib.syv10_complete_prefix.argtypes = [
        c_vp, ctypes.c_char_p, c_sz, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Prediction)
    ]
    lib.syv10_complete_prefix.restype = ctypes.c_int

    lib.syv10_generate_from_phonetic.argtypes = [
        c_vp, ctypes.c_int, c_str_p, c_str_p, c_sz, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Hypothesis)
    ]
    lib.syv10_generate_from_phonetic.restype = ctypes.c_int

    lib.syv10_generate_from_pinyin.argtypes = [
        c_vp, c_str_p, c_str_p, c_sz, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Hypothesis)
    ]
    lib.syv10_generate_from_pinyin.restype = ctypes.c_int

    lib.syv10_score_token_profile.argtypes = [c_vp, ctypes.c_char_p, c_f32_p, c_sz]
    lib.syv10_score_token_profile.restype = ctypes.c_int

    lib.syv10_patch_span.argtypes = [
        c_vp, ctypes.c_char_p, c_str_p, ctypes.POINTER(c_f32_p), c_sz, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Hypothesis)
    ]
    lib.syv10_patch_span.restype = ctypes.c_int

    lib.syv10_asr_project_taps.argtypes = [
        c_vp, ctypes.POINTER(c_f32_p), c_sz, c_sz, c_f32_p, c_f32_p
    ]
    lib.syv10_asr_project_taps.restype = ctypes.c_int

    # Legacy songyan_lm.h polymorphic bridge
    lib.sylm_model_load_mmap.argtypes = [ctypes.c_char_p]
    lib.sylm_model_load_mmap.restype = c_vp
    lib.sylm_model_free.argtypes = [c_vp]
    lib.sylm_model_free.restype = None
    lib.sylm_session_create.argtypes = [c_vp]
    lib.sylm_session_create.restype = c_vp
    lib.sylm_session_free.argtypes = [c_vp]
    lib.sylm_session_free.restype = None
    lib.sylm_session_set_context.argtypes = [c_vp, ctypes.c_char_p, c_sz]
    lib.sylm_session_set_context.restype = ctypes.c_int
    lib.sylm_score_candidates.argtypes = [c_vp, c_str_p, c_sz, c_f32_p, ctypes.c_int]
    lib.sylm_score_candidates.restype = ctypes.c_int
    lib.sylm_predict_next.argtypes = [c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Prediction)]
    lib.sylm_predict_next.restype = ctypes.c_int
    lib.sylm_complete_prefix.argtypes = [
        c_vp, ctypes.c_char_p, c_sz, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Prediction)
    ]
    lib.sylm_complete_prefix.restype = ctypes.c_int
    lib.sylm_generate_from_pinyin.argtypes = [
        c_vp, c_str_p, c_str_p, c_sz, ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Hypothesis)
    ]
    lib.sylm_generate_from_pinyin.restype = ctypes.c_int
    lib.sylm_score_token_profile.argtypes = [c_vp, ctypes.c_char_p, c_f32_p, c_sz]
    lib.sylm_score_token_profile.restype = ctypes.c_int
    lib.sylm_patch_span.argtypes = [
        c_vp, ctypes.c_char_p, c_str_p, ctypes.POINTER(c_f32_p), c_sz, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(Syv10Hypothesis)
    ]
    lib.sylm_patch_span.restype = ctypes.c_int

    return lib


def _make_tiny_model(mhc_streams: int = 4, qat_bits: int = 4, seed: int = 2026) -> SongyanOmniV10:
    torch.manual_seed(seed)
    cfg = SongyanOmniConfig(
        tier="test_tiny",
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        shared_ffn_dim=64,
        mhc_streams=mhc_streams,
        pack_names=("cmn", "en"),
        pack_ffn_dim=96,
        engram_layers=(1, 2),
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
        qat_bits=qat_bits,
        qat_hadamard=True,
        audio_encoder_dim=64,
        audio_fusion_layers=(1, 2, 3, 4),
        audio_projector_ffn_dim=64,
        speech_pack_ffn_dim=64,
    )
    model = SongyanOmniV10(cfg, with_speech_adapter=True)
    model.add_language_pack("yue")
    # Activate non-trivial Conv1d, mHC dynamic projections, and Engram gating so every path is tested!
    with torch.no_grad():
        for layer in model.layers:
            if layer.conv is not None:
                layer.conv.conv.weight.normal_(0.0, 0.15)
            for mhc in (layer.mhc_attn, layer.mhc_ffn):
                mhc.mhc_proj_pre.weight.normal_(0.0, 0.1)
                mhc.mhc_proj_post.weight.normal_(0.0, 0.1)
                mhc.mhc_proj_res.weight.normal_(0.0, 0.1)
            if layer.has_engram:
                for eng in layer.engram_packs.values():
                    eng.engram_alpha.fill_(0.5)
            # Make pack_yue router bias competitive so mounting pack_yue visibly changes routing
            layer.router.router_biases["yue"].fill_(0.35)
    model.set_qat(True, bits=qat_bits)
    model.eval()
    return model


def _run_cpp_forward(lib: ctypes.CDLL, sess: ctypes.c_void_p, ids: list[int], all_logits: bool = True) -> np.ndarray:
    arr = np.array(ids, dtype=np.int32)
    T = len(ids)
    out_shape = (T, VOCAB_SIZE) if all_logits else (VOCAB_SIZE,)
    out = np.empty(out_shape, dtype=np.float32)
    st = lib.syv10_forward_tokens(
        sess,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        T,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        1 if all_logits else 0,
    )
    assert st == SYV10_OK, f"syv10_forward_tokens failed with status {st}"
    return out


def run_all_parity_tests() -> None:
    lib = _load_lib()
    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")

    with tempfile.TemporaryDirectory(prefix="syv10_parity_") as td:
        tmp = Path(td)

        # ------------------------------------------------------------------
        # 1. Full Q4_G32 + mHC(n=4) + Conv1d + Engram + pack_yue + .syasr parity
        # ------------------------------------------------------------------
        model = _make_tiny_model(mhc_streams=4, qat_bits=4, seed=2026)
        base_path = tmp / "tiny_q4.sybase"
        yue_path = tmp / "pack_yue.sypack"
        asr_path = tmp / "tiny_speech.syasr"
        bad_yue_path = tmp / "pack_yue_badhash.sypack"

        # Export with packed QuEST Q4_G32 (+ H_32) linear layers and FP16 embed/engram for exact PyTorch parity
        export_sybase(
            model, tok, base_path, embedded_packs=("cmn", "en"),
            embed_dtype="f16", engram_table_dtype="f16",
        )
        export_sypack(model, "yue", yue_path, engram_table_dtype="f16")
        export_syasr(model, asr_path)
        export_sypack(model, "yue", bad_yue_path, engram_table_dtype="f16", arch_salt=b"wrong_base_checkpoint")

        # Introspect header
        info = Syv10BaseInfo()
        assert lib.syv10_inspect_file_mmap(str(base_path).encode(), ctypes.byref(info)) == SYV10_OK
        assert info.format_magic == b"SYBS"
        assert info.vocab_size == VOCAB_SIZE
        assert info.d_model == 64 and info.n_layers == 4 and info.mhc_streams == 4
        assert info.num_embedded_packs == 2
        assert info.est_active_ram_bytes > 0

        # Load with full CRC32 + SHA-256 verification
        base_h = ctypes.c_void_p()
        flags = SYV10_LOAD_VERIFY_CRC32 | SYV10_LOAD_VERIFY_SHA256
        assert lib.syv10_base_load_mmap(str(base_path).encode(), flags, ctypes.byref(base_h)) == SYV10_OK
        yue_h = ctypes.c_void_p()
        assert lib.syv10_pack_load_mmap(str(yue_path).encode(), flags, ctypes.byref(yue_h)) == SYV10_OK
        bad_yue_h = ctypes.c_void_p()
        assert lib.syv10_pack_load_mmap(str(bad_yue_path).encode(), flags, ctypes.byref(bad_yue_h)) == SYV10_OK
        asr_h = ctypes.c_void_p()
        assert lib.syv10_asr_load_mmap(str(asr_path).encode(), flags, ctypes.byref(asr_h)) == SYV10_OK

        sess = lib.syv10_session_create(base_h)
        assert sess

        # Tokenizer parity (Mandarin, Cantonese, English, CSW, byte-fallback emoji)
        for sample in (
            "今天天气很好，帮我把 PR 合并到 GitHub！",
            "唔該幫我睇下呢個 API 係咪過咗期呀",
            "Hello Kubernetes & PyTorch 2026 🚀",
        ):
            py_ids = tok.encode(sample, add_bos=True, add_eos=False)
            buf = (ctypes.c_int32 * 256)()
            raw = sample.encode("utf-8")
            n = lib.syv10_tokenize(base_h, raw, len(raw), 1, 0, buf, 256)
            assert list(buf[:n]) == py_ids, f"Tokenizer mismatch on {sample!r}"
        print("[PASS] Tokenizer C++ <-> Python exact parity (CMN/YUE/EN/CSW/Emoji)")

        # A. Base CMN/EN parity (full sequence + incremental T=1)
        ids = [BOS_ID, 400, 401, 402, 500, 501, 14100, 14101]
        ids_t = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            pt_base = model(input_ids=ids_t, allowed_packs=("cmn", "en"))["logits"][0].numpy()

        lib.syv10_session_reset(sess)
        cpp_base = _run_cpp_forward(lib, sess, ids, all_logits=True)
        diff_base = float(np.max(np.abs(pt_base - cpp_base)))
        print(f"[INFO] Base CMN/EN Q4_G32+H32 max_abs_diff = {diff_base:.6f}")
        assert diff_base < 2e-3, f"Base CMN/EN parity diff too high: {diff_base}"

        # Incremental T=1 parity
        lib.syv10_session_reset(sess)
        _run_cpp_forward(lib, sess, ids[:4], all_logits=False)
        inc_last = None
        for t in range(4, len(ids)):
            inc_last = _run_cpp_forward(lib, sess, [ids[t]], all_logits=False)
        inc_diff = float(np.max(np.abs(inc_last - cpp_base[-1])))
        assert inc_diff == 0.0, f"Incremental T=1 vs prefill drift: {inc_diff}"
        print(f"[PASS] Base CMN/EN parity (max_abs_diff={diff_base:.6f} < 2e-3, T=1 drift={inc_diff:.1e})")

        # B. Mounted pack_yue parity
        assert lib.syv10_session_mount_pack(sess, yue_h) == SYV10_OK
        with torch.no_grad():
            pt_yue = model(input_ids=ids_t, allowed_packs=("cmn", "en", "yue"))["logits"][0].numpy()
        lib.syv10_session_reset(sess)
        cpp_yue = _run_cpp_forward(lib, sess, ids, all_logits=True)
        diff_yue = float(np.max(np.abs(pt_yue - cpp_yue)))
        # Ensure mounting pack_yue actually exercised different routing from base
        assert float(np.max(np.abs(cpp_yue - cpp_base))) > 1e-3, "pack_yue did not affect logits!"
        assert diff_yue < 2e-3, f"Mounted pack_yue parity diff too high: {diff_yue}"
        print(f"[PASS] Mounted pack_yue parity (max_abs_diff={diff_yue:.6f} < 2e-3)")

        # Router prior bias parity
        priors = (Syv10RouterPrior * 1)(Syv10RouterPrior(b"yue", 2.5))
        assert lib.syv10_session_set_router_priors(sess, priors, 1) == SYV10_OK
        with torch.no_grad():
            pt_rpb = model(
                input_ids=ids_t,
                allowed_packs=("cmn", "en", "yue"),
                router_prior_bias={"yue": 2.5},
            )["logits"][0].numpy()
        lib.syv10_session_reset(sess)
        cpp_rpb = _run_cpp_forward(lib, sess, ids, all_logits=True)
        diff_rpb = float(np.max(np.abs(pt_rpb - cpp_rpb)))
        assert diff_rpb < 2e-3, f"Router prior bias parity diff too high: {diff_rpb}"
        assert lib.syv10_session_set_router_priors(sess, None, 0) == SYV10_OK

        # C. Exact 0.0 drift when pack_yue is masked by schema OR unmounted
        allowed_arr = (ctypes.c_char_p * 2)(b"cmn", b"en")
        assert lib.syv10_session_set_allowed_packs(sess, allowed_arr, 2) == SYV10_OK
        lib.syv10_session_reset(sess)
        cpp_masked = _run_cpp_forward(lib, sess, ids, all_logits=True)
        drift_masked = float(np.max(np.abs(cpp_masked - cpp_base)))
        assert drift_masked == 0.0, f"Schema-masked drift != 0.0: {drift_masked}"

        assert lib.syv10_session_set_allowed_packs(sess, None, 0) == SYV10_OK
        assert lib.syv10_session_unmount_pack(sess, b"yue") == SYV10_OK
        lib.syv10_session_reset(sess)
        cpp_unmounted = _run_cpp_forward(lib, sess, ids, all_logits=True)
        drift_unmounted = float(np.max(np.abs(cpp_unmounted - cpp_base)))
        assert drift_unmounted == 0.0, f"Unmounted drift != 0.0: {drift_unmounted}"
        print("[PASS] Zero drift verified: masked=0.0, unmounted=0.0")

        # D. Fail-closed base_arch_hash mismatch & integrity corruption
        assert lib.syv10_session_mount_pack(sess, bad_yue_h) == SYV10_ERR_ARCH_MISMATCH
        # Verify session still works cleanly after rejected mount!
        lib.syv10_session_reset(sess)
        cpp_after_reject = _run_cpp_forward(lib, sess, ids, all_logits=True)
        assert float(np.max(np.abs(cpp_after_reject - cpp_base))) == 0.0

        # Flip 1 byte in .sypack payload -> SHA256 & CRC32 must reject
        corrupt_pack = tmp / "pack_yue_corrupt.sypack"
        raw_pk = bytearray(yue_path.read_bytes())
        raw_pk[-17] ^= 0xFF
        corrupt_pack.write_bytes(bytes(raw_pk))
        tmp_h = ctypes.c_void_p()
        assert lib.syv10_pack_load_mmap(str(corrupt_pack).encode(), SYV10_LOAD_VERIFY_SHA256, ctypes.byref(tmp_h)) == SYV10_ERR_INTEGRITY
        assert lib.syv10_pack_load_mmap(str(corrupt_pack).encode(), SYV10_LOAD_VERIFY_CRC32, ctypes.byref(tmp_h)) == SYV10_ERR_INTEGRITY

        # Flip 1 byte in .sybase header -> default load must reject header CRC32
        corrupt_base = tmp / "tiny_corrupt_hdr.sybase"
        raw_bs = bytearray(base_path.read_bytes())
        raw_bs[20] ^= 0x01
        corrupt_base.write_bytes(bytes(raw_bs))
        assert lib.syv10_base_load_mmap(str(corrupt_base).encode(), SYV10_LOAD_DEFAULT, ctypes.byref(tmp_h)) == SYV10_ERR_INTEGRITY
        print("[PASS] Fail-closed base_arch_hash mismatch & SHA-256 / CRC32 corruption checks")

        # E. POSIX fd + non-page-aligned offset + length loading (Android ParcelFileDescriptor / APK asset)
        packed_container = tmp / "apk_asset_container.bin"
        prefix_pad = b"X" * 1234
        base_bytes = base_path.read_bytes()
        packed_container.write_bytes(prefix_pad + base_bytes + b"TAIL" * 100)
        fd = os.open(str(packed_container), os.O_RDONLY)
        try:
            fd_base_h = ctypes.c_void_p()
            st = lib.syv10_base_load_fd(fd, len(prefix_pad), len(base_bytes), flags, ctypes.byref(fd_base_h))
            assert st == SYV10_OK, f"syv10_base_load_fd(offset=1234) failed: {st}"
            fd_sess = lib.syv10_session_create(fd_base_h)
            cpp_fd = _run_cpp_forward(lib, fd_sess, ids, all_logits=True)
            assert float(np.max(np.abs(cpp_fd - cpp_base))) == 0.0
            lib.syv10_session_free(fd_sess)
            lib.syv10_base_free(fd_base_h)
        finally:
            os.close(fd)
        print("[PASS] POSIX fd + non-page-aligned offset (1234) mmap parity == 0.0")

        # F. Speech Adapter (.syasr) + 25Hz Aux-CTC + Multimodal speech_ffn parity
        assert lib.syv10_session_attach_asr(sess, asr_h) == SYV10_OK
        torch.manual_seed(77)
        T_a = 6
        taps_pt = [torch.randn(1, T_a, 64) for _ in range(4)]
        with torch.no_grad():
            pt_aemb, pt_ctc = model.speech_adapter(taps_pt, model.embed_tokens.weight, compute_aux_ctc=True)
            pt_aemb_np = pt_aemb[0].numpy()
            pt_ctc_np = pt_ctc[0].numpy()

        taps_np = [np.ascontiguousarray(t[0].numpy().astype(np.float32)) for t in taps_pt]
        tap_ptrs = (ctypes.POINTER(ctypes.c_float) * 4)(
            *[arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for arr in taps_np]
        )
        cpp_aemb = np.empty((T_a, 64), dtype=np.float32)
        cpp_ctc = np.empty((2 * T_a, VOCAB_SIZE), dtype=np.float32)
        st = lib.syv10_asr_project_taps(
            sess,
            tap_ptrs,
            4,
            T_a,
            cpp_aemb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cpp_ctc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        assert st == SYV10_OK
        diff_aemb = float(np.max(np.abs(pt_aemb_np - cpp_aemb)))
        diff_ctc = float(np.max(np.abs(pt_ctc_np - cpp_ctc)))
        assert diff_aemb < 2e-3, f"Audio embeds diff too high: {diff_aemb}"
        assert diff_ctc < 2e-3, f"25Hz Aux-CTC diff too high: {diff_ctc}"

        # Multimodal forward with audio_frame_mask routing to speech_ffn
        prefix_ids = torch.tensor([[BOS_ID, AUDIO_START_ID]], dtype=torch.long)
        suffix_ids = torch.tensor([[AUDIO_END_ID, 500, 501]], dtype=torch.long)
        with torch.no_grad():
            full_emb_pt = torch.cat(
                [model.embed_tokens(prefix_ids), pt_aemb, model.embed_tokens(suffix_ids)], dim=1
            )
            amask_pt = torch.cat(
                [torch.zeros((1, 2), dtype=torch.bool), torch.ones((1, T_a), dtype=torch.bool), torch.zeros((1, 3), dtype=torch.bool)],
                dim=1,
            )
            etids_pt = torch.cat([prefix_ids, torch.zeros((1, T_a), dtype=torch.long), suffix_ids], dim=1)
            rmask_pt = torch.cat(
                [torch.tensor([[True, True]]), torch.zeros((1, T_a), dtype=torch.bool), torch.tensor([[True, False, False]])],
                dim=1,
            )
            pt_mm = model(
                inputs_embeds=full_emb_pt,
                token_ids_for_engram=etids_pt,
                boundary_reset_mask=rmask_pt,
                audio_frame_mask=amask_pt,
                allowed_packs=("cmn", "en"),
            )["logits"][0].numpy()

        full_emb_np = np.ascontiguousarray(full_emb_pt[0].numpy().astype(np.float32))
        etids_np = np.ascontiguousarray(etids_pt[0].numpy().astype(np.int32))
        rmask_np = np.ascontiguousarray(rmask_pt[0].numpy().astype(np.uint8))
        amask_np = np.ascontiguousarray(amask_pt[0].numpy().astype(np.uint8))
        cpp_mm = np.empty((full_emb_np.shape[0], VOCAB_SIZE), dtype=np.float32)
        lib.syv10_session_reset(sess)
        st = lib.syv10_forward_embeds(
            sess,
            full_emb_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            etids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rmask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            amask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            full_emb_np.shape[0],
            cpp_mm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
        )
        assert st == SYV10_OK
        diff_mm = float(np.max(np.abs(pt_mm - cpp_mm)))
        assert diff_mm < 2e-3, f"Multimodal speech_ffn parity diff too high: {diff_mm}"
        print(f"[PASS] .syasr parity (audio_emb={diff_aemb:.6f}, ctc_25hz={diff_ctc:.6f}, mm_logits={diff_mm:.6f})")

        # F2. Arm B + Diag-6B (.syasr with ASR-only Attn LoRA r=8 + FFN LoRA r=8 + asr_ctrl_embeds + ctc_blank_bias)
        model.enable_speech_adapter(attn_lora_rank=8, attn_lora_alpha=16.0)
        for lyr in model.layers:
            assert lyr.attn.speech_lora is not None
            for p in lyr.attn.speech_lora.parameters():
                p.data.normal_(0.0, 0.15)
        model.eval()
        asr_attn_only_path = yue_path.parent / "asr_attn_lora_r8.syasr"
        export_syasr(model, asr_attn_only_path, projector_dtype="f16")
        asr_attn_only_h = ctypes.c_void_p()
        assert lib.syv10_asr_load_mmap(str(asr_attn_only_path).encode("utf-8"), flags, ctypes.byref(asr_attn_only_h)) == SYV10_OK

        model.enable_speech_adapter(
            attn_lora_rank=8, attn_lora_alpha=16.0, ffn_lora_rank=8, ffn_lora_alpha=16.0
        )
        for lyr in model.layers:
            assert lyr.speech_ffn_lora is not None
            for p in lyr.speech_ffn_lora.parameters():
                p.data.normal_(0.0, 0.15)
        model.eval()
        asr_lora_path = yue_path.parent / "asr_attn_ffn_lora_r8.syasr"
        export_syasr(model, asr_lora_path, projector_dtype="f16")
        asr_lora_handle = ctypes.c_void_p()
        assert lib.syv10_asr_load_mmap(str(asr_lora_path).encode("utf-8"), flags, ctypes.byref(asr_lora_handle)) == SYV10_OK
        assert lib.syv10_session_attach_asr(sess, asr_lora_handle) == SYV10_OK

        # 1) Verify IME typing forward_tokens (asr_mode=False) has bit-exact 0.0 drift with active attn+ffn LoRA attached!
        ime_probe = np.array([BOS_ID, 500, 501, 502], dtype=np.int32)
        lib.syv10_session_reset(sess)
        cpp_ime_lora = np.empty((4, VOCAB_SIZE), dtype=np.float32)
        assert lib.syv10_forward_tokens(
            sess, ime_probe.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 4,
            cpp_ime_lora.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1
        ) == SYV10_OK
        lib.syv10_session_detach_asr(sess)
        lib.syv10_session_reset(sess)
        cpp_ime_no_asr = np.empty((4, VOCAB_SIZE), dtype=np.float32)
        assert lib.syv10_forward_tokens(
            sess, ime_probe.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 4,
            cpp_ime_no_asr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1
        ) == SYV10_OK
        ime_fwd_drift = float(np.max(np.abs(cpp_ime_lora - cpp_ime_no_asr)))
        assert ime_fwd_drift == 0.0, f"IME forward_tokens drifted with attn+ffn LoRA attached: {ime_fwd_drift}"
        with torch.no_grad():
            pt_ime = model(input_ids=torch.tensor([ime_probe.tolist()], dtype=torch.long), allowed_packs=("cmn", "en"), asr_mode=False)["logits"][0].numpy()
        ime_lora_diff = float(np.max(np.abs(pt_ime - cpp_ime_lora)))
        assert ime_lora_diff < 2e-3, f"IME mode parity diff with attn+ffn LoRA attached: {ime_lora_diff}"

        # 2) Verify bit-exact 0.0 drift on audio_frame_mask=True from speech_ffn_lora!
        audio_only_emb = np.ascontiguousarray(pt_aemb[0].numpy().astype(np.float32))
        audio_only_etids = np.zeros(T_a, dtype=np.int32)
        audio_only_rmask = np.zeros(T_a, dtype=np.uint8)
        audio_only_amask = np.ones(T_a, dtype=np.uint8)

        assert lib.syv10_session_attach_asr(sess, asr_attn_only_h) == SYV10_OK
        lib.syv10_session_reset(sess)
        lib.syv10_session_set_asr_mode(sess, 1)
        cpp_aud_attn_only = np.empty((T_a, VOCAB_SIZE), dtype=np.float32)
        assert lib.syv10_forward_embeds(
            sess,
            audio_only_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            audio_only_etids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            audio_only_rmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            audio_only_amask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            T_a,
            cpp_aud_attn_only.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
        ) == SYV10_OK

        assert lib.syv10_session_attach_asr(sess, asr_lora_handle) == SYV10_OK
        lib.syv10_session_reset(sess)
        lib.syv10_session_set_asr_mode(sess, 1)
        cpp_aud_both = np.empty((T_a, VOCAB_SIZE), dtype=np.float32)
        assert lib.syv10_forward_embeds(
            sess,
            audio_only_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            audio_only_etids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            audio_only_rmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            audio_only_amask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            T_a,
            cpp_aud_both.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
        ) == SYV10_OK
        lib.syv10_session_set_asr_mode(sess, 0)
        audio_ffn_lora_drift = float(np.max(np.abs(cpp_aud_both - cpp_aud_attn_only)))
        assert audio_ffn_lora_drift == 0.0, f"speech_ffn_lora leaked into audio_frame_mask=True: {audio_ffn_lora_drift}"

        # 3) Verify ASR mode (asr_mode=True) uses asr_ctrl_embeds + attn_lora + ffn_lora bit-equivalently
        #    on BOTH pure token sequences AND mixed multimodal [text, audio(mask=1), text] sequences!
        asr_seq = [BOS_ID, 4, 500, 5, AUDIO_START_ID, AUDIO_END_ID, 501]
        asr_np = np.array(asr_seq, dtype=np.int32)
        with torch.no_grad():
            pt_asr_lora = model(
                input_ids=torch.tensor([asr_seq], dtype=torch.long),
                allowed_packs=("cmn", "en"),
                asr_mode=True,
            )["logits"][0].numpy()
        assert lib.syv10_session_attach_asr(sess, asr_attn_only_h) == SYV10_OK
        lib.syv10_session_reset(sess)
        lib.syv10_session_set_asr_mode(sess, 1)
        cpp_asr_attn_only = np.empty((len(asr_seq), VOCAB_SIZE), dtype=np.float32)
        assert lib.syv10_forward_tokens(
            sess, asr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(asr_seq),
            cpp_asr_attn_only.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1
        ) == SYV10_OK

        assert lib.syv10_session_attach_asr(sess, asr_lora_handle) == SYV10_OK
        lib.syv10_session_reset(sess)
        lib.syv10_session_set_asr_mode(sess, 1)
        cpp_asr_lora = np.empty((len(asr_seq), VOCAB_SIZE), dtype=np.float32)
        assert lib.syv10_forward_tokens(
            sess, asr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(asr_seq),
            cpp_asr_lora.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1
        ) == SYV10_OK
        lib.syv10_session_set_asr_mode(sess, 0)
        assert float(np.max(np.abs(cpp_asr_lora - cpp_asr_attn_only))) > 1e-2, "speech_ffn_lora had no effect in asr_mode=True!"
        asr_lora_diff = float(np.max(np.abs(pt_asr_lora - cpp_asr_lora)))
        assert asr_lora_diff < 3e-3, f"ASR Attn+FFN LoRA + ctrl embeds parity diff too high: {asr_lora_diff}"

        # Mixed multimodal sequence with asr_mode=True (prefix text -> audio frames -> suffix text)
        with torch.no_grad():
            pt_mm_lora = model(
                inputs_embeds=full_emb_pt,
                token_ids_for_engram=etids_pt,
                boundary_reset_mask=rmask_pt,
                audio_frame_mask=amask_pt,
                allowed_packs=("cmn", "en"),
                asr_mode=True,
            )["logits"][0].numpy()
        cpp_mm_lora = np.empty((full_emb_np.shape[0], VOCAB_SIZE), dtype=np.float32)
        lib.syv10_session_reset(sess)
        lib.syv10_session_set_asr_mode(sess, 1)
        assert lib.syv10_forward_embeds(
            sess,
            full_emb_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            etids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rmask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            amask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            full_emb_np.shape[0],
            cpp_mm_lora.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
        ) == SYV10_OK
        lib.syv10_session_set_asr_mode(sess, 0)
        mm_lora_diff = float(np.max(np.abs(pt_mm_lora - cpp_mm_lora)))
        assert mm_lora_diff < 3e-3, f"Mixed multimodal ASR Attn+FFN LoRA parity diff too high: {mm_lora_diff}"

        # 4) Regression test: syv10_session_set_context (fresh + incremental append) + syv10_score_candidates
        #    MUST remain bit-exact (0.0 drift) when an active nonzero .syasr Attn+FFN LoRA is attached!
        reg_ctx = "服务器排查发现是".encode("utf-8")
        reg_ctx_ext = "服务器排查发现是内存".encode("utf-8")
        reg_cands = (ctypes.c_char_p * 2)("内存泄漏".encode("utf-8"), "系统崩溃".encode("utf-8"))
        sc_with_asr = np.empty(2, dtype=np.float32)
        sc_with_asr_inc = np.empty(2, dtype=np.float32)
        sc_no_asr = np.empty(2, dtype=np.float32)
        sc_no_asr_inc = np.empty(2, dtype=np.float32)
        lib.syv10_session_set_asr_mode(sess, 1)
        assert lib.syv10_session_set_context(sess, reg_ctx, len(reg_ctx)) > 0
        assert lib.syv10_score_candidates(
            sess, reg_cands, 2, sc_with_asr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0
        ) == SYV10_OK
        # Also test incremental context append even if caller flipped asr_mode=1 in between!
        lib.syv10_session_set_asr_mode(sess, 1)
        assert lib.syv10_session_set_context(sess, reg_ctx_ext, len(reg_ctx_ext)) > 0
        assert lib.syv10_score_candidates(
            sess, reg_cands, 2, sc_with_asr_inc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0
        ) == SYV10_OK

        lib.syv10_session_detach_asr(sess)
        assert lib.syv10_session_set_context(sess, reg_ctx, len(reg_ctx)) > 0
        assert lib.syv10_score_candidates(
            sess, reg_cands, 2, sc_no_asr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0
        ) == SYV10_OK
        assert lib.syv10_session_set_context(sess, reg_ctx_ext, len(reg_ctx_ext)) > 0
        assert lib.syv10_score_candidates(
            sess, reg_cands, 2, sc_no_asr_inc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0
        ) == SYV10_OK
        ctx_drift = float(np.max(np.abs(sc_with_asr - sc_no_asr)))
        ctx_inc_drift = float(np.max(np.abs(sc_with_asr_inc - sc_no_asr_inc)))
        assert ctx_drift == 0.0, f"IME set_context drifted with .syasr Attn+FFN LoRA attached: {ctx_drift}"
        assert ctx_inc_drift == 0.0, f"IME incremental set_context drifted with .syasr Attn+FFN LoRA attached: {ctx_inc_drift}"

        print(
            f"[PASS] Arm B + Diag-6B .syasr Attn+FFN LoRA(r=8) + asr_ctrl_embeds parity "
            f"(asr_tok_diff={asr_lora_diff:.6f}, asr_mm_diff={mm_lora_diff:.6f}, "
            f"ime_fwd_drift=0.0, audio_ffn_lora_drift=0.0, set_context_drift=0.0)"
        )
        assert lib.syv10_session_attach_asr(sess, asr_h) == SYV10_OK
        lib.syv10_asr_free(asr_attn_only_h)
        lib.syv10_asr_free(asr_lora_handle)

        # G. Prefix-Trie candidate scoring & <ime_py> scoring & polymorphic songyan_lm.h
        ctx_b = "服务器排查发现是".encode("utf-8")
        assert lib.syv10_session_set_context(sess, ctx_b, len(ctx_b)) > 0
        cands_py = ["内存泄漏", "内存写漏", "内存溢出", "内存占用", "系统崩溃", "服务挂了"]
        cands_c = (ctypes.c_char_p * len(cands_py))(*[s.encode("utf-8") for s in cands_py])
        cpp_scores = np.empty(len(cands_py), dtype=np.float32)
        assert lib.syv10_score_candidates(sess, cands_c, len(cands_py), cpp_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0) == SYV10_OK

        # Verify trie-batched candidate scores match PyTorch step-by-step self-normalized scores!
        ctx_ids = tok.encode(ctx_b.decode("utf-8"), add_bos=True)
        for idx, cand in enumerate(cands_py):
            c_ids = tok.encode(cand)
            seq_t = torch.tensor([ctx_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                lg = model(input_ids=seq_t, allowed_packs=("cmn", "en"))["logits"][0]
            pt_sc = sum(float(lg[len(ctx_ids) + k - 1, c_ids[k]].item()) for k in range(len(c_ids)))
            assert abs(pt_sc - float(cpp_scores[idx])) < 4e-3, f"Trie score diff on {cand}: {pt_sc} vs {cpp_scores[idx]}"

        # Verify persistent cross-keystroke cand_pool: incremental keystrokes & warm repeat match cold == 0.0!
        lib.syv10_session_trim_memory(sess)
        assert lib.syv10_session_set_context(sess, ctx_b, len(ctx_b)) > 0
        step1 = (ctypes.c_char_p * 2)("内存".encode("utf-8"), "系统".encode("utf-8"))
        step2 = (ctypes.c_char_p * 4)("内存泄".encode("utf-8"), "内存写".encode("utf-8"), "内存溢".encode("utf-8"), "系统崩".encode("utf-8"))
        tmp_s = np.empty(4, dtype=np.float32)
        assert lib.syv10_score_candidates(sess, step1, 2, tmp_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0) == SYV10_OK
        assert lib.syv10_score_candidates(sess, step2, 4, tmp_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0) == SYV10_OK
        inc_scores = np.empty(len(cands_py), dtype=np.float32)
        warm_scores = np.empty(len(cands_py), dtype=np.float32)
        assert lib.syv10_score_candidates(sess, cands_c, len(cands_py), inc_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0) == SYV10_OK
        assert lib.syv10_score_candidates(sess, cands_c, len(cands_py), warm_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0) == SYV10_OK
        assert float(np.max(np.abs(inc_scores - cpp_scores))) == 0.0, f"cand_pool incremental drift: {inc_scores - cpp_scores}"
        assert float(np.max(np.abs(warm_scores - cpp_scores))) == 0.0, f"cand_pool warm drift: {warm_scores - cpp_scores}"

        # Verify 1-thread vs 4-thread determinism
        assert lib.syv10_session_set_num_threads(sess, 1) == SYV10_OK
        lib.syv10_session_trim_memory(sess)
        assert lib.syv10_session_set_context(sess, ctx_b, len(ctx_b)) > 0
        t1_scores = np.empty(len(cands_py), dtype=np.float32)
        assert lib.syv10_score_candidates(sess, cands_c, len(cands_py), t1_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0) == SYV10_OK
        assert float(np.max(np.abs(t1_scores - cpp_scores))) == 0.0
        assert lib.syv10_session_set_num_threads(sess, 0) == SYV10_OK

        # Verify <ime_py> phonetic scoring
        syls_c = (ctypes.c_char_p * 4)(b"nei", b"cun", b"xie", b"lou")
        py_scores = np.empty(len(cands_py), dtype=np.float32)
        assert lib.syv10_score_ime_phonetic(
            sess, ctx_b, len(ctx_b), 0, syls_c, 4, cands_c, len(cands_py),
            py_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0
        ) == SYV10_OK
        assert np.all(np.isfinite(py_scores))

        # Verify UTF-8 boundary-safe detokenize truncation on emoji (4-byte UTF-8)
        emoji_ids = tok.encode("你好🚀世界", add_bos=False, add_eos=False)
        e_arr = (ctypes.c_int32 * len(emoji_ids))(*emoji_ids)
        small_out = ctypes.create_string_buffer(9)  # 6 bytes ("你好") + 2 bytes into 4-byte 🚀 + NUL
        lib.syv10_detokenize(base_h, e_arr, len(emoji_ids), 1, small_out, 9)
        assert small_out.value.decode("utf-8") == "你好", f"Bad UTF-8 truncation: {small_out.value!r}"

        # Verify SYV10_SCORE_EXACT matches PyTorch log_softmax (< 2e-3)
        exact_scores = np.empty(len(cands_py), dtype=np.float32)
        assert lib.syv10_score_candidates_ex(
            sess, cands_c, len(cands_py), exact_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            0, SYV10_SCORE_EXACT
        ) == SYV10_OK
        for idx, cand in enumerate(cands_py):
            c_ids = tok.encode(cand)
            seq_t = torch.tensor([ctx_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                lg = model(input_ids=seq_t, allowed_packs=("cmn", "en"))["logits"][0]
                lsm = torch.log_softmax(lg, dim=-1)
            pt_exact = sum(float(lsm[len(ctx_ids) + k - 1, c_ids[k]].item()) for k in range(len(c_ids)))
            assert abs(pt_exact - float(exact_scores[idx])) < 4e-3, (
                f"EXACT log_softmax diff on {cand}: {pt_exact} vs {exact_scores[idx]}"
            )

        # Verify Tier-2: syv10_predict_next & syv10_complete_prefix (zero KV copy + 1T==4T determinism)
        preds_4t = (Syv10Prediction * 4)()
        n_p4 = lib.syv10_predict_next(sess, 4, 2, 4, preds_4t)
        assert n_p4 > 0
        for i in range(n_p4):
            assert preds_4t[i].text.decode("utf-8")
            assert np.isfinite(preds_4t[i].score)

        comp_4t = (Syv10Prediction * 4)()
        pref_b = "内存".encode("utf-8")
        n_c4 = lib.syv10_complete_prefix(sess, pref_b, len(pref_b), 2, 4, comp_4t)
        assert n_c4 > 0
        for i in range(n_c4):
            assert comp_4t[i].text.decode("utf-8").startswith("内存")
            assert np.isfinite(comp_4t[i].score)

        assert lib.syv10_session_set_num_threads(sess, 1) == SYV10_OK
        preds_1t = (Syv10Prediction * 4)()
        n_p1 = lib.syv10_predict_next(sess, 4, 2, 4, preds_1t)
        assert n_p1 == n_p4
        for i in range(n_p1):
            assert preds_1t[i].text == preds_4t[i].text
            assert abs(preds_1t[i].score - preds_4t[i].score) == 0.0
        assert lib.syv10_session_set_num_threads(sess, 0) == SYV10_OK

        # Verify Tier-3a: syv10_score_token_profile (zero-forward cache hit + exact 0.0 sum match!)
        prof = np.empty(8, dtype=np.float32)
        n_prof = lib.syv10_score_token_profile(
            sess, "内存泄漏".encode("utf-8"), prof.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 8
        )
        assert n_prof == 4
        assert abs(float(np.sum(prof[:n_prof])) - float(cpp_scores[0])) == 0.0, (
            f"token_profile sum mismatch: {float(np.sum(prof[:n_prof]))} vs {float(cpp_scores[0])}"
        )

        # Verify Tier-3b: syv10_patch_span (exact 0.0 match with score_candidates + penalty + suffix!)
        allow_span = (ctypes.c_char_p * 2)("泄写溢".encode("utf-8"), "漏出".encode("utf-8"))
        patch_hyps = (Syv10Hypothesis * 4)()
        n_patch = lib.syv10_patch_span(
            sess, "内存".encode("utf-8"), allow_span, None, 2, "".encode("utf-8"), 4, 4, patch_hyps
        )
        assert n_patch > 0
        # Verify every patched hypothesis score matches syv10_score_candidates(..., length_norm=0) == 0.0!
        patch_texts = [patch_hyps[i].text for i in range(n_patch)]
        patch_c = (ctypes.c_char_p * n_patch)(*patch_texts)
        ref_patch_sc = np.empty(n_patch, dtype=np.float32)
        assert lib.syv10_score_candidates(
            sess, patch_c, n_patch, ref_patch_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0
        ) == SYV10_OK
        for i in range(n_patch):
            assert abs(patch_hyps[i].score - float(ref_patch_sc[i])) == 0.0, (
                f"patch_span score drift on {patch_texts[i].decode()}: {patch_hyps[i].score} vs {ref_patch_sc[i]}"
            )
        # Also verify with non-empty suffix and per-char penalties
        pen0 = (ctypes.c_float * 3)(0.0, -1.5, -2.0)
        pen1 = (ctypes.c_float * 2)(0.0, -0.5)
        pen_ptrs = (ctypes.POINTER(ctypes.c_float) * 2)(pen0, pen1)
        patch_suf = (Syv10Hypothesis * 2)()
        n_psuf = lib.syv10_patch_span(
            sess, "内".encode("utf-8"), (ctypes.c_char_p * 1)("存纯".encode("utf-8")),
            (ctypes.POINTER(ctypes.c_float) * 1)((ctypes.c_float * 2)(0.0, -1.0)),
            1, "泄漏".encode("utf-8"), 2, 2, patch_suf
        )
        assert n_psuf == 2
        for i in range(n_psuf):
            txt = patch_suf[i].text.decode("utf-8")
            assert txt.startswith("内") and txt.endswith("泄漏")
            assert np.isfinite(patch_suf[i].score)

        # Verify Tier-3c: syv10_generate_from_phonetic (<ime_py> + <ime_jp> with pack_yue!)
        gen_syls = (ctypes.c_char_p * 2)(b"nei", b"cun")
        gen_allow = (ctypes.c_char_p * 2)("内那".encode("utf-8"), "存村寸".encode("utf-8"))
        gen_hyps = (Syv10Hypothesis * 4)()
        n_gen = lib.syv10_generate_from_pinyin(sess, gen_syls, gen_allow, 2, 4, 3, gen_hyps)
        assert n_gen > 0
        for i in range(n_gen):
            assert len(gen_hyps[i].text.decode("utf-8")) == 2
            assert np.isfinite(gen_hyps[i].score)
        # Repeat call hits exact-query cache with 0.0 drift!
        gen_hyps2 = (Syv10Hypothesis * 4)()
        n_gen2 = lib.syv10_generate_from_pinyin(sess, gen_syls, gen_allow, 2, 4, 3, gen_hyps2)
        assert n_gen2 == n_gen
        for i in range(n_gen):
            assert gen_hyps2[i].text == gen_hyps[i].text and gen_hyps2[i].score == gen_hyps[i].score
        # Verify incremental syllable append (3rd syllable) reuses tier3_pool prefix cleanly!
        gen_syls3 = (ctypes.c_char_p * 3)(b"nei", b"cun", b"xie")
        gen_allow3 = (ctypes.c_char_p * 3)("内那".encode("utf-8"), "存村".encode("utf-8"), "泄写".encode("utf-8"))
        gen_hyps3 = (Syv10Hypothesis * 4)()
        assert lib.syv10_generate_from_pinyin(sess, gen_syls3, gen_allow3, 3, 4, 2, gen_hyps3) > 0
        # Verify Cantonese <ime_jp> generation when pack_yue is mounted!
        assert lib.syv10_session_mount_pack(sess, yue_h) == SYV10_OK
        assert lib.syv10_session_set_context(sess, "唔該".encode("utf-8"), len("唔該".encode("utf-8"))) > 0
        jp_syls = (ctypes.c_char_p * 2)(b"bong", b"ngo")
        jp_allow = (ctypes.c_char_p * 2)("幫榜".encode("utf-8"), "我餓".encode("utf-8"))
        jp_hyps = (Syv10Hypothesis * 4)()
        n_jp = lib.syv10_generate_from_phonetic(sess, 1, jp_syls, jp_allow, 2, 4, 2, jp_hyps)
        assert n_jp > 0
        assert lib.syv10_session_unmount_pack(sess, b"yue") == SYV10_OK
        assert lib.syv10_session_set_context(sess, ctx_b, len(ctx_b)) > 0

        # Verify polymorphic songyan_lm.h loading produces exact 0.0 diff across ALL Tier-1/2/3 APIs!
        poly_m = lib.sylm_model_load_mmap(str(base_path).encode())
        assert poly_m
        poly_s = lib.sylm_session_create(poly_m)
        assert poly_s
        assert lib.sylm_session_set_context(poly_s, ctx_b, len(ctx_b)) > 0
        poly_scores = np.empty(len(cands_py), dtype=np.float32)
        assert lib.sylm_score_candidates(poly_s, cands_c, len(cands_py), poly_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 0) == 0
        assert float(np.max(np.abs(poly_scores - cpp_scores))) == 0.0

        poly_preds = (Syv10Prediction * 4)()
        assert lib.sylm_predict_next(poly_s, 4, 2, 4, poly_preds) == n_p4
        assert poly_preds[0].text == preds_4t[0].text and poly_preds[0].score == preds_4t[0].score

        poly_comp = (Syv10Prediction * 4)()
        assert lib.sylm_complete_prefix(poly_s, pref_b, len(pref_b), 2, 4, poly_comp) == n_c4
        assert poly_comp[0].text == comp_4t[0].text and poly_comp[0].score == comp_4t[0].score

        poly_prof = np.empty(8, dtype=np.float32)
        assert lib.sylm_score_token_profile(
            poly_s, "内存泄漏".encode("utf-8"), poly_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 8
        ) == 4
        assert float(np.max(np.abs(poly_prof[:4] - prof[:4]))) == 0.0

        poly_patch = (Syv10Hypothesis * 4)()
        assert lib.sylm_patch_span(
            poly_s, "内存".encode("utf-8"), allow_span, None, 2, "".encode("utf-8"), 4, 4, poly_patch
        ) == n_patch
        assert poly_patch[0].text == patch_hyps[0].text and poly_patch[0].score == patch_hyps[0].score

        poly_gen = (Syv10Hypothesis * 4)()
        assert lib.sylm_generate_from_pinyin(poly_s, gen_syls, gen_allow, 2, 4, 3, poly_gen) == n_gen
        assert poly_gen[0].text == gen_hyps[0].text and poly_gen[0].score == gen_hyps[0].score

        lib.sylm_session_free(poly_s)
        lib.sylm_model_free(poly_m)
        print("[PASS] Full Tier-1/2/3 parity (EXACT, predict, complete, profile, patch_span, <ime_py>/<ime_jp> gen & polymorphic sylm_*)")

        lib.syv10_session_free(sess)
        lib.syv10_asr_free(asr_h)
        lib.syv10_pack_free(bad_yue_h)
        lib.syv10_pack_free(yue_h)
        lib.syv10_base_free(base_h)

        # ------------------------------------------------------------------
        # 2. QuEST Q3_G32 + closed-form mHC(n=2) parity test
        # ------------------------------------------------------------------
        model_q3 = _make_tiny_model(mhc_streams=2, qat_bits=3, seed=31415)
        base_q3_path = tmp / "tiny_q3.sybase"
        export_sybase(
            model_q3, tok, base_q3_path, embedded_packs=("cmn", "en"),
            embed_dtype="f16", engram_table_dtype="f16",
        )
        q3_h = ctypes.c_void_p()
        assert lib.syv10_base_load_mmap(str(base_q3_path).encode(), flags, ctypes.byref(q3_h)) == SYV10_OK
        q3_sess = lib.syv10_session_create(q3_h)
        with torch.no_grad():
            pt_q3 = model_q3(input_ids=ids_t, allowed_packs=("cmn", "en"))["logits"][0].numpy()
        cpp_q3 = _run_cpp_forward(lib, q3_sess, ids, all_logits=True)
        diff_q3 = float(np.max(np.abs(pt_q3 - cpp_q3)))
        assert diff_q3 < 2e-3, f"Q3_G32 + mHC(n=2) parity diff too high: {diff_q3}"
        print(f"[PASS] QuEST Q3_G32 + closed-form mHC(n=2) parity (max_abs_diff={diff_q3:.6f} < 2e-3)")
        lib.syv10_session_free(q3_sess)
        lib.syv10_base_free(q3_h)

        # ------------------------------------------------------------------
        # 3. Default production Q8_ROW embed/engram export verification
        # ------------------------------------------------------------------
        base_q8_path = tmp / "tiny_q8_prod.sybase"
        yue_q8_path = tmp / "pack_yue_q8_prod.sypack"
        export_sybase(model, tok, base_q8_path, embedded_packs=("cmn", "en"))
        export_sypack(model, "yue", yue_q8_path)
        q8_h = ctypes.c_void_p()
        q8_yue_h = ctypes.c_void_p()
        assert lib.syv10_base_load_mmap(str(base_q8_path).encode(), flags, ctypes.byref(q8_h)) == SYV10_OK
        assert lib.syv10_pack_load_mmap(str(yue_q8_path).encode(), flags, ctypes.byref(q8_yue_h)) == SYV10_OK
        q8_sess = lib.syv10_session_create(q8_h)
        cpp_q8_base = _run_cpp_forward(lib, q8_sess, ids, all_logits=True)
        assert np.all(np.isfinite(cpp_q8_base))
        # Verify Q8_ROW 4-row SDOT LM head 1-thread vs 4-thread exact 0.0 determinism!
        assert lib.syv10_session_set_num_threads(q8_sess, 1) == SYV10_OK
        lib.syv10_session_reset(q8_sess)
        cpp_q8_1t = _run_cpp_forward(lib, q8_sess, ids, all_logits=True)
        assert float(np.max(np.abs(cpp_q8_base - cpp_q8_1t))) == 0.0
        assert lib.syv10_session_set_num_threads(q8_sess, 0) == SYV10_OK
        # Verify Q8_ROW logits stay close to F16 PyTorch reference (Q8 quant noise < 0.02)
        diff_q8_vs_pt = float(np.max(np.abs(cpp_q8_base - pt_base)))
        assert diff_q8_vs_pt < 0.05, f"Q8_ROW SDOT LM head diff unexpectedly large: {diff_q8_vs_pt}"
        assert lib.syv10_session_mount_pack(q8_sess, q8_yue_h) == SYV10_OK
        assert lib.syv10_session_unmount_pack(q8_sess, b"yue") == SYV10_OK
        lib.syv10_session_reset(q8_sess)
        cpp_q8_after = _run_cpp_forward(lib, q8_sess, ids, all_logits=True)
        assert float(np.max(np.abs(cpp_q8_base - cpp_q8_after))) == 0.0
        # Verify production Q8_ROW is genuinely smaller than F16
        assert base_q8_path.stat().st_size < base_path.stat().st_size
        print(
            f"[PASS] Production Q8_ROW embed+engram verified "
            f"({base_q8_path.stat().st_size/1e6:.2f} MB vs F16 {base_path.stat().st_size/1e6:.2f} MB, "
            f"1T==4T drift=0.0, unmount drift=0.0, q8_vs_fp32_max={diff_q8_vs_pt:.4f})"
        )
        lib.syv10_session_free(q8_sess)
        lib.syv10_pack_free(q8_yue_h)
        lib.syv10_base_free(q8_h)

    print("\nALL V10 PYTHON-TO-C++ NUMERICAL PARITY & FAIL-CLOSED TESTS PASSED!")


if __name__ == "__main__":
    run_all_parity_tests()
