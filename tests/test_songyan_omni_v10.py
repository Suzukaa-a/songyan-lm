"""Exhaustive Stage -1 unit tests for SongyanOmni v10 architecture & invariants."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

TOKENIZER_V10 = ROOT / "artifacts" / "v10" / "tokenizer_v10.json"
EVAL_ISOLATOR_V10 = ROOT / "artifacts" / "v10" / "eval_isolator_v10.json"
requires_tokenizer_v10 = pytest.mark.skipif(
    not TOKENIZER_V10.exists(),
    reason="requires gitignored artifacts/v10/tokenizer_v10.json",
)
requires_eval_isolator_v10 = pytest.mark.skipif(
    not EVAL_ISOLATOR_V10.exists(),
    reason="requires gitignored artifacts/v10/eval_isolator_v10.json",
)

from songyan_omni.config import SongyanOmniConfig, preset_v10_l, preset_v10_m, preset_v10_s
from songyan_omni.data_utils import (
    check_audio_hygiene,
    compute_normalized_mer,
    detect_repetition_hallucination,
)
from songyan_omni.eval_isolator import is_blacklisted_source
from songyan_omni.model import (
    BoundaryCausalConv1d,
    EngramPackTable,
    GlobalBatchBalanceAccumulator,
    QuESTLinear,
    SinkhornMHC,
    SongyanOmniV10,
    _make_hadamard_matrix,
    sinkhorn_knopp,
)
from songyan_omni.optim import PartitionedMuonAdamW, partition_muon_adamw_params
from songyan_omni.tokenizer import (
    AUDIO_END_ID,
    AUDIO_START_ID,
    BOS_ID,
    CTC_BLANK_ID,
    IME_HZ_ID,
    IME_PY_ID,
    VOCAB_SIZE,
    SongyanUnifiedTokenizer,
)


def _tiny_cfg(packs: tuple[str, ...] = ("cmn", "en")) -> SongyanOmniConfig:
    return SongyanOmniConfig(
        tier="test_tiny",
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        shared_ffn_dim=64,
        mhc_streams=4,
        pack_names=packs,
        pack_ffn_dim=96,
        engram_layers=(1, 2),
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
        audio_encoder_dim=64,
        audio_fusion_layers=(1, 2, 3, 4),
        audio_projector_ffn_dim=64,
        speech_pack_ffn_dim=64,
    )


def test_sinkhorn_mhc_doubly_stochastic_and_single_kv() -> None:
    torch.manual_seed(42)
    logits = torch.randn(2, 5, 4, 4) * 3.0
    ds = sinkhorn_knopp(logits, iters=20)
    assert (ds >= 0).all()
    assert (ds.sum(dim=-2) - 1.0).abs().max().item() < 1e-5
    assert (ds.sum(dim=-1) - 1.0).abs().max().item() < 0.03
    # Spectral norm of finite-iter doubly-stochastic matrix tightly bounded near 1.0
    sv_max = torch.linalg.svdvals(ds).amax().item()
    assert sv_max <= 1.005, f"Doubly stochastic spectral norm too large: {sv_max}"
    # Verify exact convergence for normal-scale logits
    ds_normal = sinkhorn_knopp(torch.randn(2, 5, 4, 4), iters=20)
    assert (ds_normal.sum(dim=-1) - 1.0).abs().max().item() < 1e-4
    assert (ds_normal.sum(dim=-2) - 1.0).abs().max().item() < 1e-5

    # Verify KV-cache has 0x stream expansion (n_streams=4 still emits [B, n_kv_heads, T, head_dim])
    cfg = _tiny_cfg()
    model = SongyanOmniV10(cfg)
    ids = torch.randint(288, 1000, (2, 12))
    out = model(input_ids=ids)
    kv0_k, kv0_v = out["kv_caches"][0]
    assert kv0_k.shape == (2, cfg.n_kv_heads, 12, cfg.head_dim)
    assert kv0_v.shape == (2, cfg.n_kv_heads, 12, cfg.head_dim)
    print("[PASS] mHC Sinkhorn doubly-stochastic + 0x KV expansion")


def test_engram_zero_init_and_phonetic_isolation() -> None:
    torch.manual_seed(7)
    eng = EngramPackTable(d_model=64, num_buckets=256, engram_dim=32, num_heads=4)
    h = torch.randn(1, 6, 64)
    ids_a = torch.tensor([[BOS_ID, IME_PY_ID, 22100, 22101, IME_HZ_ID, 500]])
    ids_b = torch.tensor([[BOS_ID, IME_PY_ID, 22250, 22300, IME_HZ_ID, 500]])

    # Zero-init guarantees exact 0.0 perturbation at step 0
    assert eng(h, ids_a).abs().max().item() == 0.0

    # After activation, changing phonetic tokens before <ime_hz> MUST NOT change Engram at pos 5
    with torch.no_grad():
        eng.engram_alpha.fill_(1.0)
    out_a = eng(h, ids_a)
    out_b = eng(h, ids_b)
    # Phonetic positions (2, 3) and single token right after reset (5) must be exact 0.0
    assert out_a[:, 2:5, :].abs().max().item() == 0.0
    assert (out_a[:, 5, :] - out_b[:, 5, :]).abs().max().item() == 0.0

    # Two valid text tokens in a row MUST activate Engram non-trivially
    ids_text = torch.tensor([[BOS_ID, 500, 501, 502, 503, 504]])
    out_text = eng(h, ids_text)
    assert out_text[:, 2:, :].abs().max().item() > 1e-4
    print("[PASS] Engram Zero-Init + phonetic namespace isolation")


def test_boundary_conv1d_audio_reset() -> None:
    torch.manual_seed(11)
    conv = BoundaryCausalConv1d(d_model=16, kernel_size=3)
    with torch.no_grad():
        conv.conv.weight.normal_(0.0, 0.5)

    x1 = torch.randn(1, 8, 16)
    x2 = x1.clone()
    x2[:, 1:4, :] += 100.0  # Perturb audio frames [1, 2, 3] before <audio_end> at pos 4
    reset = torch.tensor([[True, True, False, False, True, False, False, False]])  # reset at 0, 1, 4
    y1, _ = conv(x1, reset_mask=reset)
    y2, _ = conv(x2, reset_mask=reset)
    # Positions >= 4 (<audio_end> and all subsequent text) must have ZERO bleed from audio frames!
    assert (y1[:, 4:, :] - y2[:, 4:, :]).abs().max().item() == 0.0
    print("[PASS] BoundaryCausalConv1d zero bleed across <audio_end>")


def test_quest_hadamard_trust_gradient_qat() -> None:
    h32 = _make_hadamard_matrix(32)
    assert (h32 @ h32.T - torch.eye(32)).abs().max().item() < 1e-5

    torch.manual_seed(19)
    lin = QuESTLinear(64, 32, group_size=32, bits=4, hadamard=True, trust_mult=1.25, qat_enabled=False)
    x = torch.randn(2, 5, 64)
    assert (lin(x) - F.linear(x, lin.weight)).abs().max().item() == 0.0

    # Enable Q4 & Q3 QuEST QAT and verify finite gradients + outlier trust-region muting
    for bits in (4, 3):
        lin.bits = bits
        lin.qat_enabled = True
        with torch.no_grad():
            lin.weight.normal_(0.0, 0.1)
            lin.weight[0, 0] = 50.0  # extreme outlier outside trust boundary
        lin.zero_grad()
        y = lin(x)
        y.pow(2).mean().backward()
        assert torch.isfinite(lin.weight.grad).all()
        assert torch.isfinite(lin.clip_logit.grad).all()
        assert lin.clip_logit.grad.abs().item() > 0.0
    print("[PASS] Progressive QuEST H_32 Trust-Gradient QAT (BF16 / Q4 / Q3)")


def test_zero_forgetting_pack_expansion_and_speech_isolation() -> None:
    torch.manual_seed(123)
    cfg = _tiny_cfg(packs=("cmn", "en"))
    model = SongyanOmniV10(cfg, with_speech_adapter=False)
    ids_cmn = torch.randint(288, 900, (2, 10))
    ids_cmn[:, 0] = BOS_ID

    with torch.no_grad():
        logits_before = model(input_ids=ids_cmn, allowed_packs=("cmn", "en"))["logits"].clone()
        base_snapshot = {k: v.clone() for k, v in model.named_parameters()}

    # Stage 2: add pack_yue, freeze base + cmn + en, train pack_yue with Replay Margin Loss
    model.add_language_pack("yue")
    model.freeze_base_and_packs(trainable_packs=("yue",), train_speech=False)

    opt = PartitionedMuonAdamW(model, muon_lr=0.01, adamw_lr=1e-3)
    ids_yue = torch.randint(288, 900, (2, 10))
    ids_yue[:, 0] = BOS_ID
    replay_mask = torch.tensor([[True] * 10, [False] * 10])

    for _ in range(3):
        opt.zero_grad()
        out = model(input_ids=ids_yue)
        ce = F.cross_entropy(out["logits"][:, :-1].reshape(-1, VOCAB_SIZE), ids_yue[:, 1:].reshape(-1))
        rm = model.compute_replay_margin_loss(out["router_stats"], "yue", replay_mask, margin=0.02)
        (ce + 2.0 * rm).backward()
        opt.step()

    # Assert ZERO drift on every single frozen .sybase / pack_cmn / pack_en weight
    for name, orig in base_snapshot.items():
        cur = dict(model.named_parameters())[name]
        assert torch.equal(orig, cur), f"Frozen parameter mutated: {name}"

    # Attach Stage 3 speech adapter and mutate speech weights
    model.enable_speech_adapter()
    with torch.no_grad():
        for p in model.speech_adapter.parameters():
            p.add_(0.05)

    # Under IME Schema mask ("cmn", "en"), text typing logits MUST be bit-for-bit identical!
    with torch.no_grad():
        logits_after_masked = model(input_ids=ids_cmn, allowed_packs=("cmn", "en"))["logits"]
    assert (logits_before - logits_after_masked).abs().max().item() == 0.0

    # Removing pack_yue restores identical unmasked logits too
    model.remove_language_pack("yue")
    with torch.no_grad():
        logits_removed = model(input_ids=ids_cmn)["logits"]
    assert (logits_before - logits_removed).abs().max().item() == 0.0
    print("[PASS] 0.000000% forgetting on Stage-2 pack_yue expansion & Stage-3 speech attachment")


def test_audio_multilayer_fusion_and_25hz_aux_ctc() -> None:
    torch.manual_seed(99)
    cfg = _tiny_cfg()
    model = SongyanOmniV10(cfg, with_speech_adapter=True)

    # 20 frames at 12.5 Hz (1.6 seconds audio)
    B, T_a = 2, 20
    taps = [torch.randn(B, T_a, cfg.audio_encoder_dim) for _ in cfg.audio_fusion_layers]
    audio_embeds, ctc_logits = model.speech_adapter(taps, model.embed_tokens.weight, compute_aux_ctc=True)
    assert audio_embeds.shape == (B, T_a, cfg.d_model)
    assert ctc_logits.shape == (B, 2 * T_a, VOCAB_SIZE)  # 40 frames at 25 Hz!

    # Fast-speech reduplicated single-char CJK target (16 identical chars -> requires 31 CTC steps!)
    # Impossible at 12.5 Hz (20 frames), trivially feasible at 25 Hz (40 frames)!
    targets = torch.full((B, 16), 500, dtype=torch.long)
    log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # [T=40, B, V]
    in_lens = torch.full((B,), 2 * T_a, dtype=torch.long)
    tgt_lens = torch.full((B,), 16, dtype=torch.long)
    ctc_loss = F.ctc_loss(log_probs, targets, in_lens, tgt_lens, blank=CTC_BLANK_ID, zero_infinity=False)
    assert torch.isfinite(ctc_loss) and ctc_loss.item() > 0.0
    ctc_loss.backward()
    assert torch.isfinite(model.speech_adapter.fusion_logits.grad).all()

    # Full multimodal forward pass with <audio_start> [audio_embeds] <audio_end> [text]
    prefix = torch.tensor([[BOS_ID, AUDIO_START_ID], [BOS_ID, AUDIO_START_ID]])
    suffix = torch.tensor([[AUDIO_END_ID, 500, 501], [AUDIO_END_ID, 502, 503]])
    pre_emb = model.embed_tokens(prefix)
    suf_emb = model.embed_tokens(suffix)
    audio_embeds2, _ = model.speech_adapter(taps, model.embed_tokens.weight, compute_aux_ctc=False)
    full_emb = torch.cat([pre_emb, audio_embeds2, suf_emb], dim=1)
    audio_mask = torch.cat(
        [
            torch.zeros((B, 2), dtype=torch.bool),
            torch.ones((B, T_a), dtype=torch.bool),
            torch.zeros((B, 3), dtype=torch.bool),
        ],
        dim=1,
    )
    engram_ids = torch.cat(
        [prefix, torch.zeros((B, T_a), dtype=torch.long), suffix], dim=1
    )
    reset_mask = torch.cat(
        [
            torch.tensor([[True, True], [True, True]]),
            torch.zeros((B, T_a), dtype=torch.bool),
            torch.tensor([[True, False, False], [True, False, False]]),
        ],
        dim=1,
    )
    out = model(
        inputs_embeds=full_emb,
        token_ids_for_engram=engram_ids,
        boundary_reset_mask=reset_mask,
        audio_frame_mask=audio_mask,
    )
    assert out["logits"].shape == (B, 2 + T_a + 3, VOCAB_SIZE)
    assert torch.isfinite(out["logits"]).all()
    print("[PASS] Streaming Multi-Layer Audio Fusion + 25Hz 2x Aux-CTC + multimodal forward")


def test_muon_adamw_partition_and_global_balance() -> None:
    cfg = _tiny_cfg()
    model = SongyanOmniV10(cfg, with_speech_adapter=True)
    muon_p, adam_dec, adam_nodec = partition_muon_adamw_params(model)
    muon_names = [n for n, _ in muon_p]
    adam_names = [n for n, _ in adam_dec] + [n for n, _ in adam_nodec]

    # Hard invariant: embed_tokens, router, engram, mhc, conv, norm, clip_logit, fusion_logits NEVER in Muon!
    forbidden = ("embed_tokens", "router", "engram", "mhc", "conv", "norm", "clip_logit", "v_res_logit", "fusion_logits")
    for n in muon_names:
        assert not any(f in n.lower() for f in forbidden), f"Forbidden param in Muon: {n}"
    assert any("attn.wq.weight" in n for n in muon_names)
    assert any("pack_ffns.cmn.w_gate.weight" in n for n in muon_names)
    assert any("embed_tokens.weight" in n for n in adam_names)
    assert any("router.router_cols.cmn" in n for n in adam_names)

    # Test Global-Batch Balancing + Z-loss + 2 optimizer steps
    opt = PartitionedMuonAdamW(model, muon_lr=0.01, adamw_lr=1e-3)
    bal = GlobalBatchBalanceAccumulator()
    ids = torch.randint(288, 1000, (2, 12))
    losses = []
    for _ in range(3):
        opt.zero_grad()
        bal.reset()
        out = model(input_ids=ids, top_k=2)
        ce = F.cross_entropy(out["logits"][:, :-1].reshape(-1, VOCAB_SIZE), ids[:, 1:].reshape(-1))
        z = model.compute_z_loss(out["logits"])
        bal.accumulate(out["router_stats"])
        lb = bal.compute_loss()
        total = ce + 1e-4 * z + 0.01 * lb
        total.backward()
        opt.step()
        losses.append(total.item())
    assert losses[-1] < losses[0], f"Optimization failed to decrease loss: {losses}"
    print(f"[PASS] Muon+AdamW strict partition + Global-Batch Balance + Z-loss ({losses[0]:.3f} -> {losses[-1]:.3f})")


def test_incremental_kv_conv_engram_parity() -> None:
    torch.manual_seed(2026)
    cfg = _tiny_cfg()
    model = SongyanOmniV10(cfg, with_speech_adapter=False).eval()
    # Activate non-zero Engram & Conv1d weights to verify exact T=1 streaming parity
    with torch.no_grad():
        for layer in model.layers:
            if layer.conv is not None:
                layer.conv.conv.weight.normal_(0.0, 0.2)
            if layer.has_engram:
                for eng in layer.engram_packs.values():
                    eng.engram_alpha.fill_(0.8)

    ids = torch.tensor([[BOS_ID, 400, 401, 402, 403, 404, 405]])
    with torch.no_grad():
        full_logits = model(input_ids=ids)["logits"]
        # Prefill first 4 tokens, then decode 3 tokens step-by-step (T=1)
        out = model(input_ids=ids[:, :4])
        step_logits = [out["logits"]]
        kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
        for t in range(4, ids.size(1)):
            out = model(input_ids=ids[:, t : t + 1], kv_caches=kvs, conv_states=convs, engram_prev_ids=eng_prev)
            step_logits.append(out["logits"])
            kvs, convs, eng_prev = out["kv_caches"], out["conv_states"], out["engram_prev_ids"]
        inc_logits = torch.cat(step_logits, dim=1)
    max_diff = (full_logits - inc_logits).abs().max().item()
    assert max_diff < 1e-4, f"Incremental KV/Conv1d/Engram decode drift: {max_diff}"

    # Multi-token (T > 1) chunk prefill parity (streaming ASR chunks & librime multi-token Trie batches)
    ids_long = torch.tensor([[BOS_ID, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410]])
    with torch.no_grad():
        full_long = model(input_ids=ids_long)["logits"]
        c1 = model(input_ids=ids_long[:, :4])
        c2 = model(
            input_ids=ids_long[:, 4:9],
            kv_caches=c1["kv_caches"],
            conv_states=c1["conv_states"],
            engram_prev_ids=c1["engram_prev_ids"],
        )
        c3 = model(
            input_ids=ids_long[:, 9:],
            kv_caches=c2["kv_caches"],
            conv_states=c2["conv_states"],
            engram_prev_ids=c2["engram_prev_ids"],
        )
        chunked_long = torch.cat([c1["logits"], c2["logits"], c3["logits"]], dim=1)
    chunk_diff = (full_long - chunked_long).abs().max().item()
    assert chunk_diff < 1e-4, f"Multi-token KV chunk-prefill causal mask drift: {chunk_diff}"
    print(f"[PASS] Incremental T=1 & multi-token chunk KV+Conv1d+Engram parity (t1={max_diff:.2e}, chunk={chunk_diff:.2e})")


def test_top1_router_ce_gradient_and_lm_head_bias_zloss() -> None:
    torch.manual_seed(42)
    cfg = _tiny_cfg()
    model = SongyanOmniV10(cfg, with_speech_adapter=False)
    ids = torch.randint(288, 1000, (2, 10))
    ids[:, 0] = BOS_ID
    out = model(input_ids=ids, top_k=1)
    # lm_head_bias = -ln(V) starts log(Z) right near 0 (not ~10.1!)
    mean_abs_logz = torch.logsumexp(out["logits"].float(), dim=-1).abs().mean().item()
    assert mean_abs_logz < 0.25, f"Initial |log(Z)| too large without lm_head_bias: {mean_abs_logz}"
    ce = F.cross_entropy(out["logits"][:, :-1].reshape(-1, VOCAB_SIZE), ids[:, 1:].reshape(-1))
    ce.backward()
    # Straight-through top_k=1 must deliver non-zero CE gradient into FP32 router columns!
    router_grad_norm = sum(
        float(col.grad.abs().sum().item())
        for layer in model.layers
        for col in layer.router.router_cols.values()
        if col.grad is not None
    )
    assert router_grad_norm > 0.0, "Zero CE gradient reached router under top_k=1!"
    print(f"[PASS] Top-1 STE router CE gradient ({router_grad_norm:.4f}) + lm_head_bias init |log(Z)|={mean_abs_logz:.4f}")


def test_preset_footprints() -> None:
    print("\n=== SongyanOmni v10 Parameter & Footprint Audit ===")
    for fn in (preset_v10_l, preset_v10_m, preset_v10_s):
        cfg = fn(packs=("cmn", "en", "yue"))
        with torch.device("meta"):
            m = SongyanOmniV10(cfg, with_speech_adapter=True)
            s = m.parameter_summary()
        # Q4_G32 (~0.5625 B/param) for FFN/Attn, INT8 (~1.0 B/param) for Embed/Engram
        embed_p = cfg.vocab_size * cfg.d_model
        base_lin = s["base_params"] - embed_p
        base_mb = (embed_p * 1.0 + base_lin * 0.5625) / (1024 * 1024)
        engram_p = len(cfg.engram_layers) * 2 * cfg.engram_num_buckets * cfg.engram_dim
        pack_lin = s["pack_cmn_params"] - engram_p
        pack_mb = (engram_p * 1.0 + pack_lin * 0.5625) / (1024 * 1024)
        print(
            f"  {cfg.tier:5s} ({cfg.n_layers}L x {cfg.d_model}D, mHC n={cfg.mhc_streams}, "
            f"GQA {cfg.n_heads}Q/{cfg.n_kv_heads}KV): "
            f"base={s['base_params']/1e6:.1f}M (~{base_mb:.1f} MB) | "
            f"1x pack={s['pack_cmn_params']/1e6:.1f}M (~{pack_mb:.1f} MB incl. {engram_p/1e6:.1f}M Engram) | "
            f"speech_adapter={s['speech_adapter_params']/1e6:.1f}M | "
            f"total_lm={s['total_params']/1e6:.1f}M"
        )


def test_zero_nc_blacklist_and_asr_hygiene() -> None:
    import numpy as np

    # Every WenetSpeech variant (including WenetSpeech-Formal!) and NC/SA/eval repo MUST be blocked
    for banned in (
        "TaurenMountain/WenetSpeech-Formal",
        "wenetspeech-formal",
        "wenetspeech-formal:train",
        "ASLP-lab/WenetSpeech-Yue",
        "AISHELL/AISHELL-4",
        "openslr/slr111",
        "openslr/slr38_st-cmds",
        "openslr/slr47_primewords",
        "openslr/slr62_aidatatang",
        "openslr/slr68_magicdata",
        "JackyHoCL/cleaned_mixed_cantonese_and_english_speech",
        "ming030890/mdcc",
        "AlienKevin/wordshk_cantonese_speech",
        "laubonghaudoi/legco-speech",
        "amphion/Emilia-Dataset",
        "peoples_speech",
        "CAiRE/ASCEND",
        "BAAI/CS-Dialogue",
        "Shelton1013/SwitchLingua_audio",
        "MrSupW/ContextASR-Bench",
    ):
        assert is_blacklisted_source(banned), f"MUST blacklist: {banned}"

    for allowed in (
        "TTS-AGI/emilia-yodas",
        "openslr/slr33_aishell1",
        "openslr/slr93_aishell3",
        "changelinglab/thchs30-segment",
        "espnet/yodas-granary",
        "mythicinfinity/libriheavy",
        "edinburghcstr/ami",
        "cantonese-dev/cantonese-hk-8545",
        "CanCLID/zoengjyutgaai",
        "OpenFormosa/common_voice_25_zh-TW",
        "PolyAI/minds14",
        "google/fleurs",
        "tuetschek/multi_woz_v22",
        "HPLT/HPLT3.0:yue_Hant",
    ):
        assert not is_blacklisted_source(allowed), f"False positive blacklist: {allowed}"

    # Cantonese-safe MER parity + loop detection + audio hygiene
    mer_yue = compute_normalized_mer("唔該幫我睇下API係咪過咗期", "麻烦帮我看一下API是不是过期了", lang="yue")
    assert mer_yue <= 0.25, f"Cantonese semantic parity MER too high: {mer_yue}"
    assert detect_repetition_hallucination("把PR合并到GitHub", "把PR合并合并合并合并到GitHub")[0]
    assert not check_audio_hygiene(np.zeros(32000, dtype=np.float32))[0]
    print("[PASS] Zero-NC blacklist (incl. WenetSpeech-Formal & AISHELL-4) + Cantonese-safe MER + audio hygiene")


@requires_eval_isolator_v10
def test_stage3_v4_specaug_gating_and_soft_source_cap() -> None:
    import io
    import json
    import random
    import tarfile
    import tempfile
    import wave
    import numpy as np
    from songyan_omni.eval_isolator import EvalIsolator
    from songyan_omni.train_utils import ShardedSpeechCorpus, apply_mel_spec_augment

    # 1. SpecAugment prob=0.0 (clean annealing) & skip_mask (clean/silence draws) MUST be 100% lossless
    mel = torch.ones((2, 128, 160), dtype=torch.float32)
    vlens = torch.tensor([20, 20], dtype=torch.long)
    out_p0 = apply_mel_spec_augment(mel, vlens, prob=0.0)
    assert torch.equal(out_p0, mel), "prob=0.0 must never mask mel"
    random.seed(1234)
    out_skip = apply_mel_spec_augment(mel, vlens, skip_mask=[True, False], prob=1.0)
    assert torch.equal(out_skip[0], mel[0]), "skip_mask=True (clean draw) must remain bit-exact unmasked"
    assert float(out_skip[1].sum()) < float(mel[1].sum()), "non-skipped noisy draw must receive SpecAugment"

    # 2. ShardedSpeechCorpus: capped real sources decay to 0.25x floor (NEVER 0.0!) and unmute to 1.0x in annealing;
    #    capped synthetic sources hard-mute to 0.0!
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        real_dir = td_p / "real_shards"
        real_dir.mkdir()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.sin(np.linspace(0, 100, 16000)) * 5000).astype(np.int16).tobytes())
        wav_bytes = buf.getvalue()
        tar_p = real_dir / "s0.tar"
        with tarfile.open(tar_p, "w") as tf:
            for nm in ("a.wav", "b.wav", "c.wav"):
                info = tarfile.TarInfo(nm)
                info.size = len(wav_bytes)
                tf.addfile(info, io.BytesIO(wav_bytes))
        (real_dir / "s0.jsonl").write_text(
            json.dumps({"tar": "s0.tar", "member": "a.wav", "text": "今天成都天气特别巴适我们去吃火锅", "lang": "cmn", "source": "sichuan_dialect_small", "dur": 1.0}) + "\n"
            + json.dumps({"tar": "s0.tar", "member": "b.wav", "text": "明天上午九点半开会讨论项目进度", "lang": "cmn", "source": "clean_cmn_other", "dur": 1.0}) + "\n"
        )
        # Synthetic source with 1 clip
        synth_tar = td_p / "synth0.tar"
        with tarfile.open(synth_tar, "w") as tf:
            info = tarfile.TarInfo("c.wav")
            info.size = len(wav_bytes)
            tf.addfile(info, io.BytesIO(wav_bytes))
        (td_p / "synth_verified_clean.jsonl").write_text(
            json.dumps({"tar": str(synth_tar), "member": "c.wav", "text": "人工合成语音测试样例文本内容", "lang": "cmn", "source": "tts_synth_test", "dur": 1.0, "asr_mer": 0.0}) + "\n"
        )

        iso = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
        corp = ShardedSpeechCorpus(
            td_p,
            iso,
            small_source_max_epochs=2,
            synth_max_epochs=2,
            pool_min_clips=0,
            small_anneal_decay=1.0,
        )
        k_dial = [k for k in corp._source_keys if "sichuan" in k][0]
        k_other = [k for k in corp._source_keys if "clean_cmn_other" in k][0]
        k_synth = [k for k in corp._source_keys if "tts_synth_test" in k][0]

        # Simulate hitting max_draws on dialect (real) + synth
        corp.source_meta[k_dial]["seen"] = corp.source_meta[k_dial]["max_draws"]
        corp.source_meta[k_synth]["seen"] = corp.source_meta[k_synth]["max_draws"]
        corp._compute_source_weights()

        idx_d = corp._source_keys.index(k_dial)
        idx_o = corp._source_keys.index(k_other)
        idx_s = corp._source_keys.index(k_synth)
        assert corp._source_weights[idx_s] == 0.0, "Capped synthetic source must hard-mute to 0.0"
        assert corp._source_weights[idx_d] > 0.0, "Capped real dialect source must NEVER go extinct (0.0)!"
        ratio_sft = corp._source_weights[idx_d] / corp._source_weights[idx_o]
        assert abs(ratio_sft - 0.25) < 1e-6, f"Expected 0.25x soft floor decay, got {ratio_sft}"
        # In clean annealing (real_only=True), dialect is unmuted back to 1.0x!
        ratio_anneal = corp._anneal_source_weights[idx_d] / corp._anneal_source_weights[idx_o]
        assert abs(ratio_anneal - 1.0) < 1e-6, f"Expected 1.0x unmuted weight in clean annealing, got {ratio_anneal}"
        assert corp._anneal_source_weights[idx_s] == 0.0
        corp.close()
    print("[PASS] Stage 3 v4 SpecAugment clean/anneal gating + real-source 0.25x soft floor (1.0x anneal unmute)")


@requires_eval_isolator_v10
def test_stage3_v45_corpus_and_short_clip_guards() -> None:
    import io
    import json
    import tarfile
    import tempfile
    import wave
    import numpy as np
    from songyan_omni.eval_isolator import EvalIsolator
    from songyan_omni.train_utils import AcousticAugmenter, ShardedSpeechCorpus, atomic_save_checkpoint

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        real_dir = td_p / "real_shards"
        real_dir.mkdir()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.sin(np.linspace(0, 80, 12800)) * 5000).astype(np.int16).tobytes())
        wav_bytes = buf.getvalue()
        tar_p = real_dir / "s0.tar"
        with tarfile.open(tar_p, "w") as tf:
            for nm in ("w1.wav", "w2.wav", "big.wav"):
                info = tarfile.TarInfo(nm)
                info.size = len(wav_bytes)
                tf.addfile(info, io.BytesIO(wav_bytes))

        # Two tiny wild_csw sources (<200 clips) must pool into real:cmn:pooled_wild_csw,
        # and sharding across 12 workers MUST preserve pre-shard `n_full` weighting (no 4.44x inflation!).
        rows = [
            {"tar": "s0.tar", "member": "w1.wav", "text": "我在GitHub提交了一个PR代码", "lang": "cmn", "source": "src_a", "dur": 0.8},
            {"tar": "s0.tar", "member": "w2.wav", "text": "我们用Docker部署服务看看结果", "lang": "cmn", "source": "src_b", "dur": 0.8},
        ]
        for idx in range(250):
            rows.append(
                {"tar": "s0.tar", "member": "big.wav", "text": f"今天天气真好第{idx}条测试普通话", "lang": "cmn", "source": "src_large", "dur": 0.8}
            )
        (real_dir / "s0.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        iso = EvalIsolator.load(ROOT / "artifacts" / "v10" / "eval_isolator_v10.json")
        corp = ShardedSpeechCorpus(
            td_p,
            iso,
            small_source_max_epochs=2,
            pool_min_clips=200,
            small_anneal_decay=0.05,
        )
        assert "real:cmn:pooled_csw" in corp._source_keys
        sft_shares, ann_shares = corp.compute_bucket_shares()
        assert "csw" in sft_shares and "cmn" in sft_shares
        k_csw = "real:cmn:pooled_csw"
        k_large = [k for k in corp._source_keys if "src_large" in k][0]
        w_ratio_before = corp._source_weights[corp._source_keys.index(k_csw)] / corp._source_weights[corp._source_keys.index(k_large)]
        corp.shard_for_worker(0, 12, step_offset=7000)
        w_ratio_after = corp._source_weights[corp._source_keys.index(k_csw)] / corp._source_weights[corp._source_keys.index(k_large)]
        assert abs(w_ratio_before - w_ratio_after) < 1e-6, f"Worker sharding inflated tiny source ratio: {w_ratio_before} -> {w_ratio_after}"

        # Hitting max_draws must also decay annealing weight to small_anneal_decay=0.05x
        corp.source_meta[k_csw]["seen"] = corp.source_meta[k_csw]["max_draws"]
        corp._compute_source_weights()
        ann_ratio = corp._anneal_source_weights[corp._source_keys.index(k_csw)] / corp._anneal_source_weights[corp._source_keys.index(k_large)]
        expected_ann = w_ratio_before * 0.05
        assert abs(ann_ratio - expected_ann) < 1e-5, f"Expected 0.05x anneal decay ({expected_ann}), got {ann_ratio}"
        corp.close()

        # Short (<1.2s) real-speech augmentation protection: zero excessive WSOLA speedups or >0.15s pad
        aug = AcousticAugmenter(None, split="train")
        rng = np.random.default_rng(20261217)
        short_wav = (0.15 * np.sin(np.linspace(0, 120, int(0.45 * 16000)))).astype(np.float32)
        for _ in range(25):
            cln, nsy = aug.augment_speech_paired(short_wav, rng, aug_strength=1.0, max_sec=26.0)
            assert len(nsy) == len(cln)
            # Clean length cannot shrink below len(short_wav)/1.25 or grow past len(short_wav)/0.85 + 0.30s pad
            assert len(cln) >= int(len(short_wav) / 1.26) - 64
            assert len(cln) <= int(len(short_wav) / 0.84) + int(0.32 * 16000)

        # post_save_hook fires on atomic_save_checkpoint
        hooked: list[str] = []
        ckpt_p = td_p / "ckpt_test.pt"
        atomic_save_checkpoint(ckpt_p, {"step": 1}, drive_dir=None, tag="test", post_save_hook=lambda p: hooked.append(p.name))
        assert hooked == ["ckpt_test.pt"]
    print("[PASS] Stage 3 v4.5 pooling + pre-shard n_full weighting + 0.05x anneal cap + <1.2s protection + post_save_hook")


def test_phase0_short_clip_quiet_silence_and_per_sample_rpb() -> None:
    """Verify Phase 0 fixes: 0.35s audio hygiene, augment_speech <1.2s guard, quiet-only silence, per-sample RPB."""
    import numpy as np
    from songyan_omni.data_utils import check_audio_hygiene
    from songyan_omni.model import TwoTierFP32Router
    from songyan_omni.train_utils import AcousticAugmenter, router_prior_for_lang

    sr = 16000
    # 1. Real 0.45s backchannel clips ("嗯"/"对"/"是的") must pass default check_audio_hygiene (min_dur=0.35s)
    short_wav = (0.15 * np.sin(np.linspace(0, 120, int(0.45 * sr)))).astype(np.float32)
    ok, reason, _ = check_audio_hygiene(short_wav)
    assert ok, f"0.45s real utterance should pass check_audio_hygiene, got {reason}"
    too_short = (0.15 * np.sin(np.linspace(0, 40, int(0.20 * sr)))).astype(np.float32)
    ok2, reason2, _ = check_audio_hygiene(too_short)
    assert (not ok2) and reason2 == "too_short"

    # 2. augment_speech must never apply 1.65-2.05x speedup to <1.2s clips
    aug = AcousticAugmenter(None, split="train")
    rng = np.random.default_rng(20261219)
    for _ in range(40):
        out_w = aug.augment_speech(short_wav, rng, aug_strength=1.0, max_sec=26.0)
        assert len(out_w) >= int(len(short_wav) / 1.26) - 64, f"Short clip over-sped: {len(out_w)} < {len(short_wav)/1.26}"

    # 3. generate_silence_negative(loud_prob=0.0) stays strictly in quiet regime (<= -24 dBFS RMS)
    for _ in range(30):
        sil = aug.generate_silence_negative(rng, loud_prob=0.0)
        rms = float(np.sqrt(np.mean(sil * sil) + 1e-12))
        assert rms <= 10.0 ** (-23.0 / 20.0), f"Quiet silence negative exceeded -23 dBFS: rms={rms:.4f}"

    # 4. Per-sample TwoTierFP32Router prior_bias matches exact single-item eval forward
    router = TwoTierFP32Router(d_model=32, pack_names=("cmn", "en", "yue"))
    h = torch.randn(3, 5, 32)
    langs = ["cmn", "en", "yue"]
    rpbs = [router_prior_for_lang(lg) for lg in langs]
    _, probs_batched, logits_batched = router(h, prior_bias=rpbs)
    for b, lg in enumerate(langs):
        _, p_single, l_single = router(h[b : b + 1], prior_bias=router_prior_for_lang(lg))
        assert torch.allclose(logits_batched[b : b + 1], l_single, atol=1e-6)
        assert torch.allclose(probs_batched[b : b + 1], p_single, atol=1e-6)
    print("[PASS] Phase 0: 0.35s hygiene + augment_speech <1.2s guard + quiet-only silence + per-sample RPB parity")


def test_phase1_itn_unifier_dual_teacher_and_basalt_s2w() -> None:
    """Verify Phase 1 deterministic ITN unifier, Qwen3-ASR ban, tar+jsonl cleaning, and Basalt S2W guardrails."""
    import importlib.util
    import io
    import json
    import tarfile
    import tempfile
    import numpy as np
    from songyan_omni.data_utils import (
        encode_flac_16k,
        filter_teacher_agreement,
        unify_asr_transcript_format,
    )

    # 1. Deterministic cross-teacher ITN / punctuation unification
    assert unify_asr_transcript_format("<Speaker1>: 你 好, 这 个 A P P 卖 3.14 元, 下午 3 : 30 开始!", "cmn") == "你好，这个 APP 卖 3.14 元，下午 3:30 开始！"
    assert unify_asr_transcript_format("三 D 打印, 3 D 模型, 50 % 概率", "cmn") == "三 D 打印，3D 模型，50% 概率"
    assert unify_asr_transcript_format("佢 喺 屋企 寫緊 代碼, 唔係 講笑!", "yue") == "佢喺屋企寫緊代碼，唔係講笑！"
    assert unify_asr_transcript_format("i ' m sure we don ' t need 50 % at 3 : 30 , right ?", "en") == "I'm sure we don't need 50% at 3:30, right?"

    # 2. Agreement filter (accept / MER reject / loop reject / Yue-leak reject)
    ok, reason, uni, mer = filter_teacher_agreement("帮我 review 一下这个 A P P", "帮我review一下这个APP。", "csw")
    assert ok and reason == "ok" and "APP" in uni and mer == 0.0
    ok_bad, reason_bad, _, _ = filter_teacher_agreement("今天天气很好", "完全不相关的胡言乱语", "cmn", max_mer=0.25)
    assert (not ok_bad) and reason_bad.startswith("mer_gt_")
    ok_leak, reason_leak, _, _ = filter_teacher_agreement("佢喺屋企", "佢喺屋企", "cmn")
    assert (not ok_leak) and reason_leak == "yue_leak_in_cmn"

    # 3. Load Phase 1 script and verify Qwen3-ASR teacher ban + end-to-end shard cleaning + Basalt S2W guardrail
    spec = importlib.util.spec_from_file_location("clean_and_distill_phase1", ROOT / "scripts" / "clean_and_distill_phase1.py")
    assert spec is not None and spec.loader is not None
    p1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p1)

    for banned in ("Qwen/Qwen3-ASR-1.7B", "qwen3-asr-0.6b", "qwen_asr_custom"):
        try:
            p1.assert_allowed_teacher_model(banned)
            raise AssertionError(f"Expected ValueError for banned teacher {banned}")
        except ValueError:
            pass
    p1.assert_allowed_teacher_model("FireRedTeam/FireRedASR2-AED")
    p1.assert_allowed_teacher_model("nvidia/canary-qwen-2.5b")

    with tempfile.TemporaryDirectory(prefix="p1_clean_") as td:
        td_p = Path(td)
        in_dir = td_p / "in"
        out_dir = td_p / "out"
        in_dir.mkdir()
        sr = 16000
        w_short = (0.15 * np.sin(np.linspace(0, 120, int(0.45 * sr)))).astype(np.float32)
        env = np.concatenate([np.full(int(0.3 * sr), 0.01, dtype=np.float32), np.full(int(1.2 * sr), 0.25, dtype=np.float32)])
        w_med = (env * np.sin(np.linspace(0, 600, len(env)))).astype(np.float32)
        b_short = encode_flac_16k(w_short)
        b_med = encode_flac_16k(w_med)

        rows = [
            {"member": "u1.flac", "text": "是的", "lang": "cmn", "duration": 0.45, "source": "aishell1"},
            {"member": "u2.flac", "text": "帮我 review 这个 A P P", "lang": "csw", "duration": 1.50, "source": "emilia_yodas"},
            {"member": "u3.flac", "text": "坏掉的标签", "lang": "cmn", "duration": 1.50, "source": "emilia_yodas"},
            {"member": "u4.flac", "text": "blocked nc", "lang": "cmn", "duration": 1.50, "source": "WenetSpeech-Formal"},
        ]
        with tarfile.open(in_dir / "shard0.tar", "w") as tf:
            for nm, raw in (("u1.flac", b_short), ("u2.flac", b_med), ("u3.flac", b_med), ("u4.flac", b_med)):
                ti = tarfile.TarInfo(name=nm)
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
        (in_dir / "shard0.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        # Mock FireRedASR2 returning exact match on u1 (short 0.45s) & u2 (CSW), mismatch on u3
        mock_preds = ["是的。", "帮我 review 这个 APP。", "完全不一样的胡说八道"]
        idx_box = [0]

        def _mock_tr(wavs):
            out = mock_preds[idx_box[0] : idx_box[0] + len(wavs)]
            idx_box[0] += len(wavs)
            return out

        from songyan_omni.eval_isolator import EvalIsolator

        iso = EvalIsolator()
        iso.add_sample("绝不允许泄露的评测句子测试文本", audio_id="eval_leak_1")
        summary = p1.clean_speech_shards(
            in_dir=in_dir,
            out_dir=out_dir,
            shard_glob="*.jsonl",
            target_langs={"cmn", "csw"},
            transcribe_fn=_mock_tr,
            teacher_name="FireRedTeam/FireRedASR2-AED",
            max_mer=0.25,
            batch_size=8,
            reencode_opus=False,
            isolator=iso,
        )
        assert summary["stats"]["kept_teacher_agree"] == 2
        assert summary["stats"]["drop_blacklisted_source"] == 1
        assert summary["audit_samples_count"] == 2
        assert (out_dir / "audit_samples_50.jsonl").is_file()

        # 4. Basalt S2W minimal-edit guardrail
        ok_s2w, _ = p1.validate_s2w_rewrite("呃那个，我想订周三，不对，周四下午三点半的票", "我想订周四下午3:30的票。", "cmn")
        assert ok_s2w
        bad_s2w, r_bad = p1.validate_s2w_rewrite("今天去吃饭", "今天去北京一家非常著名的五星级米其林餐厅吃大餐。", "cmn")
        assert (not bad_s2w) and ("balloon" in r_bad or "insert" in r_bad)
        bad_meta, r_meta = p1.validate_s2w_rewrite("今天去吃饭", "好的，改写如下：今天去吃饭。", "cmn")
        assert (not bad_meta) and r_meta == "meta_chatter"

        s2w_in = td_p / "s2w_in.jsonl"
        s2w_out = td_p / "s2w_out.jsonl"
        s2w_in.write_text(
            json.dumps({"text": "呃那个明天下午 3 : 30 开会", "lang": "cmn"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        s2w_sum = p1.run_basalt_s2w_distill(
            in_jsonl=s2w_in,
            out_jsonl=s2w_out,
            base_url="http://127.0.0.1:8080/v1",
            call_fn=lambda _sys, _usr: "明天下午3:30开会。",
        )
        assert s2w_sum["kept"] == 1
    print("[PASS] Phase 1: ITN unifier + Qwen3-ASR teacher ban + shard cleaner + audit dump + Basalt S2W guardrails")


def test_e2e_unified_moe_differential_lr() -> None:
    """Verify PartitionedMuonAdamW differential lr_mult_fn across Muon and AdamW param groups."""
    from songyan_omni.model import SongyanOmniV10
    from songyan_omni.optim import PartitionedMuonAdamW

    cfg = _tiny_cfg(packs=("cmn", "en"))
    m = SongyanOmniV10(cfg)
    m.enable_speech_adapter()
    for p in m.parameters():
        p.requires_grad = True

    opt = PartitionedMuonAdamW(
        m,
        muon_lr=4e-4,
        adamw_lr=2e-4,
        weight_decay=0.01,
        lr_mult_fn=lambda n: 1.0 if ("speech_adapter" in n or "speech_ffn" in n) else 0.15,
    )
    assert opt.muon is not None and opt.adamw is not None
    muon_mults = sorted({round(float(g["lr_mult"]), 4) for g in opt.muon.param_groups})
    assert muon_mults == [0.15, 1.0], f"Expected differential Muon lr_mults [0.15, 1.0], got {muon_mults}"
    opt.set_lr_scale(0.5, 4e-4, 2e-4)
    muon_lrs = sorted({round(float(g["lr"]), 8) for g in opt.muon.param_groups})
    assert muon_lrs == [round(4e-4 * 0.15 * 0.5, 8), round(4e-4 * 1.0 * 0.5, 8)], f"Unexpected scaled LRs: {muon_lrs}"
    print("[PASS] E2E Unified MoE: differential lr_mult_fn verified on Muon + AdamW param groups")


@requires_tokenizer_v10
def test_qwen3_24k_teacher_and_mobile_unified_moe() -> None:
    """Verify 24k vocab surgery, Qwen3-ASR LLM ban, greedy KV decode, and Mobile M/S UnifiedMoE presets."""
    from songyan_omni.qwen3_unified_teacher import SongyanQwen3UnifiedTeacher, build_24k_embedding_from_qwen3
    from songyan_omni.unified_moe import SongyanUnifiedMoE, UNIFIED_MOE_PRESETS

    tok = SongyanUnifiedTokenizer.load(ROOT / "artifacts" / "v10" / "tokenizer_v10.json")

    # 1. Hard ban on Qwen3-ASR as LLM backbone
    try:
        SongyanQwen3UnifiedTeacher.from_pretrained_text_base("Qwen/Qwen3-ASR-1.7B", tok, smoke=True)
        raise AssertionError("Expected ValueError for forbidden Qwen3-ASR backbone")
    except ValueError:
        pass

    # 2. Vocab surgery exact 1-to-1 + subword-avg mapping check
    class _FakeQwenTok:
        bos_token_id = 1
        eos_token_id = 2

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 40) for c in s[:3]]

    src_emb = torch.randn(64, 32)
    mapped, stats = build_24k_embedding_from_qwen3(src_emb, _FakeQwenTok(), tok)
    assert mapped.shape == (VOCAB_SIZE, 32)
    assert stats["exact_1to1"] > 10000 and stats["subword_avg"] > 1000

    # 3. Smoke Teacher forward + KV-cached greedy ASR decode
    teacher, _ = SongyanQwen3UnifiedTeacher.from_pretrained_text_base("Qwen/Qwen3-1.7B-Base", tok, audio_in_dim=32, audio_fusion_layers=(0, 1), smoke=True)
    taps = [torch.randn(1, 6, 32), torch.randn(1, 6, 32)]
    a_emb, ctc = teacher.audio_frontend(taps, teacher.embed_tokens.weight, compute_aux_ctc=True)
    assert a_emb.shape == (1, 6, 128) and ctc is not None and ctc.shape == (1, 12, VOCAB_SIZE)
    gen_ids = teacher.generate_asr_greedy(a_emb, [BOS_ID], max_new_tokens=4, amp_dtype=torch.float32)
    assert len(gen_ids) <= 4

    # 4. Mobile M & S SongyanUnifiedMoE parameter budget verification
    for name, cfg in (("M", UNIFIED_MOE_PRESETS["M"]), ("S", UNIFIED_MOE_PRESETS["S"])):
        m = SongyanUnifiedMoE(cfg)
        br = m.parameter_breakdown()
        assert br["active_M"] < br["total_M"]
        print(f"  [UnifiedMoE-{name}] total={br['total_M']}M active={br['active_M']}M")
    print("[PASS] 24k Qwen3 Teacher vocab surgery + Qwen3-ASR ban + KV decode + Mobile M/S UnifiedMoE")


def test_step3_ratio_gated_kl_and_loss_only_router_prior() -> None:
    """Verify Ratio-Gated KL preserves open-context dark knowledge while attenuating Teacher blind spots,
    and verify loss-only router_group_targets leaves inference logits 100% identical."""
    from songyan_omni.unified_moe import SongyanUnifiedMoE, UnifiedMoEConfig, compute_ratio_gated_distill_loss

    # 1. Ratio-Gated KL: open high-entropy context vs confident-wrong Teacher blind spot (new slang/hotword)
    V = 64
    s_logits = torch.zeros(1, 2, V, requires_grad=True)
    t_logits = torch.zeros(1, 2, V)
    # Token 0 (open context): top-1 has logit 1.0, gold (idx 5) has logit 0.8 -> ratio ~ exp(-0.2) = 0.82
    t_logits[0, 0, 3] = 1.0
    t_logits[0, 0, 5] = 0.8
    # Token 1 (hotword/meme blind spot): Teacher confidently predicts wrong token 7 (logit 8.0), gold (idx 9) is 0.0 -> ratio -> floor 0.10
    t_logits[0, 1, 7] = 8.0
    t_logits[0, 1, 9] = 0.0

    _, _, _, r_open = compute_ratio_gated_distill_loss(
        s_logits[:, 0:1], t_logits[:, 0:1], torch.tensor([[5]]), kl_min_ratio=0.10
    )
    _, _, _, r_blind = compute_ratio_gated_distill_loss(
        s_logits[:, 1:2], t_logits[:, 1:2], torch.tensor([[9]]), kl_min_ratio=0.10
    )
    assert float(r_open.item()) > 0.75, f"Open high-entropy context should preserve KL, got ratio={r_open.item()}"
    assert abs(float(r_blind.item()) - 0.10) < 1e-4, f"Teacher blind spot should hit floor 0.10, got ratio={r_blind.item()}"

    tot_loss, _, _, _ = compute_ratio_gated_distill_loss(s_logits, t_logits, torch.tensor([[5, 9]]))
    tot_loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    # 2. Loss-only annealed router prior: exact forward parity when router_group_targets=None vs provided
    cfg = UnifiedMoEConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
        shared_ffn_dim=64, expert_ffn_dim=32, n_routed_experts=8, top_k=2,
        audio_in_dim=32, audio_fusion_layers=(0, 1),
    )
    m = SongyanUnifiedMoE(cfg)
    m.eval()
    x_ids = torch.randint(32, 1000, (2, 6))
    g_tgt = torch.tensor([[0, 0, 1, -1, 2, 3], [1, 1, -1, 2, 3, -1]], dtype=torch.long)
    out_inf = m(input_ids=x_ids, router_group_targets=None)
    out_sup = m(input_ids=x_ids, router_group_targets=g_tgt)
    assert torch.allclose(out_inf["logits"], out_sup["logits"], atol=1e-6), "Router prior must NOT alter forward logits!"
    assert float(out_inf["router_prior_loss"].item()) == 0.0
    assert float(out_sup["router_prior_loss"].item()) > 0.0 and torch.isfinite(out_sup["router_prior_loss"])
    print("[PASS] Step 3 Distill: Ratio-Gated KL (open-context vs hotword blind-spot) + loss-only router prior")


if __name__ == "__main__":
    tok_p = ROOT / "artifacts" / "v10" / "tokenizer_v10.json"
    if tok_p.is_file():
        tok = SongyanUnifiedTokenizer.load(tok_p)
        assert tok.vocab_size == VOCAB_SIZE
        print(f"[PASS] Loaded locked tokenizer_v10.json (V={tok.vocab_size})")
    test_zero_nc_blacklist_and_asr_hygiene()
    test_stage3_v4_specaug_gating_and_soft_source_cap()
    test_stage3_v45_corpus_and_short_clip_guards()
    test_phase0_short_clip_quiet_silence_and_per_sample_rpb()
    test_phase1_itn_unifier_dual_teacher_and_basalt_s2w()
    test_e2e_unified_moe_differential_lr()
    test_qwen3_24k_teacher_and_mobile_unified_moe()
    test_step3_ratio_gated_kl_and_loss_only_router_prior()
    test_sinkhorn_mhc_doubly_stochastic_and_single_kv()
    test_engram_zero_init_and_phonetic_isolation()
    test_boundary_conv1d_audio_reset()
    test_quest_hadamard_trust_gradient_qat()
    test_zero_forgetting_pack_expansion_and_speech_isolation()
    test_audio_multilayer_fusion_and_25hz_aux_ctc()
    test_muon_adamw_partition_and_global_balance()
    test_incremental_kv_conv_engram_parity()
    test_top1_router_ce_gradient_and_lm_head_bias_zloss()
    test_preset_footprints()
    print("\nALL STAGE -1 ARCHITECTURE UNIT TESTS PASSED!")
