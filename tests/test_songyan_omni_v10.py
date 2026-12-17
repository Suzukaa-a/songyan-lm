"""Exhaustive Stage -1 unit tests for SongyanOmni v10 architecture & invariants."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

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


if __name__ == "__main__":
    tok_p = ROOT / "artifacts" / "v10" / "tokenizer_v10.json"
    if tok_p.is_file():
        tok = SongyanUnifiedTokenizer.load(tok_p)
        assert tok.vocab_size == VOCAB_SIZE
        print(f"[PASS] Loaded locked tokenizer_v10.json (V={tok.vocab_size})")
    test_zero_nc_blacklist_and_asr_hygiene()
    test_stage3_v4_specaug_gating_and_soft_source_cap()
    test_stage3_v45_corpus_and_short_clip_guards()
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
