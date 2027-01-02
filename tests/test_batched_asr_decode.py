"""Unit tests for shared batched ASR decoding across Stage 3 and Stage 4."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from run_v10_stage3_speech_align import (
    _batched_asr_decode,
    greedy_decode_batch,
    greedy_decode_utterance,
)
from run_v10_stage4_bdistill import sample_rollouts_opd_batch
from songyan_omni.config import SongyanOmniConfig
from songyan_omni.model import SongyanOmniV10
from songyan_omni.tokenizer import AUDIO_START_ID, BOS_ID, EOS_ID


def _tiny_v10_model(max_seq_len: int = 64) -> SongyanOmniV10:
    torch.manual_seed(123)
    cfg = SongyanOmniConfig(
        tier="test_tiny_decode",
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        shared_ffn_dim=32,
        mhc_streams=2,
        pack_names=("cmn", "en"),
        pack_ffn_dim=32,
        engram_layers=(1,),
        engram_num_buckets=64,
        engram_dim=16,
        engram_num_heads=2,
        max_seq_len=max_seq_len,
        audio_encoder_dim=32,
        audio_fusion_layers=(1, 2),
        audio_projector_ffn_dim=32,
        speech_pack_ffn_dim=32,
    )
    model = SongyanOmniV10(cfg)
    model.eval()
    return model


class _ScriptedDecodeModel:
    """Deterministic stub model that emits scripted per-batch logits for edge-case testing."""

    def __init__(
        self,
        sequences: list[list[int]],
        *,
        vocab_size: int = 32,
        d_model: int = 8,
        max_seq_len: int = 32,
        logit_peak: float = 20.0,
    ) -> None:
        self.cfg = SimpleNamespace(d_model=d_model, max_seq_len=max_seq_len)
        self.sequences = sequences
        self.vocab_size = vocab_size
        self.logit_peak = logit_peak
        self.step = 0
        self.prefill_calls = 0
        self.step_calls = 0

    def embed_tokens_for_asr(self, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*token_ids.shape, self.cfg.d_model), dtype=torch.float32, device=token_ids.device)

    def _emit_logits(self, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
        logits = torch.full((batch_size, seq_len, self.vocab_size), -self.logit_peak, dtype=torch.float32, device=device)
        for i in range(batch_size):
            seq = self.sequences[i]
            tok = seq[self.step] if self.step < len(seq) else EOS_ID
            logits[i, -1, tok] = self.logit_peak
        self.step += 1
        return logits

    def __call__(self, **kwargs):
        if "inputs_embeds" in kwargs:
            self.prefill_calls += 1
            self.step = 0
            x = kwargs["inputs_embeds"]
            batch_size, seq_len = x.size(0), x.size(1)
            device = x.device
        else:
            self.step_calls += 1
            x = kwargs["input_ids"]
            batch_size, seq_len = x.size(0), x.size(1)
            device = x.device
        return {
            "logits": self._emit_logits(batch_size, seq_len, device),
            "kv_caches": None,
            "conv_states": None,
            "engram_prev_ids": None,
        }


def test_greedy_decode_batch_empty_single_and_multi_parity() -> None:
    model = _tiny_v10_model(max_seq_len=64)
    d_model = model.cfg.d_model

    # B == 0
    assert greedy_decode_batch(model, [], [], []) == []

    torch.manual_seed(7)
    ae_list = [
        torch.randn(5, d_model),
        torch.randn(1, 9, d_model),  # 3D [1, T_a, D] input should be handled identically
        torch.randn(3, d_model),
    ]
    prefix_list = [
        [BOS_ID, AUDIO_START_ID],
        [BOS_ID, 300, AUDIO_START_ID],
        [BOS_ID, AUDIO_START_ID],
    ]
    max_new_list = [6, 8, 4]

    # B == 1 delegates to greedy_decode_utterance
    single_batch = greedy_decode_batch(model, [ae_list[0]], [prefix_list[0]], [max_new_list[0]])
    single_ref = greedy_decode_utterance(
        model,
        ae_list[0].unsqueeze(0),
        torch.tensor([prefix_list[0]], dtype=torch.long),
        max_new_tokens=max_new_list[0],
    )
    assert single_batch == [single_ref]

    # B > 1 must match per-utterance greedy decode across variable lengths and budgets
    multi_batch = greedy_decode_batch(model, ae_list, prefix_list, max_new_list)
    expected = []
    for ae, pref, mnew in zip(ae_list, prefix_list, max_new_list):
        ae_3d = ae.unsqueeze(0) if ae.ndim == 2 else ae
        expected.append(
            greedy_decode_utterance(
                model,
                ae_3d,
                torch.tensor([pref], dtype=torch.long),
                max_new_tokens=mnew,
            )
        )
    assert multi_batch == expected


def test_sample_rollouts_opd_batch_empty_single_and_multi_sampling() -> None:
    model = _tiny_v10_model(max_seq_len=64)
    d_model = model.cfg.d_model

    # B == 0
    assert sample_rollouts_opd_batch(model, [], []) == []

    torch.manual_seed(19)
    ae0 = torch.randn(4, d_model)
    ae1 = torch.randn(7, d_model)
    pref0 = [BOS_ID, AUDIO_START_ID]
    pref1 = [BOS_ID, 310, AUDIO_START_ID]

    # B == 1 must still perform stochastic top-p sampling (no greedy fast path)
    draws_b1: set[tuple[int, ...]] = set()
    for seed in range(8):
        torch.manual_seed(100 + seed)
        out = sample_rollouts_opd_batch(
            model,
            [ae0],
            [pref0],
            max_new_tokens=6,
            temperature=1.2,
            top_p=0.95,
            loop_guard=False,
        )
        assert len(out) == 1
        toks, reached_eos = out[0]
        assert isinstance(toks, list)
        assert isinstance(reached_eos, bool)
        assert len(toks) <= 6
        assert EOS_ID not in toks
        draws_b1.add(tuple(toks))
    assert len(draws_b1) > 1, "B == 1 in sample_rollouts_opd_batch should sample stochastically, not run greedy"

    # B > 1 returns one (tokens, reached_eos) tuple per item
    torch.manual_seed(42)
    out_multi = sample_rollouts_opd_batch(
        model,
        [ae0, ae1],
        [pref0, pref1],
        max_new_tokens=5,
        temperature=0.8,
        top_p=0.95,
    )
    assert len(out_multi) == 2
    for toks, reached_eos in out_multi:
        assert isinstance(toks, list)
        assert isinstance(reached_eos, bool)
        assert len(toks) <= 5
        assert EOS_ID not in toks


def test_reached_eos_flags_and_loop_guard() -> None:
    # Item 0 hits EOS after 2 tokens -> reached_eos=True
    # Item 1 hits max_new_tokens=5 without EOS -> reached_eos=False
    # Item 2 repeats token 9 four times -> trimmed to [9] by loop_guard, reached_eos=False
    sequences = [
        [10, 11, EOS_ID, 12, 13],
        [20, 21, 22, 23, 24],
        [9, 9, 9, 9, 9],
    ]
    ae_list = [torch.zeros(3, 8) for _ in range(3)]
    prefix_list = [[BOS_ID, AUDIO_START_ID] for _ in range(3)]

    stub_guarded = _ScriptedDecodeModel(sequences)
    res_guarded = _batched_asr_decode(
        stub_guarded,
        ae_list,
        prefix_list,
        [5, 5, 5],
        min_seq_budget=0,
        do_sample=False,
        loop_guard=True,
    )
    assert res_guarded == [
        ([10, 11], True),
        ([20, 21, 22, 23, 24], False),
        ([9], False),
    ]

    # With loop_guard=False, item 2 keeps all 5 repeated tokens
    stub_unguarded = _ScriptedDecodeModel(sequences)
    res_unguarded = _batched_asr_decode(
        stub_unguarded,
        ae_list,
        prefix_list,
        [5, 5, 5],
        min_seq_budget=0,
        do_sample=False,
        loop_guard=False,
    )
    assert res_unguarded == [
        ([10, 11], True),
        ([20, 21, 22, 23, 24], False),
        ([9, 9, 9, 9, 9], False),
    ]

    # Verify sample_rollouts_opd_batch also preserves reached_eos & loop_guard with sharp logits
    torch.manual_seed(0)
    stub_sampled = _ScriptedDecodeModel(sequences, logit_peak=40.0)
    res_sampled = sample_rollouts_opd_batch(
        stub_sampled,
        ae_list,
        prefix_list,
        max_new_tokens=5,
        temperature=0.5,
        top_p=0.95,
        loop_guard=True,
    )
    assert res_sampled == [
        ([10, 11], True),
        ([20, 21, 22, 23, 24], False),
        ([9], False),
    ]


def test_min_seq_budget_clamp_floors_stage3_vs_stage4() -> None:
    # max_seq_len=10, P_len=2 => max_aud=6. With T_a=6, max_seq_len - P_len - T_a - 2 == 0.
    # Stage 3 greedy_decode_batch uses min_seq_budget=0 -> emits 0 tokens.
    # Stage 4 sample_rollouts_opd_batch uses min_seq_budget=1 -> still emits 1 token.
    sequences = [[14, 15, 16], [17, 18, 19]]
    ae_list = [torch.zeros(6, 8), torch.zeros(8, 8)]
    prefix_list = [[BOS_ID, AUDIO_START_ID], [BOS_ID, AUDIO_START_ID]]

    stub_stage3 = _ScriptedDecodeModel(sequences, max_seq_len=10)
    greedy_out = greedy_decode_batch(stub_stage3, ae_list, prefix_list, [4, 4])
    assert greedy_out == [[], []]
    assert stub_stage3.step_calls == 0

    torch.manual_seed(0)
    stub_stage4 = _ScriptedDecodeModel(sequences, max_seq_len=10, logit_peak=40.0)
    opd_out = sample_rollouts_opd_batch(
        stub_stage4,
        ae_list,
        prefix_list,
        max_new_tokens=4,
        temperature=0.5,
        top_p=0.95,
    )
    assert opd_out == [([14], False), ([17], False)]
    assert stub_stage4.step_calls == 0
