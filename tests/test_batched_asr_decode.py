"""Unit tests for shared batched ASR decoding across Stage 3 and Stage 4."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from run_v10_stage3_speech_align import greedy_decode_batch, greedy_decode_utterance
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
    """Minimal stub emitting peaked logits per step for deterministic sampling tests."""

    def __init__(self, sequences: list[list[int]], vocab_size: int = 32, d_model: int = 8) -> None:
        self.cfg = SimpleNamespace(d_model=d_model, max_seq_len=32)
        self.sequences = sequences
        self.vocab_size = vocab_size
        self.step = 0

    def embed_tokens_for_asr(self, token_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*token_ids.shape, self.cfg.d_model), dtype=torch.float32, device=token_ids.device)

    def __call__(self, **kwargs):
        x = kwargs["inputs_embeds"] if "inputs_embeds" in kwargs else kwargs["input_ids"]
        if "inputs_embeds" in kwargs:
            self.step = 0
        logits = torch.full((x.size(0), x.size(1), self.vocab_size), -40.0, dtype=torch.float32, device=x.device)
        for i, seq in enumerate(self.sequences):
            tok = seq[self.step] if self.step < len(seq) else EOS_ID
            logits[i, -1, tok] = 40.0
        self.step += 1
        return {"logits": logits, "kv_caches": None, "conv_states": None, "engram_prev_ids": None}


def test_greedy_decode_batch_matches_utterance_across_prompt_lengths() -> None:
    model = _tiny_v10_model(max_seq_len=64)
    d_model = model.cfg.d_model

    torch.manual_seed(7)
    ae_list = [
        torch.randn(5, d_model),
        torch.randn(9, d_model),
        torch.randn(3, d_model),
    ]
    prefix_list = [
        [BOS_ID, AUDIO_START_ID],
        [BOS_ID, 300, AUDIO_START_ID],
        [BOS_ID, AUDIO_START_ID],
    ]
    max_new_list = [6, 8, 4]

    batch_out = greedy_decode_batch(model, ae_list, prefix_list, max_new_list)
    expected = [
        greedy_decode_utterance(
            model,
            ae.unsqueeze(0),
            torch.tensor([pref], dtype=torch.long),
            max_new_tokens=mnew,
        )
        for ae, pref, mnew in zip(ae_list, prefix_list, max_new_list)
    ]
    assert batch_out == expected


def test_sample_rollouts_opd_batch_reports_reached_eos_vs_budget() -> None:
    stub = _ScriptedDecodeModel([[10, 11, EOS_ID, 12], [20, 21, 22, 23]])
    ae_list = [torch.zeros(3, 8), torch.zeros(5, 8)]
    prefix_list = [[BOS_ID, AUDIO_START_ID], [BOS_ID, 15, AUDIO_START_ID]]

    torch.manual_seed(0)
    out = sample_rollouts_opd_batch(
        stub,
        ae_list,
        prefix_list,
        max_new_tokens=4,
        temperature=0.5,
        top_p=0.95,
    )
    assert out == [
        ([10, 11], True),
        ([20, 21, 22, 23], False),
    ]
