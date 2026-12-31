"""24k-Vocab Unified Typing + ASR Teacher built on a strong pretrained text backbone (Qwen3-1.7B-Base).

Why this exists:
  - Frozen-.sybase patching hit a hard ~18.9% Clean Golden Eval ceiling (vs Qwen3-ASR-0.6B 11.08%).
  - From-scratch 2B-token LM pretraining lacks 36T-token English/proper-noun world knowledge.
  - Surgically pruning a strong Apache-2.0 text backbone (`Qwen/Qwen3-1.7B-Base`, ZERO Qwen3-ASR LLM)
    to Songyan's locked `V = 24,576` tokenizer (preserving 1-to-1 CJK/EN embeddings and subword-averaging
    the rest) + training all 28 layers end-to-end on dual-teacher-cleaned 1,000h speech + typing/pinyin
    gives a single same-vocab (`V = 24,576`) Teacher for soft-logit KL distillation into mobile
    `SongyanUnifiedMoE` `M` (Android) and `S` (iOS KeyboardExtension <= 64 MB dirty footprint).
"""

from __future__ import annotations

import math
from typing import Any
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from songyan_omni.tokenizer import (
    AUDIO_END_ID, BOS_ID, BYTE_OFFSET, EOS_ID, PHONETIC_START, VOCAB_SIZE,
    SongyanUnifiedTokenizer, _gpt2_unicode_to_bytes,
)
from songyan_omni.unified_moe import RMSNorm


class TeacherAudioFrontEnd(nn.Module):
    """4-tap multi-layer RMSNorm fusion + SwiGLU projector (1024 -> d_llm) + 25Hz 2x Aux-CTC."""

    def __init__(
        self,
        audio_in_dim: int = 1024,
        d_llm: int = 2048,
        audio_fusion_layers: tuple[int, ...] = (5, 11, 17, 23),
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.audio_fusion_layers = tuple(audio_fusion_layers)
        n_taps = len(self.audio_fusion_layers)
        self.tap_norms = nn.ModuleList([RMSNorm(audio_in_dim, rms_norm_eps) for _ in range(n_taps)])
        init_w = torch.zeros(n_taps, dtype=torch.float32)
        init_w[-1] = 2.0
        self.tap_logits = nn.Parameter(init_w)
        self.proj_in = nn.Linear(audio_in_dim, d_llm * 2, bias=False)
        self.proj_out = nn.Linear(d_llm, d_llm, bias=False)
        self.out_norm = RMSNorm(d_llm, rms_norm_eps)
        # 25 Hz 2x subpixel Aux-CTC head (shares tied 24k embed_tokens for logits)
        self.ctc_up = nn.Linear(d_llm, d_llm * 2, bias=False)
        self.ctc_norm = RMSNorm(d_llm, rms_norm_eps)

    def forward(
        self,
        taps: Sequence[torch.Tensor],
        embed_weight: torch.Tensor,
        *,
        compute_aux_ctc: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        w = F.softmax(self.tap_logits.float(), dim=0)
        fused = sum(w[i].type_as(taps[i]) * self.tap_norms[i](taps[i]) for i in range(len(taps)))
        g, u = self.proj_in(fused).chunk(2, dim=-1)
        emb = self.out_norm(self.proj_out(F.silu(g) * u))
        ctc_logits = None
        if compute_aux_ctc:
            B, T, D = emb.shape
            up = self.ctc_up(emb).view(B, T * 2, D)
            ctc_logits = F.linear(self.ctc_norm(up).type_as(embed_weight), embed_weight)
        return emb, ctc_logits


@torch.no_grad()
def build_24k_embedding_from_qwen3(
    qwen_embed_weight: torch.Tensor,
    qwen_tokenizer: Any,
    songyan_tok: SongyanUnifiedTokenizer,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Surgically map Qwen3's 151k embedding table into Songyan's locked V=24,576 vocab.

    - Exact 1-to-1 token match: copies Qwen3 embedding verbatim.
    - Multi-token match (e.g. pinyin / rare CJK): initializes to mean of constituent Qwen3 subwords.
    - Special/control/reserved slots: initializes to global mean + tiny 0.01 noise.
    """
    src_w = qwen_embed_weight.detach().float().cpu()
    q_vocab = qwen_tokenizer.get_vocab() if hasattr(qwen_tokenizer, "get_vocab") else {}
    byte_chars = {b: c for c, b in _gpt2_unicode_to_bytes().items()}
    syllables = {i: s for table in (songyan_tok.pinyin_to_id, songyan_tok.jyutping_to_id,
                                    songyan_tok.romaji_to_id) for s, i in table.items()}
    d = src_w.size(1)
    mean_vec = src_w.mean(dim=0)
    rng = torch.Generator().manual_seed(20261220)
    out = mean_vec.unsqueeze(0).repeat(VOCAB_SIZE, 1) + 0.01 * torch.randn((VOCAB_SIZE, d), generator=rng)

    stats = {"exact_1to1": 0, "subword_avg": 0, "fallback_mean": 0}
    bos_q = getattr(qwen_tokenizer, "bos_token_id", None) or getattr(qwen_tokenizer, "eos_token_id", None)
    eos_q = getattr(qwen_tokenizer, "eos_token_id", None)

    for tid in range(VOCAB_SIZE):
        if tid == BOS_ID and bos_q is not None and 0 <= int(bos_q) < src_w.size(0):
            out[tid] = src_w[int(bos_q)]
            stats["exact_1to1"] += 1
            continue
        if tid == EOS_ID and eos_q is not None and 0 <= int(eos_q) < src_w.size(0):
            out[tid] = src_w[int(eos_q)]
            stats["exact_1to1"] += 1
            continue
        if BYTE_OFFSET <= tid < PHONETIC_START:
            # Byte-level BPE has tokens for invalid UTF-8 fragments. Decoding a single
            # fragment to U+FFFD would initialize dozens of distinct rows identically.
            raw = songyan_tok.id_to_bytes[tid]
            token = "".join(byte_chars[b] for b in raw)
            direct = q_vocab.get(token)
            if direct is not None and direct < src_w.size(0):
                out[tid] = src_w[direct]
                stats["exact_1to1"] += 1
                continue
            piece = raw.decode("utf-8", errors="ignore")
        else:
            piece = syllables.get(tid)
        if not piece or piece.startswith("<unused_"):
            stats["fallback_mean"] += 1
            continue
        q_ids = qwen_tokenizer.encode(piece, add_special_tokens=False)
        q_ids = [int(i) for i in q_ids if 0 <= int(i) < src_w.size(0)]
        if len(q_ids) == 1:
            out[tid] = src_w[q_ids[0]]
            stats["exact_1to1"] += 1
        elif len(q_ids) > 1:
            out[tid] = src_w[q_ids].mean(dim=0)
            stats["subword_avg"] += 1
        else:
            stats["fallback_mean"] += 1

    return out.to(qwen_embed_weight), stats


class SongyanQwen3UnifiedTeacher(nn.Module):
    """End-to-end Unified Typing + ASR Teacher (24k-pruned Qwen3-1.7B-Base + AudioFrontEnd)."""

    def __init__(
        self,
        llm: nn.Module,
        *,
        audio_in_dim: int = 1024,
        audio_fusion_layers: tuple[int, ...] = (5, 11, 17, 23),
    ) -> None:
        super().__init__()
        self.llm = llm
        self.d_model = int(llm.config.hidden_size)
        self.vocab_size = int(llm.config.vocab_size)
        assert self.vocab_size == VOCAB_SIZE, f"Teacher vocab must be locked {VOCAB_SIZE}, got {self.vocab_size}"
        self.audio_fusion_layers = tuple(audio_fusion_layers)
        self.audio_frontend = TeacherAudioFrontEnd(
            audio_in_dim=audio_in_dim,
            d_llm=self.d_model,
            audio_fusion_layers=self.audio_fusion_layers,
        )
        # Self-normalizing scalar bias for librime Trie scoring
        self.lm_head_bias = nn.Parameter(torch.tensor(-math.log(float(VOCAB_SIZE)), dtype=torch.float32))

    @classmethod
    def from_pretrained_text_base(
        cls,
        model_id: str,
        songyan_tok: SongyanUnifiedTokenizer,
        *,
        audio_in_dim: int = 1024,
        audio_fusion_layers: tuple[int, ...] = (5, 11, 17, 23),
        smoke: bool = False,
    ) -> tuple[SongyanQwen3UnifiedTeacher, dict[str, int]]:
        low = model_id.lower()
        if "qwen3-asr" in low or "qwen3_asr" in low:
            raise ValueError(f"Forbidden ASR LLM backbone '{model_id}': use a pure text base like Qwen/Qwen3-1.7B-Base.")

        if smoke:
            try:
                from transformers import Qwen3Config, Qwen3ForCausalLM  # type: ignore

                qcfg = Qwen3Config(
                    vocab_size=VOCAB_SIZE,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    tie_word_embeddings=True,
                    max_position_embeddings=512,
                )
                llm: nn.Module = Qwen3ForCausalLM(qcfg)
            except ImportError:
                from types import SimpleNamespace

                class _SmokeInner(nn.Module):
                    def __init__(self, v: int, d: int) -> None:
                        super().__init__()
                        self.embed_tokens = nn.Embedding(v, d)
                        self.layer = nn.TransformerEncoderLayer(d, 4, 256, batch_first=True)
                        self.norm = RMSNorm(d)

                    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, use_cache=False, **_kw):
                        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
                        if past_key_values is not None:
                            x = torch.cat([past_key_values, x], dim=1)
                        h = self.norm(self.layer(x))
                        return SimpleNamespace(last_hidden_state=h[:, -1:, :] if past_key_values is not None else h, past_key_values=x if use_cache else None)

                class _SmokeCausalLLM(nn.Module):
                    def __init__(self, v: int, d: int) -> None:
                        super().__init__()
                        self.config = SimpleNamespace(vocab_size=v, hidden_size=d)
                        self.model = _SmokeInner(v, d)

                    def get_input_embeddings(self) -> nn.Embedding:
                        return self.model.embed_tokens

                llm = _SmokeCausalLLM(VOCAB_SIZE, 128)
            return cls(llm, audio_in_dim=audio_in_dim, audio_fusion_layers=audio_fusion_layers), {
                "exact_1to1": 0,
                "subword_avg": 0,
                "fallback_mean": VOCAB_SIZE,
            }

        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        qtok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        llm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, trust_remote_code=False)
        old_emb = llm.get_input_embeddings().weight.detach()
        new_emb_w, stats = build_24k_embedding_from_qwen3(old_emb, qtok, songyan_tok)

        # Resize tied embeddings cleanly to locked V=24,576
        llm.resize_token_embeddings(VOCAB_SIZE)
        with torch.no_grad():
            llm.get_input_embeddings().weight.copy_(new_emb_w)
            if hasattr(llm, "tie_weights"):
                llm.tie_weights()
        return cls(llm, audio_in_dim=audio_in_dim, audio_fusion_layers=audio_fusion_layers), stats

    @property
    def embed_tokens(self) -> nn.Embedding:
        return self.llm.get_input_embeddings()

    def forward_hidden(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        out = self.llm.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        return out.last_hidden_state, out.past_key_values

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        w = self.embed_tokens.weight
        return F.linear(hidden.type_as(w), w) + self.lm_head_bias.type_as(hidden)

    def fused_chunked_ce_and_z_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        *,
        ignore_index: int = -100,
        chunk_size: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_flat = hidden.reshape(-1, hidden.size(-1))
        t_flat = targets.reshape(-1)
        valid = t_flat != ignore_index
        if not valid.any():
            z0 = torch.zeros((), device=hidden.device, dtype=torch.float32)
            return z0, z0
        h_v = h_flat[valid]
        t_v = t_flat[valid]
        w_emb = self.embed_tokens.weight
        bias = self.lm_head_bias.float()

        ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        z_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for s in range(0, h_v.size(0), chunk_size):
            hc = h_v[s : s + chunk_size]
            tc = t_v[s : s + chunk_size]
            lc = F.linear(hc.type_as(w_emb), w_emb).float() + bias
            ce_sum = ce_sum + F.cross_entropy(lc, tc, reduction="sum")
            z_sum = z_sum + torch.logsumexp(lc, dim=-1).pow(2).sum()
        denom = float(max(1, h_v.size(0)))
        return ce_sum / denom, z_sum / denom

    @torch.no_grad()
    def generate_asr_greedy(
        self,
        audio_embeds: torch.Tensor,
        prefix_ids: Sequence[int],
        *,
        max_new_tokens: int = 128,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> list[int]:
        """Single-item KV-cached greedy AR decoding for fast Golden Eval / validation."""
        assert audio_embeds.size(0) == 1
        device = audio_embeds.device
        use_amp = device.type == "cuda" and amp_dtype == torch.bfloat16
        pref_t = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
        aend_t = torch.tensor([[AUDIO_END_ID]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pref_emb = self.embed_tokens(pref_t)
            aend_emb = self.embed_tokens(aend_t)
            full_in = torch.cat([pref_emb, audio_embeds.type_as(pref_emb), aend_emb], dim=1)
            h, pkv = self.forward_hidden(inputs_embeds=full_in, use_cache=True)
            logits = self.compute_logits(h[:, -1:, :]).float()
            nxt = int(logits[0, 0].argmax().item())
            out_ids: list[int] = []
            for _ in range(max_new_tokens):
                if nxt == EOS_ID:
                    break
                out_ids.append(nxt)
                step_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
                h, pkv = self.forward_hidden(input_ids=step_t, past_key_values=pkv, use_cache=True)
                logits = self.compute_logits(h[:, -1:, :]).float()
                nxt = int(logits[0, 0].argmax().item())
        return out_ids
