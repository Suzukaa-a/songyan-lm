"""Supervised warm start with the original speech projection and a tied 24,576-row head.

These weights initialize a student. Transcripts and keystrokes come from separate corpora.
The source model is never run to produce training targets.
"""

from __future__ import annotations

from pathlib import Path
import json
from collections.abc import Sequence
import torch
from torch import nn
from torch.nn import functional as F

from .qwen3_unified_teacher import build_24k_embedding_from_qwen3
from .tokenizer import (
    AUDIO_START_ID, AUDIO_END_ID, BOS_ID, EOS_ID, BYTE_OFFSET, LANG_CMN_ID, LANG_EN_ID,
    LANG_YUE_ID, PHONETIC_START, VOCAB_SIZE, SongyanUnifiedTokenizer,
)
from .train_utils import MelExtractor

SYSTEM, USER, ASSISTANT, LF, LANGUAGE, TRANSCRIPT, YUE_SUFFIX, NONE, IM_START = range(21, 30)
LANGUAGES = {"cmn": [LANG_CMN_ID], "en": [LANG_EN_ID], "yue": [LANG_YUE_ID, YUE_SUFFIX], "silence": [NONE]}
CONTROL_MAP = {
    IM_START: 151644, EOS_ID: 151645, SYSTEM: 8948, USER: 872, LF: 198,
    AUDIO_START_ID: 151669, AUDIO_END_ID: 151670, ASSISTANT: 77091, LANGUAGE: 11528,
    LANG_CMN_ID: 8453, LANG_EN_ID: 6364, LANG_YUE_ID: 72366, YUE_SUFFIX: 2367,
    TRANSCRIPT: 151704, NONE: 2240,
}
PRE_AUDIO = [IM_START, SYSTEM, LF]
BEFORE_WAVE = [EOS_ID, LF, IM_START, USER, LF, AUDIO_START_ID]
AFTER_WAVE = [AUDIO_END_ID, EOS_ID, LF, IM_START, ASSISTANT, LF, LANGUAGE]


class NativeTranscriptControl:
    """Keep all original text pieces for an ASR-only ablation with the same speech protocol."""

    def __init__(self, directory):
        from transformers import Qwen2TokenizerFast
        self.source = Qwen2TokenizerFast.from_pretrained(directory, local_files_only=True)
        self.size = BYTE_OFFSET + len(json.loads((directory / "vocab.json").read_text()))

    def encode(self, text):
        return [BYTE_OFFSET+i for i in self.source.encode(text, add_special_tokens=False)]

    def decode(self, ids):
        return self.source.decode([i-BYTE_OFFSET for i in ids if i >= BYTE_OFFSET],
                                  clean_up_tokenization_spaces=False)


def speech_prompt(tok, context=""):
    return PRE_AUDIO + tok.encode(context) + BEFORE_WAVE


def speech_answer(tok, lang, text):
    return LANGUAGES[lang] + [TRANSCRIPT] + tok.encode(text) + [EOS_ID]


def supported_text_rows(tok: SongyanUnifiedTokenizer) -> torch.Tensor:
    # Duplicate fallback bytes would split probability mass with canonical ASCII rows.
    if isinstance(tok, NativeTranscriptControl):
        valid = torch.arange(tok.size) >= BYTE_OFFSET
        valid[EOS_ID] = True
        return valid
    valid = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    valid[EOS_ID] = True
    if tok.piece_costs is not None:
        valid[BYTE_OFFSET:PHONETIC_START] = True
        return valid
    for i in range(BYTE_OFFSET, PHONETIC_START):
        b = tok.id_to_bytes[i]
        if len(b) == 1 and b[0] >= 128:
            valid[i] = True
        elif b and not b.startswith(b"<unused_"):
            valid[i] = tok.encode(b.decode()) == [i]
    return valid


def constrain_speech_logits(logits, labels, text_rows, lang_rows):
    """Use exactly the choices available to the recognizer at each output position.

    A language name, suffix or syllable can duplicate a text embedding. Including
    those rows in the denominator needlessly punishes the matching transcript.
    """
    language = torch.isin(labels, lang_rows)
    fixed = (labels < BYTE_OFFSET) & (labels != EOS_ID) & ~language
    valid_text = F.pad(text_rows, (0, logits.size(1) - text_rows.numel()), value=True)
    lang_scores = logits.index_select(1, lang_rows)
    logits.masked_fill_(~valid_text, -torch.inf)
    logits.masked_fill_((language | fixed)[:, None], -torch.inf)
    logits[language.nonzero().flatten()[:, None], lang_rows[None, :]] = lang_scores[language]
    logits[fixed, labels[fixed]] = 0.
    return ~fixed


def load_weights(directory: Path):
    from safetensors.torch import load_file

    state = {}
    for path in sorted(directory.glob("*.safetensors")):
        state.update(load_file(str(path)))
    return state


def decoder_config(directory: Path, asr: bool):
    data = json.loads((directory / "config.json").read_text())
    if asr:
        data = data["thinker_config"]["text_config"]
    cfg = {key: data[key] for key in (
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "rms_norm_eps", "max_position_embeddings",
    )}
    cfg.update(rope_theta=data["rope_theta"], vocab_size=VOCAB_SIZE, tie_word_embeddings=True)
    return cfg


def native_encoder(tier: str):
    from songyan_asr.config import TIER_PRESETS
    from songyan_asr.model import CausalAuTEncoder

    enc = CausalAuTEncoder(TIER_PRESETS[tier])
    # The legacy auxiliary branch has no weights in the original alignment.
    enc.ctc_norm = nn.Identity()
    enc.ctc_proj = nn.Identity()
    return enc


class AlignedModel(nn.Module):
    def __init__(self, cfg: dict, tier: str, tok: SongyanUnifiedTokenizer, experts=None, response=0, spelling=0):
        super().__init__()
        from transformers import Qwen3Config, Qwen3Model

        self.spec = {"decoder": cfg, "tier": tier}
        if isinstance(tok, NativeTranscriptControl):
            self.spec["native_control"] = True
        self.tok = tok
        self.decoder = Qwen3Model(Qwen3Config(**cfg, attn_implementation="sdpa"))
        if experts:
            from .aligned_experts import replace_mlps
            replace_mlps(self.decoder, experts)
            self.spec["experts"] = experts
        self.encoder = native_encoder(tier) if tier else None
        self.register_buffer("text_rows", supported_text_rows(tok), persistent=False)
        self.register_buffer("lang_rows", torch.tensor([ids[0] for ids in LANGUAGES.values()]), persistent=False)
        self.logit_offset = nn.Parameter(torch.tensor(0.0))
        self.logit_activation = None

        self.response = None
        if response:
            self.add_response(response)

        self.spelling = None
        if spelling:
            self.add_spelling(spelling)

    def add_spelling(self, width):
        from .resegmentation import SpellingAdapter
        if self.spelling is not None:
            raise ValueError("The decoder already has a spelling adapter")
        self.spelling = SpellingAdapter(self.embed.embedding_dim, width)
        self.spec["spelling"] = width

    def add_response(self, width):
        from .response import ResponseBranch
        if self.response is not None:
            raise ValueError("The decoder already has response channels")
        self.response = ResponseBranch(self.decoder, width)
        self.spec["response"] = width

    @property
    def embed(self):
        return self.decoder.embed_tokens

    @classmethod
    def from_source(cls, directory: Path, tok: SongyanUnifiedTokenizer):
        from transformers import Qwen2Tokenizer

        asr = "thinker_config" in json.loads((directory / "config.json").read_text())
        cfg = decoder_config(directory, asr)
        tier = {1024: "M", 2048: "L"}[cfg["hidden_size"]] if asr else ""
        data = load_weights(directory)
        prefix = "thinker.model." if asr else "model."
        params = {k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}
        original = params["embed_tokens.weight"]
        if asr and not torch.equal(original, data["thinker.lm_head.weight"]):
            raise ValueError("This checkpoint requires a separate output embedding table")
        if isinstance(tok, NativeTranscriptControl):
            if not asr:
                raise ValueError("The full-vocabulary control requires an acoustic encoder")
            cfg["vocab_size"] = tok.size
            weights = F.pad(original[:tok.size-BYTE_OFFSET], (0, 0, BYTE_OFFSET, 0))
            stats = {"native_text_rows": tok.size - BYTE_OFFSET}
        else:
            qt = Qwen2Tokenizer.from_pretrained(directory, local_files_only=True)
            weights, stats = build_24k_embedding_from_qwen3(original, qt, tok)
        if asr:
            for dest, src in CONTROL_MAP.items():
                weights[dest] = original[src]
        params["embed_tokens.weight"] = weights
        model = cls(cfg, tier, tok)
        model.decoder.load_state_dict(params, strict=True)
        if asr:
            from songyan_asr.qwen3_bridge import build_key_mapping

            enc_map = build_key_mapping(len(model.encoder.layers), 0)
            enc = {target.removeprefix("encoder."): data[source] for source, target in enc_map.items()
                   if target.startswith("encoder.")}
            model.encoder.load_state_dict(enc, strict=True)
        print("Warm start", directory.parent.parent.name, stats, model.spec,
              "params", sum(p.numel() for p in model.parameters()), flush=True)
        return model

    @classmethod
    def from_checkpoint(cls, path, tok, audio_path=None):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        spec = state["spec"]
        if audio_path is not None:
            audio = torch.load(audio_path, map_location="cpu", weights_only=True, mmap=True)
            if spec["tier"] or spec["decoder"] != audio["spec"]["decoder"] or state["step"] != audio["step"]:
                raise ValueError("Choose the keyboard and audio files from one export")
            spec = audio["spec"]
            state["model"].update(audio["model"])
        model = cls(spec["decoder"], spec["tier"], tok, spec.get("experts"), spec.get("response", 0),
                    spec.get("spelling", 0))
        model.load_state_dict(state["model"], strict=True)
        if spec.get("temporary_tokens"):
            from .vocabulary_curriculum import InterimVocabulary
            model.tok = InterimVocabulary(tok, state["temporary_pieces"])
            model.text_rows = F.pad(model.text_rows, (0, spec["temporary_tokens"]), value=True)
            model.spec["temporary_tokens"] = spec["temporary_tokens"]
        print("Loaded", path, "step", state["step"], spec, flush=True)
        return model

    def features(self, waves: Sequence, mel: MelExtractor):
        features, lengths = mel.batch_wavs_to_mels(waves, self.encoder.subsampler.conv1.weight.dtype)
        enc = self.encoder(features, causal=False, valid_lengths=lengths)
        return enc["audio_embeds"], mel.compute_post_cnn_lens_cpu(waves)

    def audio_inputs(self, audio, lengths, contexts, answers=None):
        """Left pad for incremental decoding, right pad for loss on the selected answer rows."""
        prompts = [speech_prompt(self.tok, ctx) for ctx in contexts]
        n = [len(prefix) + length + len(AFTER_WAVE) for prefix, length in zip(prompts, lengths, strict=True)]
        if answers is None:
            rows = [[] for _ in n]
        else:
            rows = [tokens[:-1] for tokens in answers]
        width = max(a + len(b) for a, b in zip(n, rows, strict=True))
        device = audio.device
        ids, mask, starts, selected, gold = [], [], [], [], []
        for i, (prefix, size, n_valid, suffix) in enumerate(zip(prompts, lengths, n, rows, strict=True)):
            left = (width - n_valid) if answers is None else 0
            right = width - left - n_valid - len(suffix)
            ids.append([0] * left + prefix + [0] * size + AFTER_WAVE + suffix + [0] * right)
            starts.append(left + len(prefix))
            mask.append([0] * left + [1] * (n_valid + len(suffix)) + [0] * right)
            if answers is not None:
                first = i * width + n_valid - 1
                selected.extend(range(first, first + len(answers[i])))
                gold.extend(answers[i])
        x = self.embed(torch.tensor(ids, device=device))
        positions = torch.arange(width, device=device)[None, :] - torch.tensor(starts, device=device)[:, None]
        is_audio = (positions >= 0) & (positions < torch.tensor(lengths, device=device)[:, None])
        src = audio.gather(1, positions.clamp(0, audio.shape[1] - 1).unsqueeze(-1).expand_as(x))
        x = torch.where(is_audio.unsqueeze(-1), src.to(x.dtype), x)
        if answers is None:
            return x, torch.tensor(mask, device=device)
        return x, torch.tensor(selected, device=device), torch.tensor(gold, device=device)

    def logits(self, hidden):
        if self.logit_activation is not None:
            hidden = self.logit_activation(hidden)
        return F.linear(hidden, self.embed.weight) + self.logit_offset

    def supervised(self, inputs, selected, *, speech_labels=None, return_gate=False):
        if self.response is not None:
            self.response.supervise(selected, speech_labels)
        if self.training and "experts" in self.spec:
            from .structured import live_positions
            valid = live_positions(inputs, selected)
            for layer in self.decoder.layers:
                layer.mlp.valid = valid
        hidden = self.decoder(inputs_embeds=inputs, use_cache=False).last_hidden_state
        h = hidden.flatten(0, 1).index_select(0, selected)
        gate = None
        if self.spelling is not None and speech_labels is not None:
            corrected, gate = self.spelling(h)
            text = (speech_labels >= BYTE_OFFSET) | (speech_labels == EOS_ID)
            h = torch.where(text.unsqueeze(-1), corrected, h)
        logits = self.logits(h)
        return (logits, gate) if return_gate else logits

    @torch.no_grad()
    def generate(self, embeds, mask, *, speech: bool, max_new: int, observer=None):
        state = None
        emitted = []
        done = torch.zeros(embeds.shape[0], dtype=torch.bool, device=embeds.device)
        position_ids = mask.long().cumsum(-1).sub_(1).clamp_min_(0)
        cantonese = None
        for step in range(max_new):
            if self.response is not None:
                self.response.decode(speech, step, cantonese)
            out = self.decoder(inputs_embeds=embeds, attention_mask=mask, position_ids=position_ids,
                               past_key_values=state, use_cache=True)
            state = out.past_key_values
            last = out.last_hidden_state[:, -1]
            if self.spelling is not None and speech and step >= 2:
                last, _ = self.spelling(last)
            logits = self.logits(last) if self.response is None else F.linear(last, self.embed.weight)
            if observer is not None:
                observer(step, logits, done)
            if speech and step == 0:
                language = self.lang_rows[logits.index_select(1, self.lang_rows).argmax(-1)]
                nxt = language
                cantonese = language == LANG_YUE_ID
                done = language == NONE
            elif speech and step == 1:
                nxt = torch.where(language == LANG_YUE_ID, YUE_SUFFIX, TRANSCRIPT)
            else:
                nxt = logits.masked_fill(~self.text_rows, -torch.inf).argmax(-1)
                if speech and step == 2:
                    nxt = torch.where(language == LANG_YUE_ID, TRANSCRIPT, nxt)
            nxt = torch.where(done, EOS_ID, nxt)
            emitted.append(nxt)
            done |= nxt == EOS_ID
            if (step % 4 == 3 or step == 0) and done.all():
                break
            embeds = self.embed(nxt[:, None])
            position_ids = position_ids[:, -1:] + 1
            mask = F.pad(mask, (0, 1), value=1)
        result = torch.stack(emitted, dim=-1).tolist()
        return [self.tok.decode(row[:row.index(EOS_ID)] if EOS_ID in row else row) for row in result]

    @torch.no_grad()
    def transcribe(self, waves, contexts, mel, max_new=512):
        audio, lengths = self.features(waves, mel)
        x, mask = self.audio_inputs(audio, lengths, contexts)
        return self.generate(x, mask, speech=True, max_new=max_new)
