"""Keyboard model and optional removable acoustic memory for Songyan."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .aligned import native_encoder, supported_text_rows
from .tokenizer import AUDIO_END_ID, AUDIO_START_ID, BOS_ID, CTX_END_ID, CTX_START_ID, EOS_ID, IME_HZ_ID, LANG_AUTO_ID
from .unified_batches import collate_text
from .unified_moe import AcousticExperts, SongyanUnifiedMoE, UnifiedMoEConfig, UNIFIED_MOE_PRESETS


def speech_prompt(tok, context):
    prefix = [CTX_START_ID, *tok.encode(context), CTX_END_ID] if context else []
    return [BOS_ID, *prefix, AUDIO_START_ID, LANG_AUTO_ID, AUDIO_END_ID, IME_HZ_ID]


def speech_targets(tok, texts, contexts, device):
    rows = []
    for text, context in zip(texts, contexts, strict=True):
        prompt = speech_prompt(tok, context)
        rows.append((prompt + tok.encode(text) + [EOS_ID], len(prompt)))
    return collate_text(rows, device)


def acoustic_tower(indices, source=None):
    encoder = native_encoder("M")
    if source is not None:
        from safetensors import safe_open
        from songyan_asr.qwen3_bridge import build_key_mapping

        mapped = {s: d.removeprefix("encoder.") for s, d in build_key_mapping(18, 0).items()
                  if d.startswith("encoder.")}
        tensors = {}
        for path in Path(source).glob("*.safetensors"):
            with safe_open(path, framework="pt") as f:
                for name in f.keys():
                    if name in mapped:
                        tensors[mapped[name]] = f.get_tensor(name)
        encoder.load_state_dict(tensors, strict=True)
    encoder.layers = nn.ModuleList([encoder.layers[i] for i in indices])
    # The dense source decoder's two projections have no role in the audio memory.
    encoder.proj1 = nn.Identity()
    encoder.proj2 = nn.Identity()
    return encoder


S_LAYERS = (0, 1, 2, 4, 6, 7, 9, 11, 13, 15, 16, 17)


def acoustic_config(size, indices):
    cfg = UNIFIED_MOE_PRESETS[size]
    if not indices:
        return cfg
    # Compare depths at the same four positions of the pretrained encoder.
    positions = S_LAYERS if size == "S" else range(18)
    if sorted(set(indices)) != list(indices) or indices[0] < 0 or indices[-1] != 17:
        raise ValueError("Encoder indices must increase and end at layer 17")
    taps = tuple(indices.index(positions[i]) for i in cfg.audio_fusion_layers)
    return dataclasses.replace(cfg, audio_fusion_layers=taps)


def load_mobile_weights(path, audio_path=None):
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    spec = data["spec"]
    if spec["kind"] != "mobile":
        raise ValueError("Use a Songyan mobile checkpoint")
    if audio_path:
        audio = torch.load(audio_path, map_location="cpu", mmap=True, weights_only=True)
        if spec["indices"] or audio["spec"]["decoder"] != spec["decoder"] or data["step"] != audio["step"]:
            raise ValueError("Choose the keyboard and audio files from one export")
        data["spec"] = audio["spec"]
        data["model"].update(audio["model"])
    return data


class MobileModel(nn.Module):
    def __init__(self, cfg, tok, indices=(), source=None):
        super().__init__()
        self.tok = tok
        self.spec = dict(kind="mobile", decoder=dataclasses.asdict(cfg), indices=list(indices))
        self.net = SongyanUnifiedMoE(cfg, with_audio=bool(indices))
        self.logit_activation = None
        self.encoder = acoustic_tower(indices, source) if indices else None
        self.register_buffer("text_rows", supported_text_rows(tok), persistent=False)

    def add_language_gates(self, count):
        self.net.add_language_gates(count)
        self.spec["decoder"] = dataclasses.asdict(self.net.cfg)

    def add_acoustic_experts(self, width):
        cfg = self.net.cfg
        self.net.audio_frontend.experts = AcousticExperts(cfg.audio_in_dim, width, cfg.d_model)
        self.spec["acoustic_experts"] = width

    def add_phone_head(self, classes):
        # Input-only syllables and blank receive no positive text targets. A separate
        # training head can distinguish them without changing keyboard logits.
        frontend = self.net.audio_frontend
        if frontend.phone_head is None:
            frontend.phone_head = nn.Linear(self.net.cfg.d_model, classes)
            self.spec["ctc_classes"] = classes
        elif frontend.phone_head.out_features != classes:
            raise ValueError("The checkpoint uses a different phonetic alphabet")

    @property
    def embed(self):
        return self.net.embed_tokens

    @classmethod
    def create(cls, size, tok, source=None, indices=None):
        if indices is None and source:
            indices = range(18) if size == "M" else S_LAYERS
        return cls(acoustic_config(size, indices), tok, indices or (), source)

    @classmethod
    def from_checkpoint(cls, path, tok, audio_path=None, *, attach=None, indices=None):
        data = load_mobile_weights(path, audio_path)
        spec = data["spec"]
        cfg = UnifiedMoEConfig(**spec["decoder"])
        if attach:
            if spec["indices"]:
                raise ValueError("The model already has acoustic weights")
            size = {512: "M", 384: "S"}[cfg.d_model]
            model = cls.create(size, tok, attach, indices)
            if cfg.language_layers:
                model.add_language_gates(cfg.language_layers)
            if dataclasses.replace(model.net.cfg, audio_fusion_layers=cfg.audio_fusion_layers) != cfg:
                raise ValueError("The new audio adapter needs the same decoder configuration")
            status = model.load_state_dict(data["model"], strict=False)
            if status.unexpected_keys or any(not k.startswith(("encoder.", "net.audio_frontend."))
                                             for k in status.missing_keys):
                raise ValueError("Keyboard weights are incomplete")
        else:
            model = cls(cfg, tok, spec["indices"])
            if spec.get("ctc_classes") and spec["indices"]:
                model.add_phone_head(spec["ctc_classes"])
            if spec.get("acoustic_experts"):
                model.add_acoustic_experts(spec["acoustic_experts"])
            model.load_state_dict(data["model"], strict=True)
        print("Loaded", path, "step", data["step"], "config", spec, flush=True)
        return model

    def audio_frames(self, waves, mel, *, ctc_rows=None):
        lengths = mel.compute_post_cnn_lens_cpu(waves)
        fb, valid = mel.batch_wavs_to_mels(waves, self.encoder.subsampler.conv1.weight.dtype)
        acoustic = self.encoder(fb, causal=False, valid_lengths=valid, return_hidden=True)
        taps = [acoustic["hidden_states"][i] for i in self.net.cfg.audio_fusion_layers]
        taps[-1] = acoustic["enc_out"]
        frontend = self.net.audio_frontend
        weight = self.embed.weight.detach()
        if ctc_rows is not None and frontend.phone_head is None:
            weight = weight.index_select(0, ctc_rows)
        frames, ctc_logits, language = frontend(taps, weight, compute_aux_ctc=ctc_rows is not None,
                                                 return_language=True)
        return frames, lengths, ctc_logits, language

    def from_audio(self, waves, mel, *, ctc_rows=None, return_language=False):
        frames, lengths, ctc_logits, language = self.audio_frames(waves, mel, ctc_rows=ctc_rows)
        result = self.net.audio_frontend.memory(frames, lengths), lengths, ctc_logits
        return (*result, language) if return_language else result

    def logits(self, hidden):
        if self.logit_activation is not None:
            hidden = self.logit_activation(hidden)
        return F.linear(hidden, self.embed.weight).float() + self.net.lm_head_bias.float()

    def supervised(self, inputs, selected):
        out = self.net(inputs_embeds=inputs, return_logits=False)
        return self.logits(out["hidden"].flatten(0, 1).index_select(0, selected))

    @torch.no_grad()
    def generate(self, embeds, mask, *, speech=False, max_new=512, memory=None):
        cache, emitted = None, []
        done = torch.zeros(embeds.size(0), device=embeds.device, dtype=torch.bool)
        for step in range(max_new):
            out = self.net(inputs_embeds=embeds, key_mask=mask, kv_caches=cache,
                           audio_memory=memory, return_logits=False)
            cache = out["kv_caches"]
            logits = self.logits(out["hidden"][:, -1])
            nxt = logits.masked_fill(~self.text_rows, -torch.inf).argmax(-1)
            nxt = torch.where(done, EOS_ID, nxt)
            done |= nxt == EOS_ID
            emitted.append(nxt)
            if (step == 0 or step % 4 == 3) and done.all():
                break
            embeds = self.embed(nxt[:, None])
            mask = F.pad(mask, (0, 1), value=1)
        rows = torch.stack(emitted, -1).tolist()
        return [self.tok.decode(r[:r.index(EOS_ID)] if EOS_ID in r else r) for r in rows]

    @torch.no_grad()
    def transcribe(self, waves, contexts, mel, max_new=512):
        memory, _, _ = self.from_audio(waves, mel)
        prompts = [speech_prompt(self.tok, ctx) for ctx in contexts]
        width = max(map(len, prompts))
        x = torch.tensor([[0] * (width - len(p)) + p for p in prompts], device=self.embed.weight.device)
        return self.generate(self.embed(x), x.ne(0), speech=True, max_new=max_new, memory=memory)

