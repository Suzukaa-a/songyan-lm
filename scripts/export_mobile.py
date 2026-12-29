#!/usr/bin/env python3
"""Export a self-contained mmap keyboard and, when present, its optional acoustic weights.

Usage: PYTHONPATH=src python scripts/export_mobile.py --model FILE --tokenizer FILE --out DIR
For a standalone keyboard trained on competing spellings, add
--bits 8 --typing-update typingChoices/step_003200.pt.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import uuid

import numpy as np
import torch

from songyan_lm.export import quantize_group32_int4_packed, quantize_per_row_int8
from songyan_omni.aligned import supported_text_rows
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_moe import UnifiedMoEConfig


class Writer:
    def __init__(self, stream, weights, bits):
        self.stream = stream
        self.weights = weights
        self.bits = bits
        self.stream.write(bytes(128))

    def raw(self, data):
        self.stream.write(data)
        self.stream.write(bytes(-self.stream.tell() % 64))

    def array(self, value):
        if not isinstance(value, torch.Tensor):
            value = self.weights[value]
        self.raw(value.float().cpu().numpy().astype("<f4", copy=False).tobytes())

    def matrix(self, name, bits=None):
        w = name if isinstance(name, torch.Tensor) else self.weights[name]
        if (bits or self.bits) == 8:
            q, scale = quantize_per_row_int8(w)
            self.raw(q.tobytes())
            self.raw(scale.astype("<f4", copy=False).tobytes())
        else:
            q, scale = quantize_group32_int4_packed(w)
            self.raw(q.tobytes())
            self.raw(scale.astype("<f2").tobytes())

    def finish(self, magic, cfg, step, pair, audio_layers, acoustic_width=0, frame_ctc=False):
        size = self.stream.tell()
        self.stream.seek(0)
        language_layers = getattr(cfg, "language_layers", 0)
        version = 2 if cfg.cross_stride == 0 else (3 if language_layers else 1)
        if acoustic_width:
            # The language projections are removable. Keep the keyboard header independent.
            version = 4
        if frame_ctc:
            version = 5
        self.stream.write(struct.pack(
            "<4s11I3fIQ16s10I", magic, version, cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads,
            cfg.n_kv_heads, cfg.shared_ffn_dim, cfg.expert_ffn_dim, cfg.n_routed_experts,
            cfg.top_k, cfg.max_seq_len, cfg.rms_norm_eps, cfg.rope_theta,
            float(self.weights["logit_offset" if version == 2 else "net.lm_head_bias"]), step, size, pair, self.bits, audio_layers,
            cfg.audio_in_dim, cfg.cross_stride, *cfg.audio_fusion_layers, acoustic_width or getattr(cfg, "response", 0), language_layers))
        print(self.stream.name, size, "bytes")


def write_keyboard(dst, cfg, tok):
    offsets = np.cumsum([0, *map(len, tok.id_to_bytes)], dtype="<u4")
    dst.raw(offsets.tobytes())
    dst.raw(b"".join(tok.id_to_bytes))
    output = supported_text_rows(tok).numpy().astype("u1")
    # Bit 0 permits generation. Bit 1 keeps new ASR words out of literal key splitting.
    if tok.text_only_ascii:
        output[list(tok.text_only_ascii)] |= 2
    dst.raw(output.tobytes())
    aligned = cfg.cross_stride == 0
    if aligned:
        dst.raw(np.asarray(tok.piece_costs, dtype="<u4").tobytes())
    write_decoder(dst, cfg)


def write_decoder(dst, cfg):
    aligned = cfg.cross_stride == 0
    root = "decoder." if aligned else "net."
    dst.matrix(root+"embed_tokens.weight", 8)
    dst.array(root+("norm.weight" if aligned else "final_norm.weight"))
    for i in range(cfg.n_layers):
        b = f"{root}layers.{i}."
        attn = b+("self_attn." if aligned else "attn.")
        dst.array(b+("input_layernorm.weight" if aligned else "attn_norm.weight"))
        for key in ("q_norm", "k_norm"):
            dst.array(attn+key+".weight")
        for key in ("q_proj", "k_proj", "v_proj", "o_proj"):
            dst.matrix(attn+key+".weight")
        dst.array(b+("post_attention_layernorm.weight" if aligned else "ffn_norm.weight"))
        m = b+("mlp." if aligned else "moe.")
        if aligned and cfg.response:
            for key in ("w_gate", "w_up", "w_down"):
                dst.matrix(f"response.layers.{i}.{key}.weight", 8)
        if not cfg.n_routed_experts:
            for key in ("gate_proj", "up_proj", "down_proj"):
                dst.matrix(m+key+".weight")
            continue
        dst.array(m+"router.weight")
        dst.array(m+"expert_bias")
        if not aligned and i >= cfg.n_layers - cfg.language_layers:
            dst.array(m+"language_gate.weight")
        for key in ("w_gate", "w_up", "w_down"):
            dst.matrix(m+"shared."+key+".weight")
        for gu, down in zip(dst.weights[m+"gate_up"], dst.weights[m+"down"], strict=True):
            dst.matrix(gu)
            dst.matrix(down)


def write_audio(dst, cfg):
    from songyan_omni.train_utils import build_whisper_mel_filterbank

    dst.raw(build_whisper_mel_filterbank().astype("<f4", copy=False).tobytes())
    dst.array(torch.hann_window(400))
    base = "encoder.subsampler."
    # Place the channel dimension last so the im2col buffer can copy contiguous pixels.
    for i in range(1, 4):
        key = f"{base}conv{i}."
        w = dst.weights[key+"weight"].permute(0, 2, 3, 1).flatten(1)
        if i == 1:
            dst.array(w)
        else:
            dst.matrix(w, 8)
        dst.array(key+"bias")
    dst.matrix(base+"out_proj.weight", 8)
    for i in range(cfg.audio_fusion_layers[-1]+1):
        for name in ("ln1", "q_proj", "k_proj", "v_proj", "o_proj", "ln2", "fc1", "fc2"):
            key = f"encoder.layers.{i}.{name}."
            if name.startswith("ln"):
                dst.array(key+"weight")
            else:
                dst.matrix(key+"weight")
            dst.array(key+"bias")
    dst.array("encoder.ln_post.weight")
    dst.array("encoder.ln_post.bias")
    if not cfg.cross_stride:
        for layer in ("encoder.proj1.", "encoder.proj2."):
            dst.matrix(layer+"weight", 8)
            dst.array(layer+"bias")
        return
    front = "net.audio_frontend."
    dst.array(dst.weights[front+"tap_logits"].float().softmax(0))
    for i in range(len(cfg.audio_fusion_layers)):
        dst.array(f"{front}tap_norms.{i}.weight")
    dst.matrix(front+"proj_in.weight", 8)
    dst.matrix(front+"proj_out.weight", 8)
    if front+"experts.language.weight" in dst.weights:
        dst.array(front+"experts.language.weight")
        dst.matrix(front+"experts.gate_up.weight", 8)
        dst.matrix(front+"experts.down.weight", 8)
    dst.array(front+"out_norm.weight")
    for i in range(0, cfg.n_layers, cfg.cross_stride):
        key = f"{front}readers.{i}."
        for name in ("norm", "q_norm", "k_norm"):
            dst.array(key+name+".weight")
        dst.array(dst.weights[key+"gate"].float().tanh())
        for name in ("q", "kv", "out"):
            dst.matrix(key+name+".weight", 8)


def merge_typing_update(ckpt, update):
    from songyan_omni.ctc_ranking import merge_keyboard

    plan = update["schedule"]
    if (ckpt["spec"].get("kind") != "mobile" or ckpt["spec"]["indices"] or
            plan.get("objective") not in ("typing_choices", "typing_text") or plan["base_step"] != ckpt["step"]):
        raise ValueError("Select the original standalone keyboard for this typing update")
    merge_keyboard(ckpt, update)
    ckpt["step"] = update["step"]


def export(model, tokenizer, out, bits=4, audio_bits=8, audio=None, *, typing_update=None):
    ckpt = torch.load(model, weights_only=True, map_location="cpu", mmap=True)
    spec = ckpt["spec"]
    mobile = spec.get("kind") == "mobile"
    if typing_update:
        if bits != 8 or audio:
            raise ValueError("Keyboard updates require standalone W8A8 export")
        update = torch.load(typing_update, weights_only=True, map_location="cpu", mmap=True)
        merge_typing_update(ckpt, update)
    if audio:
        tower = torch.load(audio, weights_only=True, map_location="cpu", mmap=True)
        key, empty = ("indices", []) if mobile else ("tier", "")
        expected = dict(tower["spec"], **{key: empty})
        expected.pop("ctc_classes", None)
        expected.pop("acoustic_experts", None)
        if expected != spec or ckpt["step"] != tower["step"]:
            raise ValueError("Choose the keyboard and audio files from one export")
        spec = tower["spec"]
        ckpt["model"].update(tower["model"])
    width = spec.get("acoustic_experts", 0)
    if width and (width % 32 or not 0 < 3*width <= 896):
        raise ValueError("Use a multiple of 32 up to 288 for the acoustic experts")
    tok = SongyanUnifiedTokenizer.load(tokenizer)
    if mobile:
        cfg = UnifiedMoEConfig(**spec["decoder"])
        layers = len(spec["indices"])
    else:
        if spec.get("native_control") or spec.get("temporary_tokens"):
            raise ValueError("Select a 24,576-row deployment model instead of an ablation")
        if spec.get("spelling"):
            raise ValueError("The mobile format does not yet include the experimental spelling adapter")
        dec, experts = spec["decoder"], spec.get("experts", {})
        if tok.piece_costs is None or dec["head_dim"] != 128 or dec["hidden_size"] != 1024:
            raise ValueError("An aligned export needs a wordpiece tokenizer and 1024-wide decoder")
        if experts and (experts["experts"], experts["active"]) != (8, 2):
            raise ValueError("Choose two active experts out of eight")
        layers = sum(k.startswith("encoder.layers.") and k.endswith(".ln1.weight") for k in ckpt["model"])
        cfg = argparse.Namespace(vocab_size=dec["vocab_size"], d_model=dec["hidden_size"],
                                 n_layers=dec["num_hidden_layers"], n_heads=dec["num_attention_heads"],
                                 n_kv_heads=dec["num_key_value_heads"], rms_norm_eps=dec["rms_norm_eps"],
                                 rope_theta=dec["rope_theta"], max_seq_len=2048, cross_stride=0,
                                 response=spec.get("response", 0), audio_in_dim=896, audio_fusion_layers=(0, 0, 0, layers-1 if layers else 0),
                                 shared_ffn_dim=experts.get("shared", dec["intermediate_size"]),
                                 expert_ffn_dim=experts.get("width", 0),
                                 n_routed_experts=experts.get("experts", 0), top_k=experts.get("active", 0))
    pair = uuid.uuid4().bytes
    out.mkdir(parents=True, exist_ok=True)
    args = cfg, ckpt["step"], pair, layers
    path = out / "keyboard.sym"
    with path.with_suffix(".partial").open("wb") as f:
        dst = Writer(f, ckpt["model"], bits)
        write_keyboard(dst, cfg, tok)
        dst.finish(b"SYNM", *args)
    path.with_suffix(".partial").replace(path)
    if layers:
        if layers != cfg.audio_fusion_layers[-1]+1:
            raise ValueError("The final audio tap must be on the last encoder layer")
        path = out / "audio.syma"
        with path.with_suffix(".partial").open("wb") as f:
            dst = Writer(f, ckpt["model"], audio_bits)
            write_audio(dst, cfg)
            dst.finish(b"SYNA", *args, acoustic_width=width)
        path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--audio", type=Path, help="Matching audio.pt for a split keyboard.pt")
    p.add_argument("--typing-update", type=Path, help="Standalone keyboard ranking or text checkpoint")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bits", type=int, choices=[4, 8], default=4)
    p.add_argument("--audio-bits", type=int, choices=[4, 8], default=8)
    opts = p.parse_args()
    export(opts.model, opts.tokenizer, opts.out, opts.bits, opts.audio_bits, opts.audio,
           typing_update=opts.typing_update)
