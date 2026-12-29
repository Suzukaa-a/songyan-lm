#!/usr/bin/env python3
"""Export the FireRedASR2 AED encoder and tied decoder in the mobile W4 format.

Usage: python scripts/export_mobile_aed.py --source FireRedASR2-AED --out speech.syad
       python scripts/export_mobile_aed.py --source FireRedASR2-AED --out routed.syad \
           --cpu-bfloat16 --calibration calEnc24.pt --vectors routedRisk384.pt --switch-gate bilingual.pt \
           --mixed-scale-delta
       python scripts/export_mobile_aed.py --base-package mandarin.syad --out mixed.syad \
           --vectors audio/step_000384.pt --switch-gate bilingual.pt
       python scripts/export_mobile_aed.py --base-package routed.syad --out english.syad \
           --english-overlay --vectors english.pt --switch-gate language.pt \
           --recovery-source FireRedASR2-AED \
           --reply-vectors replies.pt --reply-gate short_language.pt
Requires the official FireRedASR2S package. Omit --recovery-source to export
the English updates without the W4 CTC projection for long recordings.
Omit both --reply options to keep short recordings on the original path.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import struct

import numpy as np
import torch

from export_ctc_mobile import filterbank
from export_mobile import Writer
from songyan_omni.aed_quant import (
    decode_groups, encode_groups, encode_rows8, load_projection_codes, restore_aed_vectors,
)
from songyan_omni.cross_tokenizer import FireRedAcoustics


class SpeechWriter(Writer):
    def __init__(self, stream, fitted, bits, *, original_scales=None):
        super().__init__(stream, {}, bits)
        self.fitted = fitted
        self.original_scales = original_scales or {}
        self.mixed_scales = []

    def vector(self, tensor):
        self.array(torch.as_tensor(tensor).detach())

    def norm(self, layer):
        self.vector(layer.weight)
        self.vector(layer.bias)

    def small(self, tensor):
        # Match the precision of the weight-only reference. Keep tiny kernels
        # expanded so the feature frontend does not need to unpack them.
        rows = tensor.reshape(len(tensor), -1)
        if rows.size(1) % 32 == 0:
            if self.bits == 8:
                values, scales = encode_rows8(rows)
                rows = values.float()*scales.float()
            else:
                rows = decode_groups(*encode_groups(rows))
        self.vector(rows)

    def projection(self, layer):
        w = layer.weight.view(layer.weight.shape[0], -1)
        pair = self.fitted.pop(w.data_ptr(), None)
        if pair is None:
            encode = encode_groups if self.bits == 4 else encode_rows8
            values, scales = zip(*(encode(x) for x in w.split(1024)), strict=True)
            pair = torch.cat(values), torch.cat(scales)
        original = self.original_scales.pop(w.data_ptr(), None)
        if original is not None:
            # Follow the native read order even when checkpoint keys differ.
            self.mixed_scales.append((original, pair[1]))
            pair = pair[0], original
        self.raw(pair[0].cpu().numpy().tobytes())
        scale_type = "<f2" if self.bits == 4 else "<f4"
        self.raw(pair[1].cpu().numpy().astype(scale_type, copy=False).tobytes())
        if getattr(layer, "bias", None) is not None:
            self.vector(layer.bias)

    def write_mixed_scales(self, *, delta=False):
        if self.original_scales:
            raise ValueError("Unused projections in the mixed speech checkpoint")
        for original, mixed in self.mixed_scales:
            scales = mixed.cpu().numpy().astype("<f2", copy=False)
            if delta:
                # Subtract the stored FP16 bit patterns, including exponent changes.
                # A float subtraction here would lose information on reconstruction.
                base = original.cpu().numpy().astype("<f2", copy=False)
                diff = np.subtract(scales.view("<u2"), base.view("<u2"), dtype=np.int32)
                if diff.min() < -128 or diff.max() > 127:
                    raise ValueError("Mixed scale delta exceeds int8. Omit --mixed-scale-delta to export SYAD v6")
                scales = diff.astype(np.int8)
            self.raw(scales.tobytes())

    def feed(self, f):
        self.norm(f.net[0])
        self.projection(f.net[1])
        self.projection(f.net[4])

    def attention(self, attention):
        for layer in (attention.w_qs, attention.w_ks, attention.w_vs, attention.fc):
            self.projection(layer)

    def encoder(self, block):
        self.feed(block.ffn1)
        a = block.mhsa
        for norm in (a.layer_norm_q, a.layer_norm_k, a.layer_norm_v):
            self.norm(norm)
        self.attention(a)
        self.projection(a.linear_pos)
        self.small(a.pos_bias_u)
        self.small(a.pos_bias_v)
        conv = block.conv
        self.norm(conv.pre_layer_norm)
        self.projection(conv.pointwise_conv1)
        self.small(conv.depthwise_conv.weight)
        self.norm(conv.batch_norm)
        self.projection(conv.pointwise_conv2)
        self.feed(block.ffn2)
        self.norm(block.layer_norm)

    def decoder(self, block):
        self.norm(block.self_attn_norm)
        self.attention(block.self_attn)
        self.norm(block.cross_attn_norm)
        self.attention(block.cross_attn)
        self.norm(block.mlp_norm)
        self.projection(block.mlp.w_1)
        self.projection(block.mlp.w_2)

    def attention_residuals(self, factors, dim, layout="attention"):
        # Only the feed-forward down-projections have wide inputs.
        if layout == "audio_context":
            inputs = (dim,)*12 + (4*dim,)*8 + (dim,)*32
        elif layout == "acoustic":
            inputs = (dim,)*4 + (4*dim,)*2 + (dim,)*3
        else:
            inputs = (dim,)*12
        if len(factors) != 2*len(inputs):
            raise ValueError("Residual tensors do not match the speech layout")
        for i, width in enumerate(inputs):
            for factor, expected in (("down", (8, width)), ("up", (dim, 8))):
                matrix = factors[f"updates.{i}.{factor}"]
                if matrix.shape != expected:
                    raise ValueError("Unexpected rank-8 speech projection shape")
                codes, scales = encode_rows8(matrix)
                self.raw(codes.cpu().numpy().tobytes())
                self.raw(scales.cpu().numpy().astype("<f2", copy=False).tobytes())


def acoustic_switch(path, spec):
    if path is None:
        if spec.get("switch_tail") or spec.get("residual_layout") == "acoustic":
            raise ValueError("Provide --switch-gate to preserve the primary speech path")
        return None
    gate = torch.load(path, map_location="cpu", weights_only=True)
    source = gate["spec"]
    encoder = (spec.get("from_encoder") if spec.get("decoder_scales") else
               spec.get("init_encoder") if spec.get("attention_only") or spec.get("switch_tail") else None)
    if (not encoder or source["width"] != 32 or source["layers"] != 12
            or source["calibration"] != spec["calibration"] or source["vectors"] != encoder):
        raise ValueError("The language gate and the speech update need the same frozen W4A8 prefix")
    w = gate["weights"]
    tensors = (w["down.weight"], w["down.bias"], w["up.weight"], w["up.bias"], gate["threshold"])
    if (tuple(x.shape for x in tensors) != ((32, 1280), (32,), (2, 32), (2,), ())
            or not all(torch.isfinite(x).all() for x in tensors)):
        raise ValueError("Invalid speech gate weights")
    return tensors


def _english_rows(matrix):
    # Keep the same FP32 row scales for both projections. Half precision
    # scales can round a small update away at the W4 operating point.
    weights = matrix.float()
    scale = (weights.abs().amax(1, keepdim=True) / 127).clamp_min(1e-11)
    if not torch.isfinite(scale).all():
        raise ValueError("Non-finite English residual weights")
    return (weights / scale).round().clamp(-127, 127).to(torch.int8), scale[:, 0]


def write_english_projection(writer, down, up):
    down_codes, down_scales = _english_rows(down)
    up_codes, up_scales = _english_rows(up * 2)
    writer.raw(down_codes.numpy().tobytes())
    writer.vector(down_scales)
    # Consecutive FP32 scales precede the transposed W8 codes in
    # each output tile. ARM loads the coefficients for 16 rows together.
    scale_bytes = up_scales.contiguous().view(torch.int8).reshape(-1, 64)
    blocks = up_codes.reshape(-1, 16, up.size(1)).transpose(1, 2).flatten(1)
    writer.raw(torch.cat((scale_bytes, blocks), dim=1).numpy().tobytes())


def reply_prior(pieces):
    # The short-reply recognizer still needs punctuation, digits and Latin
    # tokens. Discourage Han alternatives only after two language checks.
    return torch.tensor([
        -3.5 if i > 4 and any("\u3400" <= c <= "\u9fff" for c in piece) else 0.
        for i, piece in enumerate(pieces)
    ])


def write_english_overlay(stream, primary, checkpoint, gate, recovery=None, *, reply=None, reply_gate=None):
    header = struct.Struct("<4s11IQ")
    base = header.unpack_from(primary.read(128))
    if base[:-2] != (b"SYAD", 8, 8667, 1280, 20, 16, 16, 33, 3, 4, 4):
        raise ValueError("An English overlay requires a SYAD v8 primary package")
    spec = gate["spec"]
    if (spec.get("layer"), spec.get("dim"), spec.get("gate")) != (12, 1280, "latin_only"):
        raise ValueError("Expected the English classifier trained on layer 12")
    # The uncalibrated Latin detector fires on isolated loanwords too.
    # Only override joint predictions at the training split's 99.9th percentile.
    classifier = torch.cat((torch.tensor([gate["bias"], gate["cuts"][2]], dtype=torch.float32),
                            gate["w"].float() / gate["stdev"].float()))
    if classifier.shape != (1282,) or not torch.isfinite(classifier).all():
        raise ValueError("Invalid English classifier")
    state = checkpoint["state"]
    rank = checkpoint["cfg"]["rank"]
    if rank not in (8, 16) or len(state) != 393 or state["head"].count_nonzero():
        raise ValueError("Expected rank 8 or 16 English updates with the original tied vocabulary")
    writer = SpeechWriter(stream, {}, 4)
    shutil.copyfileobj(primary, stream, 4 << 20)
    if stream.tell() != base[-1]:
        raise ValueError("The original speech package has the wrong size")
    writer.vector(classifier)
    # Follow the checkpoint's module order. Each decoder has self and
    # cross attention. Each encoder has two feed-forward sublayers.
    attn = (1280, 1280)
    ff = [(5120, 1280), (1280, 5120)]
    decoder = ([attn] * 8 + ff) * 16
    encoder = (ff + [attn] * 5 + ff) * 4

    def projections(weights, shapes, start=0):
        for i, (outputs, inputs) in enumerate(shapes, start):
            down, up = weights[f"stack.{i}.down"], weights[f"stack.{i}.up"]
            if down.shape != (rank, inputs) or up.shape != (outputs, rank):
                raise ValueError(f"Wrong English projection shape at index {i}")
            write_english_projection(writer, down, up)

    projections(state, decoder + encoder)
    if recovery is not None:
        if recovery.weight.shape != (8667, 1280) or recovery.bias is None or recovery.bias.numel() != 8667:
            raise ValueError("Expected the CTC projection of the original FireRed encoder")
        writer.projection(recovery)
    if reply is not None:
        short = reply["state"]
        # The package stores a single English decoder. Never silently drop a
        # decoder update by exporting a separately fine-tuned checkpoint.
        if (reply["cfg"]["rank"] != rank or short["head"].count_nonzero()
                or any(not torch.equal(short[k], state[k]) for i in range(len(decoder))
                       for k in (f"stack.{i}.down", f"stack.{i}.up"))):
            raise ValueError("Reply updates must use the same decoder as long English speech")
        cutoff = torch.tensor([reply_gate["bias"], reply_gate["cuts"][1]], dtype=torch.float32)
        classifier = torch.cat((cutoff, reply_gate["w"].float()))
        if classifier.shape != (1282,) or not torch.isfinite(classifier).all():
            raise ValueError("Invalid short English classifier")
        writer.vector(classifier)
        # Read the actual vocabulary in the primary package so the prior
        # stays aligned when token IDs or SentencePiece boundaries change.
        primary.seek(128)
        offsets = np.frombuffer(primary.read((base[2] + 1) * 4), dtype="<u4")
        primary.seek(-primary.tell() % 64, os.SEEK_CUR)
        pieces = primary.read(base[-2])
        if offsets[0] or offsets[-1] != len(pieces) or np.any(offsets[:-1] > offsets[1:]):
            raise ValueError("Invalid speech vocabulary")
        writer.vector(reply_prior(pieces[a:b].decode() for a, b in zip(offsets, offsets[1:])))
        projections(short, encoder, len(decoder))
    size = stream.tell()
    stream.seek(0)
    stream.write(header.pack(base[0], 9, *base[2:-1], size))
    stream.write(struct.pack("<III", rank, 4 if recovery is not None else 0, rank if reply is not None else 0))
    print("Exported", size, "bytes", flush=True)


def write_audio_context(stream, primary, state, switch):
    # The frozen path is already calibrated. Quantizing it again can change
    # codes at half-way rounding boundaries, even before the first update.
    spec = state["spec"]
    if (not spec.get("attention_only") or spec.get("residual_layout") != "audio_context"
            or spec["attention_rank"] != 8 or spec["bits"] != 4):
        raise ValueError("Expected an audio context update trained on a frozen W4 model")
    header = struct.Struct("<4s11IQ")
    base = header.unpack_from(primary.read(128))
    if base[:-2] != (b"SYAD", 1, 8667, 1280, 20, 16, 16, 33, 3, 4, 4):
        raise ValueError("Expected a standalone 16-layer W4 speech package")
    w = SpeechWriter(stream, {}, 4)
    shutil.copyfileobj(primary, stream, 4 << 20)
    if stream.tell() != base[-1]:
        raise ValueError("The original speech package has the wrong size")
    w.attention_residuals(state["attention"], base[3], "audio_context")
    for tensor in switch:
        w.vector(tensor)
    size = stream.tell()
    stream.seek(0)
    stream.write(header.pack(base[0], 7, *base[2:-1], size))
    print("Exported", size, "bytes", flush=True)


def write(stream, guide, calibration=None, encoder_bits=4, gains=None, *, cross=None, token=None,
          attention=None, switch=None, layout="attention", base_tail=None, mixed_scale_delta=False):
    if mixed_scale_delta and base_tail is None:
        raise ValueError("SYAD v8 needs a gated decoder and the four original encoder blocks")
    encoder, decoder = guide.model.encoder, guide.model.decoder
    tokens = guide.engine.tokenizer
    cmvn = guide.engine.feat_extractor.cmvn
    if decoder.tgt_word_prj.weight.data_ptr() != decoder.tgt_word_emb.weight.data_ptr():
        raise ValueError("Expected a tied decoder projection")
    vocab, dim = decoder.tgt_word_emb.weight.shape
    if layout == "audio_context":
        raise ValueError("Use --base-package to keep the original W4 speech weights")
    heads = encoder.layer_stack[0].mhsa.n_head
    kernel = encoder.layer_stack[0].conv.depthwise_conv.kernel_size[0]
    if (vocab, dim, heads, kernel) != (8667, 1280, 20, 33):
        raise ValueError(f"Unexpected encoder: {vocab} {dim} {heads} {kernel}")
    words = []
    for i in range(vocab):
        word = tokens.dict[i].replace(tokens.SPM_SPACE, " ").lower()
        words.append(b"" if word in ("<blank>", "<sil>") else word.encode("utf-8"))
    fitted = {guide.model.get_parameter(k).data_ptr(): pair
              for k, pair in load_projection_codes(calibration, gains, cross=cross, token=token).items()}
    original_scales = {}
    if switch is not None and cross is not None:
        expected = {"decoder.layer_stack."+k for k, p in decoder.layer_stack.named_parameters() if p.ndim == 2}
        if (encoder_bits != 4 or len(decoder.layer_stack) != 16 or attention is not None or token is not None
                or set(cross) != expected or not expected.issubset(gains or {})):
            raise ValueError("Gated decoder scales require every block of the frozen four-bit decoder")
        original_scales = {guide.model.get_parameter(k).data_ptr(): pair[1] for k, pair in cross.items()}
    if base_tail is not None:
        # The language gate looks at the shared prefix. Restore the original
        # tail on the primary path while writing its adapted scales separately.
        prefix = tuple(f"encoder.layer_stack.{i}." for i in range(12, 16))
        expected = {k for k in gains if k.startswith(prefix)}
        if not original_scales or len(expected) != 44 or expected != set(base_tail):
            raise ValueError("Mixed speech needs the four original encoder blocks and a gated decoder")
        base = load_projection_codes(calibration, base_tail)
        original_scales.update({guide.model.get_parameter(k).data_ptr(): base[k][1] for k in base_tail})
    w = SpeechWriter(stream, fitted, encoder_bits, original_scales=original_scales)
    w.raw(np.cumsum([0, *map(len, words)], dtype="<u4").tobytes())
    w.raw(b"".join(words))
    w.vector(cmvn.means)
    w.vector(cmvn.inverse_std_variences)
    w.vector(filterbank())
    front = encoder.input_preprocessor
    for conv in (front.conv[0], front.conv[2]):
        w.small(conv.weight)
        w.vector(conv.bias)
    w.projection(front.out)
    for i, layer in enumerate(encoder.layer_stack, 1):
        w.encoder(layer)
        print("Encoder", i, stream.tell(), flush=True)
    w.bits = 4
    w.projection(decoder.tgt_word_emb)
    for i, layer in enumerate(decoder.layer_stack, 1):
        w.decoder(layer)
        print("Decoder", i, stream.tell(), flush=True)
    w.norm(decoder.layer_norm_out)
    if fitted:
        raise ValueError("Calibration contains layers outside the mobile AED")
    if attention is not None:
        w.attention_residuals(attention, dim, layout)
    if switch is not None:
        if (attention is None and not w.mixed_scales) or len(encoder.layer_stack) != 16 or dim != 1280:
            raise ValueError("The speech gate requires a conditional update after layer 12")
        w.write_mixed_scales(delta=mixed_scale_delta)
        for tensor in switch:
            w.vector(tensor)
    size = stream.tell()
    stream.seek(0)
    if base_tail is not None:
        version = 8 if mixed_scale_delta else 6
    elif w.mixed_scales:
        version = 5
    elif layout == "acoustic":
        version = 4
    elif switch is not None:
        version = 3
    else:
        version = 2 if attention is not None else 1
    stream.write(struct.pack("<4s11IQ", b"SYAD", version, vocab, dim, heads, len(encoder.layer_stack),
                             len(decoder.layer_stack), kernel, decoder.sos_id, decoder.eos_id, encoder_bits,
                             sum(map(len, words)), size))
    print("Exported", size, "bytes", flush=True)


@torch.inference_mode()
def export(args):
    torch.set_num_threads(1)
    if args.base_package:
        state = torch.load(args.vectors, map_location="cpu", weights_only=True, mmap=True)
        tmp = args.out.with_suffix(".partial")
        with tmp.open("wb") as stream, args.base_package.open("rb") as primary:
            if args.english_overlay:
                gate = torch.load(args.switch_gate, map_location="cpu", weights_only=True)
                recovery = None
                if args.recovery_source:
                    original = FireRedAcoustics(args.recovery_source, torch.device("cpu"))
                    recovery = original.model.ctc.ctc_lo
                reply = reply_gate = None
                if args.reply_vectors:
                    reply = torch.load(args.reply_vectors, map_location="cpu", weights_only=True, mmap=True)
                    reply_gate = torch.load(args.reply_gate, map_location="cpu", weights_only=True)
                write_english_overlay(stream, primary, state, gate, recovery, reply=reply, reply_gate=reply_gate)
            else:
                write_audio_context(stream, primary, state, acoustic_switch(args.switch_gate, state["spec"]))
        os.replace(tmp, args.out)
        return
    guide = FireRedAcoustics(args.source, torch.device("cpu" if args.cpu_bfloat16 else "cuda"))
    if args.cpu_bfloat16:
        # The mobile calibration rounded the source weights to BF16 before restoring fitted vectors.
        guide.model.bfloat16()
    state = restore_aed_vectors(guide.model, args.vectors, args.calibration) or {}
    switch = acoustic_switch(args.switch_gate, state.get("spec", {}))
    layout = state.get("spec", {}).get("residual_layout", "attention")
    tmp = args.out.with_suffix(".partial")
    with tmp.open("wb") as stream:
        write(stream, guide, args.calibration, args.encoder_bits, state.get("gains"),
              cross=state.get("cross_projections"), token=state.get("token_projection"),
              attention=state.get("attention"), switch=switch, layout=layout,
              base_tail=state["base_tail"] if switch and state["spec"].get("switch_tail") else None,
              mixed_scale_delta=args.mixed_scale_delta)
    os.replace(tmp, args.out)


if __name__ == "__main__":
    p = ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path)
    source.add_argument("--base-package", type=Path, help="Original W4 package used by the frozen audio path")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu-bfloat16", action="store_true",
                   help="Load the original encoder and decoder on CPU at the BF16 training precision")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--vectors", type=Path)
    p.add_argument("--switch-gate", type=Path,
                   help="Activate residuals or alternate decoder scales on mixed Mandarin-English windows")
    p.add_argument("--mixed-scale-delta", action="store_true",
                   help="Export SYAD v8 with lossless int8 differences for alternate W4 scales (default: v6 for a gated tail)")
    p.add_argument("--encoder-bits", type=int, choices=(4, 8), default=4)
    p.add_argument("--english-overlay", action="store_true",
                   help="Add gated English updates to an existing SYAD v8 package")
    p.add_argument("--recovery-source", type=Path,
                   help="FireRed checkpoint providing the optional W4 CTC projection for long Han-only speech")
    p.add_argument("--reply-vectors", type=Path, help="English encoder updates for isolated short replies")
    p.add_argument("--reply-gate", type=Path, help="Calibrated short-reply classifier on layer 12 means")
    opts = p.parse_args()
    if opts.recovery_source and not opts.english_overlay:
        p.error("--recovery-source requires --english-overlay")
    if (opts.reply_vectors or opts.reply_gate) and not (opts.english_overlay and opts.reply_vectors and opts.reply_gate):
        p.error("Use --reply-vectors with --reply-gate and --english-overlay")
    if opts.english_overlay and not opts.base_package:
        p.error("--english-overlay requires --base-package, --vectors and --switch-gate")
    if opts.mixed_scale_delta and (opts.base_package or not opts.switch_gate or not opts.vectors):
        p.error("--mixed-scale-delta requires --source, --vectors and --switch-gate")
    if opts.base_package and (not opts.vectors or not opts.switch_gate or opts.encoder_bits != 4 or opts.calibration):
        p.error("Use --base-package with --vectors and --switch-gate. The original package is already calibrated")
    if opts.encoder_bits == 8 and (opts.calibration or opts.vectors):
        p.error("Four-bit calibration requires a four-bit encoder")
    export(opts)
