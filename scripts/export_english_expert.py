#!/usr/bin/env python3
"""Pack the optional English encoder and switch for an existing mobile ASR pair.

Usage: python scripts/export_english_expert.py --parakeet DIR --fastconformer MODEL.nemo \
    --gate localGate/step_003000.pt --audio styleRouteM/audio.syma --out DIR
"""
from argparse import ArgumentParser
from pathlib import Path
import struct

import numpy as np
import torch

from compare_english_acoustics import load
from export_mobile import Writer
from songyan_omni.english_expert import adapted


SHARED_CREDIT = """NVIDIA Parakeet CTC 0.6B English preprocessing configuration
https://huggingface.co/nvidia/parakeet-ctc-0.6b/tree/ad09ba1cc62743fbc9814de5d2016fca9096485a
Creative Commons Attribution 4.0 International
https://creativecommons.org/licenses/by/4.0/
Songyan adaptation: converted and quantized acoustic weights, folded normalization,
added a trained language gate and mapped the output back to the keyboard vocabulary.
"""


CREDIT = """NVIDIA FastConformer Large English CTC
https://huggingface.co/nvidia/stt_en_fastconformer_ctc_large/tree/5a84a7a3bee8d9bd414c6719ddfea7bc723e3961
""" + SHARED_CREDIT

DURATION_CREDIT = """NVIDIA and Suno.ai Parakeet TDT-CTC 110M English
https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/tree/431a349f3051ab85c22b9b7a2741b5fe77065665
""" + SHARED_CREDIT


def gate_weights(dst, checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    spec, weights = state["spec"], state["model"]
    if (spec["depth"], spec["hidden"], spec["dim"]) != (10, 128, 512):
        raise ValueError("Expected the layer 10 speech gate with width 128")
    dst.raw(struct.pack("<fI", spec["threshold"], round(16000*spec["min_seconds"])))
    for key in ("norm", "frame", "context", "local", "global_score.0", "global_score.2"):
        w = weights[key+".weight"]
        dst.array(w[:, 0].T.contiguous() if key == "context" else w)
        dst.array(weights[key+".bias"])
    return state["step"]


def write_encoder(dst, model, extractor, words):
    def linear(layer):
        dst.matrix(layer.weight.flatten(1))
        dst.array(layer.bias)

    def norm(layer):
        dst.array(layer.weight)
        dst.array(layer.bias)

    def ffn(layer):
        linear(layer.linear1)
        linear(layer.linear2)

    def depthwise(layer):
        dst.array(layer.weight.flatten(1).T.contiguous())
        dst.array(layer.bias)

    enc = model.encoder
    durations = hasattr(model, "joint")
    if (len(words), model.config.pad_token_id, len(enc.layers), enc.config.hidden_size,
            enc.config.conv_kernel_size, enc.config.num_attention_heads, enc.config.subsampling_conv_channels,
            enc.config.hidden_act, enc.config.scale_input) != (1024, 1024, 17 if durations else 18, 512, 9, 8, 256, "silu", not durations):
        raise ValueError("Expected NVIDIA English FastConformer Large CTC")
    data = [w.replace("▁", " ").encode("ascii") for w in words]
    dst.raw(np.cumsum([0, *map(len, data)], dtype="<u4").tobytes())
    dst.raw(b"".join(data))
    dst.array(extractor.mel_filters)
    front = enc.subsampling.layers
    depthwise(front[0])
    depthwise(front[2])
    linear(front[3])
    depthwise(front[5])
    linear(front[6])
    linear(enc.subsampling.linear)
    for layer in enc.layers:
        norm(layer.norm_feed_forward1)
        ffn(layer.feed_forward1)
        norm(layer.norm_self_att)
        attn = layer.self_attn
        qkv = (attn.q_proj, attn.k_proj, attn.v_proj)
        dst.matrix(torch.cat([m.weight for m in qkv]))
        dst.array(torch.cat([m.bias for m in qkv]))
        dst.matrix(attn.relative_k_proj.weight)
        dst.array(attn.bias_u)
        dst.array(attn.bias_v)
        linear(attn.o_proj)
        norm(layer.norm_conv)
        linear(layer.conv.pointwise_conv1)
        conv, bn = layer.conv.depthwise_conv, layer.conv.norm
        gain = bn.weight/torch.sqrt(bn.running_var+bn.eps)
        dst.array((conv.weight[:, 0]*gain[:, None]).T.contiguous())
        dst.array((conv.bias-bn.running_mean)*gain + bn.bias)
        linear(layer.conv.pointwise_conv2)
        norm(layer.norm_feed_forward2)
        ffn(layer.feed_forward2)
        norm(layer.norm_out)
    if durations:
        dec = model.decoder
        if (model.config.blank_token_id != len(words) or dec.lstm.num_layers != 1
                or dec.lstm.hidden_size != 640 or tuple(model.config.durations) != (0, 1, 2, 3, 4)
                or model.config.hidden_act != "relu" or model.config.max_symbols_per_step != 10):
            raise ValueError("Expected a single-layer duration decoder with five duration choices")
        # Each token has a fixed contribution to all four LSTM gates. Fold it
        # before quantization so a mobile token needs only one recurrent GEMV.
        dst.matrix(torch.nn.functional.linear(dec.embedding.weight, dec.lstm.weight_ih_l0,
                                              dec.lstm.bias_ih_l0))
        dst.matrix(dec.lstm.weight_hh_l0)
        dst.array(dec.lstm.bias_hh_l0)
        linear(dec.decoder_projector)
        linear(model.encoder_projector)
        linear(model.joint.head)
    else:
        linear(model.ctc_head)


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    bundle = load(args.parakeet, args.fastconformer, durations=args.durations)
    if args.update:
        bundle = adapted(bundle, args.update)
    bundle[0].cpu()
    args.out.mkdir(exist_ok=True, parents=True)
    with args.audio.open("rb") as f:
        header = bytearray(f.read(128))
    if header[:8] != b"SYNA\x05\x00\x00\x00" or struct.unpack_from("<I", header, 8)[0] != 24576:
        raise ValueError("Expected a mobile CTC file with the unified vocabulary")
    output = args.out/"english.syen"
    temp = output.with_suffix(".partial")
    with temp.open("wb") as f:
        dst = Writer(f, {}, 8)
        step = gate_weights(dst, args.gate)
        write_encoder(dst, *bundle)
        struct.pack_into("<4sI", header, 0, b"SYNE", 2 if args.durations else 1)
        struct.pack_into("<IQ", header, 60, step, f.tell())
        struct.pack_into("<3I", header, 88, 8, len(bundle[0].encoder.layers), 512)
        f.seek(0)
        f.write(header)
    temp.replace(output)
    note = (DURATION_CREDIT if args.durations else CREDIT) + ("Additional fine-tuning on English training speech.\n" if args.update else "")
    (args.out/"english.CREDITS").write_text(note)
    print("English mobile bytes", output.stat().st_size, "gate", step, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("parakeet", "fastconformer", "gate", "audio", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--update", type=Path)
    p.add_argument("--durations", action="store_true", help="Pack the 17-layer Parakeet TDT model")
    run(p.parse_args())
