#!/usr/bin/env python3
"""Pack a gated English speech model for the Songyan native runtime.

Usage: python scripts/export_attention_english.py --model experts/cohere2nano --gate localGate/step_003000.pt \
    --packed durationM1000 --out attentionEnglish
"""
from argparse import ArgumentParser
from pathlib import Path
import re
import struct

import numpy as np
import torch

from export_english_expert import gate_weights
from export_mobile import Writer
from train_speech_bridge import REVISION


def piece_table(tokenizer):
    ids = set(tokenizer.all_special_ids)
    pieces = []
    for i in range(len(tokenizer)):
        piece = tokenizer.convert_ids_to_tokens(i)
        if i in ids:
            value = b""
        elif re.fullmatch(r"<0x[0-9a-fA-F]{2}>", piece):
            value = bytes([int(piece[3:5], 16)])
        else:
            value = piece.replace("▁", " ").encode()
        pieces.append(value)
    return pieces


def load_readout(path, encoder):
    from songyan_omni.speech_bridge import SpeechBridge
    state = torch.load(path, map_location="cpu", weights_only=True)
    spec = state["spec"]
    if (spec["width"], spec["layers"], spec["teacher_dim"], spec["revision"], spec["input_depths"]) != (
            320, 4, 768, REVISION, (16, 32, 50, 70)) or not 1 <= spec.get("retain", 0) <= len(encoder.layers):
        raise ValueError("Expected a four-layer speech bridge with the pretrained English suffix")
    bridge = SpeechBridge(320, 4, retain=spec["retain"])
    bridge.load_state_dict(state["model"])
    encoder.layers = encoder.layers[-bridge.retain:]
    return bridge.eval()


def write_long_attention(dst, model, checkpoint):
    from train_english_distillation import TEACHER_REVISION, paths

    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    spec = state["spec"]
    if (spec["revision"],spec["teacher_revision"],spec["rank"],spec["encoder_layers"],spec["decoder_layers"]) != (
            REVISION,TEACHER_REVISION,12,24,4):
        raise ValueError("Expected the long English speech update for the full 24-layer encoder")
    indices = {key:i for i,key in enumerate(spec["paths"])}
    if set(indices) != {name+".weight" for name in paths(model)}:
        raise ValueError("The adaptation must cover the final twelve attention blocks and the decoder")

    def attention(prefix):
        for part in ("q_proj","k_proj","v_proj","o_proj"):
            path = prefix+"."+part
            i = indices[path+".weight"]
            layer = model.get_submodule(path)
            a = state["model"][f"updates.{i}.a"]
            b = state["model"][f"updates.{i}.b"]
            if a.shape != (12,layer.in_features) or b.shape != (layer.out_features,12):
                raise ValueError("Incompatible low-rank attention weights")
            dst.matrix(a,8)
            # Storing each basis vector in a row avoids padding twelve values
            # to a hardware vector width for every output channel.
            dst.matrix(b.T.contiguous(),8)

    for i in range(12,24):
        attention(f"encoder.layers.{i}.self_attn")
    for i in range(4):
        attention(f"decoder.layers.{i}.self_attn")
        attention(f"decoder.layers.{i}.encoder_attn")
    print("English long speech",state["step"],"layers",len(indices),"rank",spec["rank"],flush=True)


def write_body(dst, model, processor, bridge=None, keyboard=None):
    enc, dec = model.encoder, model.decoder
    inner = enc.layers[0].feed_forward1.gate_proj.out_features
    if not (1 <= len(enc.layers) <= 24 and 0 < inner <= 2304 and inner % 32 == 0):
        raise ValueError("Unsupported acoustic encoder dimensions")
    if len(dec.layers) != 4 or dec.embed_tokens.weight.shape != (16384, 1024):
        raise ValueError("Expected the 4-layer transcription decoder")
    request = processor.apply_transcription_request([np.zeros(16000, np.float32)], language="en")
    prompt = request.decoder_input_ids[0].tolist()
    if len(prompt) != 6 or processor.tokenizer.eos_token_id != 3:
        raise ValueError("Unexpected English transcription prompt")
    pieces = piece_table(processor.tokenizer)
    if len(pieces) != 16384:
        raise ValueError("Expected the transcription vocabulary")
    embedding = dec.embed_tokens.weight
    if keyboard is None:
        dst.raw(struct.pack("<7I", inner, *prompt))
        dst.raw(np.cumsum([0, *map(len, pieces)], dtype="<u4").tobytes())
        dst.raw(b"".join(pieces))
    else:
        from songyan_omni.english_rows import keyboard_paths
        kept, prompt, paths = keyboard_paths(keyboard[0], pieces, keyboard[1], prompt)
        dst.raw(struct.pack("<8I", inner, *prompt, len(kept)))
        dst.raw(np.cumsum([0, *map(len, paths)], dtype="<u4").tobytes())
        dst.raw(np.asarray([i for path in paths for i in path], dtype="<u2").tobytes())
        embedding = embedding[kept]
        print("English acoustic rows",len(kept),"mapped to",keyboard[0].vocab_size,
              "keyboard pieces","longest",max(map(len,paths)),flush=True)

    def linear(layer, *, bits=None):
        dst.matrix(layer.weight.flatten(1), bits)
        if layer.bias is not None:
            dst.array(layer.bias)

    def depthwise(layer):
        dst.array(layer.weight.flatten(1).T.contiguous())
        dst.array(layer.bias)

    def ffn(layer):
        for proj in (layer.gate_proj, layer.up_proj, layer.down_proj):
            linear(proj)

    def attention(layer):
        dst.array(layer.q_norm.weight)
        dst.array(layer.k_norm.weight)
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
            linear(proj)

    if bridge is None:
        dst.array(processor.feature_extractor.mel_filters)
        front = enc.subsampler
        depthwise(front.layers[0])
        for i in (2, 5):
            depthwise(front.layers[i])
            linear(front.layers[i+1], bits=8)
        linear(front.linear, bits=8)
    else:
        def normalized(module):
            dst.array(module[0].weight)
            dst.array(module[0].bias)
            linear(module[1], bits=8)

        for projection in bridge.projections:
            normalized(projection)
        for block in bridge.body:
            dst.array(block.pre.weight)
            dst.array(block.pre.bias)
            depthwise(block.local)
            normalized(block.query)
            linear(block.out, bits=8)
            normalized(block.ff)
            linear(block.ff[3], bits=8)
        normalized(bridge.refine)
        dst.array(bridge.norm.weight * bridge.scale)
        dst.array(bridge.center)
    for layer in enc.layers:
        dst.array(layer.norm_feed_forward1.weight)
        ffn(layer.feed_forward1)
        dst.array(layer.norm_self_att.weight)
        attention(layer.self_attn)
        dst.array(layer.norm_conv.weight)
        conv = layer.conv
        linear(conv.pointwise_conv1, bits=8)
        depth = conv.depthwise_conv
        bn = conv.norm
        gain = bn.weight.float() / torch.sqrt(bn.running_var.float()+bn.eps)
        dst.array((depth.weight[:, 0].float()*gain[:, None]).T.contiguous())
        dst.array((depth.bias.float()-bn.running_mean.float())*gain+bn.bias.float())
        linear(conv.pointwise_conv2, bits=8)
        dst.array(layer.norm_feed_forward2.weight)
        ffn(layer.feed_forward2)
    dst.array(enc.out_norm.weight)
    linear(model.multi_modal_projector.linear)
    # Keep the shared input and output embeddings in one row-addressable matrix.
    dst.matrix(embedding, 8)
    for layer in dec.layers:
        dst.array(layer.input_layernorm.weight)
        attention(layer.self_attn)
        dst.array(layer.post_attention_layernorm.weight)
        attention(layer.encoder_attn)
        dst.array(layer.final_layernorm.weight)
        ffn(layer.mlp)
    dst.array(dec.norm.weight)
    return inner


@torch.inference_mode()
def export(args):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    torch.set_num_threads(3)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if args.compact:
        from train_speech_bridge import TranscriptionGuide
        from train_compact_conformer import recovered
        torch.set_float32_matmul_precision("high")
        guide = TranscriptionGuide(args.model)
        guide.net.model.encoder = recovered(guide, args.compact, args.books)
        net = guide.net.cpu()
    else:
        net = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16).eval()
    if net.config.model_type != "cohere_asr_v2" or net.proj_out.weight.data_ptr() != net.model.decoder.embed_tokens.weight.data_ptr():
        raise ValueError("Expected the tied transcription readout")
    if getattr(args,"distilled",None):
        from train_english_distillation import restore_branch
        restore_branch(net.model,args.distilled)
    bridge = load_readout(args.shared_readout, net.model.encoder) if args.shared_readout else None
    keyboard = None
    if getattr(args,"tokenizer",None):
        from export_speech_tier import vocabulary
        from songyan_omni.english_rows import frequencies
        from songyan_omni.tokenizer import SongyanUnifiedTokenizer
        tok = SongyanUnifiedTokenizer.load(args.tokenizer)
        with (args.packed/"keyboard.sym").open("rb") as source:
            source.seek(128)
            vocabulary(source,tok)
        counts,n = frequencies(args.search,REVISION)
        keyboard = tok,counts
        print("English training recordings",n,flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/"english.syen"
    temp = path.with_suffix(".partial")
    with temp.open("w+b") as f, (args.packed/"english.syen").open("rb") as base:
        header = bytearray(base.read(128))
        if header[:4] != b"SYNE" or struct.unpack_from("<I", header, 8)[0] != 24576:
            raise ValueError("Expected the mobile English branch paired to the keyboard")
        dst = Writer(f, {}, args.bits)
        step = gate_weights(dst, args.gate)
        size = f.tell()-128
        f.seek(128)
        if f.read(size) != base.read(size):
            raise ValueError("The training gate differs from the existing English branch")
        inner = write_body(dst, net.model, processor, bridge, keyboard)
        depth = len(net.model.encoder.layers)
        long_update = getattr(args,"long_update",None)
        if long_update:
            write_long_attention(dst,net.model,long_update)
        struct.pack_into("<I", header, 4, 6 if keyboard else 5 if long_update else 4 if bridge else 3)
        struct.pack_into("<IQ", header, 60, step, f.tell())
        struct.pack_into("<3I", header, 88, args.bits, depth, 768)
        f.seek(0)
        f.write(header)
    temp.replace(path)
    credit = ("Cohere Labs, Cohere Transcribe 2.0 Nano\n"
              f"https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/{REVISION}\n"
              "Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0\n"
              "Songyan conversion for English speech with a learned language gate, "
              "integer weights, fused convolution normalization, and no alignment head.\n")
    if args.compact:
        credit += "The acoustic encoder uses a reduced feed-forward width and restored low-rank updates.\n"
    if long_update:
        credit += "Optional rank-12 English attention update for speech of at least 15 seconds.\n"
    if keyboard:
        credit += "English acoustic symbols emit sequences of IDs from the shared keyboard vocabulary.\n"
    if getattr(args,"distilled",None) or long_update:
        credit += ("English speech distillation from Cohere Transcribe 2.0.\n"
                   "https://huggingface.co/CohereLabs/cohere-transcribe-2.0\n")
    if bridge:
        credit += f"Shared multilingual speech features with the final {bridge.retain} acoustic layers.\n"
    (args.out/"english.CREDITS").write_text(credit)
    print("Transcription", path, path.stat().st_size, "bytes", "gate", step, "bits", args.bits,
          "encoder", depth, "ffn", inner, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("model", "gate", "packed", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--bits", type=int, choices=[4,8], default=4)
    branch = p.add_mutually_exclusive_group()
    branch.add_argument("--compact", type=Path)
    branch.add_argument("--shared-readout", type=Path)
    branch.add_argument("--distilled", type=Path, help="Fold the English ASR teacher updates before quantizing")
    branch.add_argument("--long-update",type=Path,help="Use the independent Q8 update only on long speech")
    p.add_argument("--books", type=Path)
    p.add_argument("--tokenizer", type=Path, help="Compile emissions to the paired keyboard vocabulary")
    p.add_argument("--search", type=Path, help="Training search for observed non-ASCII spellings")
    opts = p.parse_args()
    if bool(opts.tokenizer) != bool(opts.search) or (opts.tokenizer and not opts.long_update):
        p.error("Direct keyboard output requires --tokenizer, --search and --long-update")
    if bool(opts.compact) != bool(opts.books):
        p.error("Reduced encoders require both --compact and --books")
    export(opts)
