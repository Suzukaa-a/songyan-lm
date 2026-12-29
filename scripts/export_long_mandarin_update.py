#!/usr/bin/env python3
"""Install a long-Mandarin update in the original reader or standalone speech decoder.

Usage: python scripts/export_long_mandarin_update.py --reader reader --checkpoint step_001200.pt \
       --base mobile/mandarin.symr --out updated/mandarin.symr
"""
import argparse
import io
from pathlib import Path
import shutil
import struct

import torch

from export_mandarin_reader import write_delta
from export_mobile import Writer
from songyan_omni.mandarin import reader_precision
from songyan_omni.tokenizer import BYTE_OFFSET


def export(base, reader, checkpoint, out):
    data = torch.load(checkpoint, weights_only=True, map_location="cpu")
    spec = data["spec"]
    with base.open("rb") as source:
        header = bytearray(source.read(192))
        magic, version, vocab, dim, layers, heads, kv_heads = struct.unpack_from("<4s6I", header)
        step, size = struct.unpack_from("<IQ", header, 60)
        bits, = struct.unpack_from("<I", header, 88)
        standalone = magic == b"SYDR"
        primary, = struct.unpack_from("<I", header, 128 if standalone else 144)
        if (version != 2 or primary != 32768 or vocab <= primary or size != base.stat().st_size or
                bits not in (4, 8) or not standalone and (magic != b"SYNR" or step or bits != 8)):
            raise ValueError("Select a standalone dictation decoder or the original bilingual INT8 reader")
        if (spec["quantization"] != reader_precision(8, bits) or spec["emissions"] + BYTE_OFFSET != primary or
                spec["encoder_lora_active"] or spec["encoder_window_mode"] != "noncausal_104" or
                spec["speech_text_ffn_dim"] != 0 or spec.get("qat") != "activations"):
            raise ValueError("Select a compatible Mandarin-only decoder update")
        cfg = argparse.Namespace(d_model=dim, n_layers=layers, n_heads=heads, n_kv_heads=kv_heads)
        buf = io.BytesIO()
        write_delta(Writer(buf, {}, 8), data, cfg, reader, long_only=True)
        extra = buf.getbuffer()[128:]
        if step:
            # The standalone format stores exactly one optional long-form update at EOF.
            size -= len(extra)
            source.seek(max(0, size))
            if size < len(header) or source.read(8) != extra[:8]:
                raise ValueError("Select a standalone long-form update of the same rank")
            source.seek(len(header))
        struct.pack_into("<IQ", header, 60, data["step"], size + len(extra))
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".partial")
        with partial.open("wb") as target:
            target.write(header)
            shutil.copyfileobj(source, target, length=2**20)
            target.seek(size)
            target.write(extra)
        partial.replace(out)
    print("Step", data["step"], "adapter bytes", len(extra), "total", out.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "reader", "checkpoint", "out"):
        parser.add_argument("--"+arg, required=True, type=Path)
    export(**vars(parser.parse_args()))
