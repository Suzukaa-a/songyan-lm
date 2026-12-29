#!/usr/bin/env python3
"""Re-export a mobile CTC encoder while preserving the trained routing and keyboard.

Usage: python scripts/export_acoustic_transfer.py --packed durationM1000 --base sense_small \
    --source experts/funCTC --pool pool --out transferM --range 1 50 --mix .25
"""
from argparse import ArgumentParser
import io
import json
from pathlib import Path
import shutil
import struct

import torch

from export_ctc_mobile import write_encoder, write_conversation_expert
from export_mobile import Writer
from songyan_omni.acoustic_blend import from_factors, layer_index, source_weights
from songyan_omni.attention_adaptation import fold_acoustic
from songyan_omni.acoustic_vocabulary import readout_rows, source_pieces
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


class MixedWriter(Writer):
    """Store calibrated projections exactly once. Requantizing them can change the group scales."""

    def __init__(self, out, weights, projections):
        super().__init__(out, weights, 8)
        self.projections = projections

    def matrix(self, name, bits=None):
        if isinstance(name, str) and name in self.projections:
            from songyan_omni.acoustic_quant import pack_group32
            codes, scales = self.projections[name]
            self.raw(pack_group32(codes).contiguous().numpy().tobytes())
            self.raw(scales.contiguous().numpy().astype("<f2", copy=False).tobytes())
        else:
            super().matrix(name, bits)


def prefix(out, weights, header, args, rows, *, span=None, projections=None):
    layout = header[128:144]
    if span is not None:
        layout += struct.pack("<2I", *span)
        header = bytearray(header)
        struct.pack_into("<I", header, 88, 4)
    writer = MixedWriter(out, weights, projections or {})
    writer.raw(layout)
    write_encoder(writer,args.base,rows,itn=False)
    stop = out.tell()
    out.seek(0)
    out.write(header[:128])
    out.seek(stop)
    return stop


def matches(stream, reference):
    stream.seek(0)
    reference.seek(0)
    pos = 0
    while chunk := stream.read(1<<20):
        check = reference.read(len(chunk))
        if check != chunk:
            diff = next((i for i,(a,b) in enumerate(zip(chunk,check)) if a!=b),len(check))
            raise ValueError(f"Original encoder differs at byte {pos+diff}. Check the base, vocabulary and quantization.")
        pos += len(chunk)
    return pos


def apply_transfer_update(weights, args, *, prefix=""):
    if not args.update:
        return
    checkpoint = torch.load(args.update, map_location="cpu", weights_only=True)
    spec = checkpoint["spec"]
    if args.learned or tuple(spec["transfer"]) != (*args.range, args.mix):
        raise ValueError("The acoustic update requires its original base mixture")
    if getattr(args, "feed_only", False):
        for i, key in enumerate(spec["paths"]):
            if ".feed_forward." not in key:
                checkpoint["model"][f"updates.{i}.b"].zero_()
    fold_acoustic(weights, {"paths": spec["paths"], "adapter": checkpoint["model"]}, prefix=prefix)
    print("Applied transfer", checkpoint["step"], "rank", spec["rank"], flush=True)
    return checkpoint


def write_routes(old, out, weights, args, update):
    """Reproduce the original route at the end of the file before replacing just those factors."""
    duration = getattr(args, "tuned_duration", None)
    conversation = getattr(args, "tuned_conversation", None)
    path = duration or conversation or args.update
    settings = json.loads((path.parent/"config.json").read_text())
    gate_file, expert = map(Path, settings["frozen_route"])
    if duration or conversation:
        spec = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["spec"]
        branch,parent = ("duration", settings["duration"]) if duration else ("conversation", str(expert))
        if (spec.get("branch") != branch or spec["parent"] != parent or
                tuple(spec["transfer"]) != (*args.range, args.mix)):
            raise ValueError("The acoustic expert needs its original branch and encoder weights")
    gate = torch.load(gate_file, map_location="cpu", weights_only=True)

    def suffix(subtract, replacement=None, dialogue=None):
        buf = io.BytesIO()
        writer = Writer(buf, weights, 8)
        write_conversation_expert(writer, gate, dialogue or expert, Path(settings["base"]),
                                  duration=replacement or Path(settings["duration"]), subtract=subtract)
        return buf.getvalue()[128:]

    expected = suffix(None)
    count = old.tell()
    offset = old.seek(0, 2) - len(expected)
    old.seek(offset)
    if offset < count or old.read() != expected:
        raise ValueError("The packed speech router, duration weights or dialogue expert differ from training")
    old.seek(count)
    out.write(old.read(offset - count))
    out.write(suffix(update, duration, conversation))


def merge_readout(weight, rows, readout):
    # Row zero is the CTC blank. Preserve the source rows outside the mobile inventory.
    ids = torch.tensor([source for source, _ in rows], device=weight.device)
    head = weight.float()
    merged = torch.addmm(head.index_select(0, ids), readout["b"], readout["a"])
    return head.index_copy(0, ids, merged)


@torch.no_grad()
def export(args, *, span=None, projections=None, readout=None):
    torch.set_num_threads(4)
    target = source_weights(args.source)
    original = torch.load(args.base/"model.pt",weights_only=True,map_location="cpu",mmap=True)
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    rows = readout_rows(tok,source_pieces(json.loads((args.pool/"sense_tokens.json").read_text())))
    original_audio = args.packed/"audio.syma"
    with original_audio.open("rb") as old:
        header = old.read(192)
        if (struct.unpack_from("<4sII",header)!=(b"SYNA",5,24576) or
                struct.unpack_from("<II",header,88)!=(8,70) or
                struct.unpack_from("<I",header,128)[0]!=len(rows)):
            raise ValueError("Expected the Q8 70-layer CTC encoder and its paired vocabulary")
        # Joining an encoder to the wrong exported tensors can silently offset all routing weights.
        with io.BytesIO() as plain:
            prefix(plain,original,header,args,rows)
            boundary = matches(plain,old)
        print("Original Q8 encoder reproduced",boundary,"bytes",flush=True)
        changes = 0
        saved = torch.load(args.learned, weights_only=True, map_location="cpu") if args.learned else None
        lo,hi = (saved["spec"]["start"],saved["spec"]["stop"]) if saved else args.range
        for key, other in target.items():
            if lo <= layer_index(key) < hi:
                name = "encoder."+key
                base = original[name]
                original[name] = (from_factors(key,base,other,saved) if saved
                                  else torch.lerp(base,other.to(base),args.mix))
                changes += 1
        if readout is not None:
            key = "ctc.ctc_lo.weight"
            original[key] = merge_readout(original[key], rows, readout)
        update = apply_transfer_update(original, args, prefix="encoder.")
        args.out.mkdir(parents=True,exist_ok=False)
        with (args.out/"audio.syma").open("wb") as f:
            end = prefix(f,original,header,args,rows,span=span,projections=projections)
            if span is None and end != boundary:
                raise ValueError("The acoustic layout changed")
            if span is not None and len(projections)!=4*(span[1]-span[0]):
                raise ValueError("Each acoustic block needs four calibrated projections")
            replace = (getattr(args, "hold_conversation", False) or getattr(args, "tuned_duration", None)
                       or getattr(args, "tuned_conversation", None))
            if replace:
                write_routes(old, f, original, args, update)
            else:
                shutil.copyfileobj(old,f,1<<20)
            total = f.tell()
            if span is not None or replace:
                f.seek(64)
                f.write(struct.pack("<Q",total))
            print("Folded",args.range,args.mix,changes,"four-bit span",span,"bytes",total,flush=True)
    english = args.english or args.packed/"english.syen"
    with english.open("rb") as f:
        speech_header = f.read(128)
    if (speech_header[:4] != b"SYNE" or speech_header[8:16] != header[8:16] or
            speech_header[72:88] != header[72:88]):
        raise ValueError("Choose the English branch exported for the same keyboard")
    for path in (args.packed/"keyboard.sym", english):
        (args.out/path.name).symlink_to(path.resolve(strict=True))
    for path in (args.packed/"MODEL_LICENSE", english.with_name("english.CREDITS")):
        if path.is_file():
            shutil.copyfile(path, args.out/path.name)
    if (args.packed/"NOTICE").is_file():
        notice = (args.packed/"NOTICE").read_text().rstrip() + "\n\n"
        notice += ("Includes adapted acoustic weights from FunAudioLLM/Fun-ASR-Nano-2512.\n"
                   "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/8da0d9c86df39225e1cc0a54a056114da0292499\n"
                   "Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0\n"
                   f"Interpolated layers {lo} through {hi-1} into the shared encoder and quantized the result.\n")
        if getattr(args, "tuned_duration", None):
            notice += "The duration-dependent acoustic factors were adapted on long recordings.\n"
        if getattr(args, "tuned_conversation", None):
            notice += "The conversation expert was adapted on intact bilingual turns.\n"
        if args.update:
            notice += "Additional supervised acoustic adaptation on bilingual speech and uncut recordings.\n"
        (args.out/"NOTICE").write_text(notice)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("packed","base","source","pool","out"):
        p.add_argument("--"+key,type=Path,required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--range",nargs=2,type=int)
    mode.add_argument("--learned",type=Path)
    p.add_argument("--mix",type=float)
    p.add_argument("--english",type=Path)
    p.add_argument("--update",type=Path,help="Fold the supervised bilingual update before quantization")
    route = p.add_mutually_exclusive_group()
    route.add_argument("--tuned-duration",type=Path,help="Replace only the trained duration factors")
    route.add_argument("--tuned-conversation",type=Path,help="Replace only the trained conversation factors")
    p.add_argument("--feed-only", action="store_true", help="Fold only the feed-forward projections")
    p.add_argument("--hold-conversation", action="store_true",
                   help="Weight the update by one minus the existing local conversation score")
    opts = p.parse_args()
    if (opts.tuned_duration or opts.tuned_conversation) and (opts.update or opts.learned):
        p.error("The routed expert was trained on the unmodified encoder mixture")
    if (opts.hold_conversation or opts.feed_only) and not opts.update:
        p.error("Provide the supervised transfer checkpoint with --update")
    if opts.range and (not 0 <= opts.range[0] < opts.range[1] <= 70 or opts.mix is None or not 0. <= opts.mix <= 1.):
        p.error("Use an acoustic interval in [0,70] and a mixture in [0,1].")
    export(opts)
