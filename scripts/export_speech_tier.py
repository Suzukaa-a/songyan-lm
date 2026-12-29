#!/usr/bin/env python3
"""Export another keyboard size with the same independent, frame-routed speech model.

Usage: python scripts/export_speech_tier.py --keyboard smallTyping/keyboard.pt \
    --tokenizer smallTyping/tokenizer.json --speech transferM --english attentionEnglish/english.syen --out linkedS
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import shutil
import struct
import uuid

import numpy as np
import torch

from export_mobile import Writer, write_keyboard
from songyan_omni.aligned import supported_text_rows
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_moe import UnifiedMoEConfig


def vocabulary(source, tok):
    offsets = np.cumsum([0, *map(len, tok.id_to_bytes)], dtype="<u4")
    allowed = supported_text_rows(tok).numpy().astype("u1")
    if tok.text_only_ascii:
        allowed[list(tok.text_only_ascii)] |= 2
    for table in (offsets.tobytes(), b"".join(tok.id_to_bytes), allowed.tobytes()):
        if source.read(len(table)) != table:
            raise ValueError("Speech and keyboard must use the same pieces and output rules")
        source.seek(-len(table) % 64, os.SEEK_CUR)


def check(source, tag, versions, parent):
    h = source.read(128)
    magic,version,vocab = struct.unpack_from("<4sII",h)
    if (magic!=tag or version not in versions or vocab!=24576 or h[72:88]!=parent[72:88] or
            h[12:16]!=parent[12:16] or struct.unpack_from("<Q",h,64)[0]!=os.fstat(source.fileno()).st_size):
        raise ValueError("Use a matched, complete mobile speech export")
    if tag==b"SYNA":
        mode = struct.unpack_from("<4I",source.read(16))[3]
        if mode & 3 or not mode & 32:
            raise ValueError("A keyboard-conditioned CTC refiner cannot be transferred between keyboard sizes")
        source.seek(128)
    return h


def export(args):
    torch.set_num_threads(3)
    ckpt = torch.load(args.keyboard, map_location="cpu", weights_only=True, mmap=True)
    if getattr(args, "gate_update", None):
        from songyan_omni.ctc_ranking import merge_keyboard
        update = torch.load(args.gate_update,map_location="cpu",weights_only=True)
        if update["spec"].get("quantization") != "w8a8_q8g32_kv" or args.bits != 8:
            raise ValueError("Export a Q8 ranking update with its Q8 keyboard")
        merge_keyboard(ckpt, update)
    if getattr(args, "context_update", None):
        from songyan_omni.ctc_ranking import merge_context_update
        update = torch.load(args.context_update, map_location="cpu", weights_only=True, mmap=True)
        merge_context_update(ckpt["model"], ckpt["spec"]["decoder"], args.gate_update, update)
    cfg = UnifiedMoEConfig(**ckpt["spec"]["decoder"])
    if cfg.cross_stride==0 or cfg.vocab_size!=24576:
        raise ValueError("Use the mobile keyboard with the shared character vocabulary")
    cfg.audio_in_dim=512
    cfg.audio_fusion_layers=(0,0,0,0)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    with (args.speech/"keyboard.sym").open("rb") as src:
        original=src.read(128)
        if original[:4]!=b"SYNM" or struct.unpack_from("<I",original,4)[0] not in (1,3):
            raise ValueError("Use the paired frame-routed keyboard")
        vocabulary(src,tok)
    pair=uuid.uuid4().bytes
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"keyboard.sym").open("w+b") as out:
        dst=Writer(out,ckpt["model"],args.bits)
        write_keyboard(dst,cfg,tok)
        dst.finish(b"SYNM",cfg,ckpt["step"],pair,70)
        out.seek(0)
        header=out.read(128)
    if getattr(args, "keyboard_only", False):
        return
    # Both standalone English formats share the same gate and vocabulary. The
    # reader wired to intermediate speech states belongs to its original model.
    companions = [(args.speech/"audio.syma", b"SYNA", (5,))]
    notices = [args.speech/"NOTICE", args.speech/"MODEL_LICENSE"]
    if args.english:
        companions.append((args.english, b"SYNE", (3, 5, 6)))
        notices.append(args.english.with_name("english.CREDITS"))
    for file, tag, versions in companions:
        with file.open("rb") as src:
            base=check(src,tag,versions,original)
            # Decoder dimensions and pair belong to the new keyboard. Audio,
            # per-frame routes and the English gate keep their original payloads.
            companion=base[:8]+header[8:60]+base[60:72]+pair+base[88:100]+header[100:]
            path=args.out/file.name
            with path.open("xb") as out:
                out.write(companion)
                shutil.copyfileobj(src,out,1<<20)
            print("Shared",path,path.stat().st_size,flush=True)
    for path in notices:
        if path.is_file():
            shutil.copyfile(path,args.out/path.name)
    print("Keyboard",ckpt["step"],cfg.d_model,cfg.n_layers,cfg.top_k,"speech vocabulary",cfg.vocab_size,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--english", type=Path, help="Include the optional English expert")
    for key in ("keyboard","tokenizer","speech","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--gate-update","--ranking-update",type=Path,help="Q8 keyboard update from train_ctc_ranking.py")
    p.add_argument("--context-update",type=Path,help="Dense context update trained on top of --ranking-update")
    p.add_argument("--keyboard-only",action="store_true",help="Score cached acoustic choices without copying the speech towers")
    p.add_argument("--bits",type=int,choices=(4,8),default=8)
    export(p.parse_args())
