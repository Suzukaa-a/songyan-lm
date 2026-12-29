#!/usr/bin/env python3
"""Export the speech-only reader as two read-only maps paired with an existing keyboard.

Usage: python scripts/export_mandarin_reader.py --reader readProjection --keyboard transferM/keyboard.sym --out readM
"""
import argparse
import json
from pathlib import Path
import struct
import uuid

import numpy as np
import torch

from export_mobile import Writer,write_audio,write_decoder
from export_speech_tier import vocabulary
from songyan_omni.mandarin import bilingual_units,load_reader,MAX_EMISSIONS,reader_precision,source_bytes
from songyan_omni.tokenizer import BYTE_OFFSET, SongyanUnifiedTokenizer, VOCAB_SIZE


class CalibratedWriter(Writer):
    def __init__(self,stream,state,reader,scales=None):
        super().__init__(stream,state,4)
        self.directory = reader/"matrices"
        self.scales = scales

    def matrix(self,name,bits=None):
        if bits:
            return super().matrix(name,bits)
        path = self.directory/(name.removesuffix(".weight")+".pt")
        data,scale = torch.load(path,map_location="cpu",weights_only=True)
        n,d = self.weights[name].shape
        if data.shape!=(n,d//2) or scale.shape!=(n,d//32):
            raise ValueError(f"Wrong calibrated shape for {name}")
        if self.scales is not None:
            from songyan_omni.mobile_qat import learned_scales, scale_key
            scale = learned_scales(scale,self.scales["scales."+scale_key(name.removesuffix(".weight"))])
        self.raw(data.numpy().tobytes())
        self.raw(scale.numpy().astype("<f2").tobytes())


def write_style_weights(dst, source, *, interference=False):
    s = torch.load(source,weights_only=True,map_location="cpu")
    spec = s["spec"]
    classes = (["clean", "room", "ambient", "speech"] if interference
               else ["read", "conversation", "dialect", "switch"])
    if (spec["depth"], spec["hidden"], spec["dim"], spec["classes"]) != (10, 128, 512, classes):
        raise ValueError(f"Choose the acoustic prefix classifier for {classes}")
    params = s["model"]
    for key in ("norm","frame","context","head.0","head.2"):
        w = params[key+".weight"]
        dst.array(w[:,0].T.contiguous() if key=="context" else w)
        dst.array(params[key+".bias"])
    return s["step"]


def export_gate(source,parent,path):
    with path.with_suffix(".partial").open("wb") as f:
        step = write_style_weights(Writer(f, {}, 8), source)
        f.seek(0)
        f.write(struct.pack("<4sIII16s",b"SYRG",1,10,step,parent[72:88]))
    path.with_suffix(".partial").replace(path)


def write_delta(dst,data,cfg,reader,*,long_only=False):
    spec = data["spec"]
    rank = spec["rank"]
    if spec["reader"]!=reader.name or spec["decoder_layers"]!=cfg.n_layers or not 1<=rank<=32:
        raise ValueError("The update was trained on a different acoustic branch")
    dst.raw(struct.pack("<4sI",b"SYRL" if long_only else b"SYRA",rank))
    model = data["model"]
    for i in range(cfg.n_layers):
        for j,dim in enumerate((cfg.n_heads*128,cfg.n_kv_heads*128)):
            prefix = f"updates.{2*i+j}."
            a,b = model[prefix+"a"],model[prefix+"b"]
            if a.shape!=(rank,cfg.d_model) or b.shape!=(dim,rank):
                raise ValueError("Expected query and value attention updates in layer order")
            dst.array(a)
            dst.array(b)


def extract_english_gate(branch, parent):
    """Only the trained layer-10 switch is needed with the bilingual reader."""
    # SYNE stores threshold and minimum, normalized frame projection, temporal
    # convolution, local score and two global score layers in 64-byte blocks.
    d, r = 512, 128
    counts = (2, d, d, d*r, r, 5*r, r, r, 1, 2*r*r, r, r, 1)
    size = 128 + sum((count*4+63)//64*64 for count in counts)
    with branch.open("rb") as f:
        data = bytearray(f.read(size))
    if (len(data) != size or data[:4] != b"SYNE" or data[72:88] != parent[72:88] or
            struct.unpack_from("<I",data,4)[0] not in (6,7)):
        raise ValueError("Use the English switch paired with this M keyboard")
    struct.pack_into("<I",data,4,7)
    struct.pack_into("<Q",data,64,size)
    struct.pack_into("<II",data,92,0,0)
    return data


def export(reader,keyboard,out,gate=None,checkpoint=None,margin_scale=1.,*,encoder_bits=4,decoder_bits=4,
           english_from=None):
    if not .25<=margin_scale<=4.:
        raise ValueError("The development margin scale must lie between 0.25 and 4")
    if encoder_bits not in (4,8) or decoder_bits not in (4,8):
        raise ValueError("Select 4 or 8 bits for each Mandarin weight map")
    torch.set_num_threads(4)
    recipe = json.loads((reader/"recipe.json").read_text())
    tok = SongyanUnifiedTokenizer.load(Path(recipe["pool"])/"tokenizer.json")
    with keyboard.open("rb") as f:
        parent = f.read(128)
        if parent[:4]!=b"SYNM" or struct.unpack_from("<II",parent,8)!=(VOCAB_SIZE,512):
            raise ValueError("The Mandarin reader requires the M keyboard")
        vocabulary(f,tok)
    if english_from:
        if len(recipe["units"])+BYTE_OFFSET != 32768 or checkpoint:
            raise ValueError("Start with the 32K Mandarin bank before fitting bilingual updates")
        switch = extract_english_gate(english_from,parent)
        recipe["shared"] = len(recipe["units"])+BYTE_OFFSET
        recipe["units"] = bilingual_units(recipe["units"],source_bytes(Path(recipe["source"])))
        print("Speech rows",recipe["shared"],len(recipe["units"])+BYTE_OFFSET,flush=True)
    net = load_reader(Path(recipe["source"]),recipe["units"],tok)
    dec = net.spec["decoder"]
    layers = len(net.encoder.layers)
    if not VOCAB_SIZE<=dec["vocab_size"]<=MAX_EMISSIONS or (dec["head_dim"],dec["hidden_size"],layers)!=(128,1024,18):
        raise ValueError("Use a calibrated, reduced Mandarin emission bank")
    cfg = argparse.Namespace(vocab_size=dec["vocab_size"],d_model=dec["hidden_size"],
            n_layers=dec["num_hidden_layers"],n_heads=dec["num_attention_heads"],
            n_kv_heads=dec["num_key_value_heads"],rms_norm_eps=dec["rms_norm_eps"],
            rope_theta=dec["rope_theta"],max_seq_len=2048,cross_stride=0,response=0,
            audio_in_dim=896,audio_fusion_layers=(0,0,0,layers-1),
            shared_ffn_dim=dec["intermediate_size"],expert_ffn_dim=0,n_routed_experts=0,top_k=0)
    data = torch.load(checkpoint,map_location="cpu",weights_only=True) if checkpoint else None
    if data and (data["spec"]["quantization"] != reader_precision(encoder_bits,decoder_bits)
                 or data["spec"]["emissions"] != len(recipe["units"])):
        raise ValueError("Export the same acoustic vocabulary and bit widths used in training")
    pair = uuid.uuid4().bytes
    state = net.state_dict()
    out.mkdir(parents=True,exist_ok=True)
    if gate is not None:
        export_gate(gate,parent,out/"mandarin.syrg")
    for magic,name,bits in ((b"SYNR","mandarin.symr",decoder_bits),(b"SYNA","mandarin.syma",encoder_bits)):
        path = out/name
        with path.with_suffix(".partial").open("wb") as f:
            scales = None
            if data and (data["spec"].get("qat") == "joint" or
                         (magic == b"SYNA" and data["spec"].get("qat") == "scales")):
                scales = data["model"]
            dst = CalibratedWriter(f,state,reader,scales) if bits==4 else Writer(f,state,8)
            if magic==b"SYNR":
                dst.raw(parent[72:88]+struct.pack("<If",recipe.get("shared",0),margin_scale-1.))
                pieces = net.tok.paths
                dst.raw(np.cumsum([0,*map(len,pieces)],dtype="<u4").tobytes())
                dst.raw(np.array([t for row in pieces for t in row],dtype="<u2").tobytes())
                write_decoder(dst,cfg)
                if data:
                    write_delta(dst,data,cfg,reader)
            else:
                write_audio(dst,cfg)
            dst.finish(magic,cfg,data["step"] if data else 0,pair,layers)
        path.with_suffix(".partial").replace(path)
    if english_from:
        path = out/"english.syen"
        path.with_suffix(".partial").write_bytes(switch)
        path.with_suffix(".partial").replace(path)
    credit = ("Adapted from Qwen3-ASR-0.6B by the Qwen team.\n"
              "https://huggingface.co/Qwen/Qwen3-ASR-0.6B\n"
              "Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0\n"
              "Songyan uses a reduced speech vocabulary mapped to keyboard tokens, "
              "calibrated integer projections and a separate acoustic encoder.\n")
    if data:
        credit += "The attention projections include supervised low-rank updates.\n"
        if data["spec"].get("qat") in ("scales", "joint"):
            credit += "Quantization-aware training adjusts 32-element weight groups.\n"
    (out/"mandarin.CREDITS").write_text(credit)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reader","keyboard","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--gate",type=Path)
    parser.add_argument("--english-from",type=Path,
                        help="Reuse the M English switch and append English emissions to the Mandarin bank")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--encoder-bits", type=int, choices=(4,8), default=4)
    parser.add_argument("--decoder-bits", type=int, choices=(4,8), default=4)
    parser.add_argument("--margin-scale",type=float,default=1.,
                        help="Reference median token margin divided by the adapted median on the same dev clips")
    args = parser.parse_args()
    export(args.reader,args.keyboard,args.out,args.gate,args.checkpoint,args.margin_scale,
           encoder_bits=args.encoder_bits,decoder_bits=args.decoder_bits,english_from=args.english_from)
