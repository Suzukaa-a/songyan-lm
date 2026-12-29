#!/usr/bin/env python3
"""Measure Fun-ASR-Nano's restored timestamp CTC branch without running its LLM.

Usage: PYTHONPATH=src python scripts/eval_nano_ctc.py --weights DIR --golden DIR --out DIR --per-split 4
"""
from argparse import ArgumentParser
import base64
from pathlib import Path
from time import monotonic

import torch
import yaml

from eval_ctc_refinement import write_predictions
from songyan_omni.golden import load_clips


class TimestampCTC:
    def __init__(self, root):
        from funasr.frontends.wav_frontend import WavFrontend
        from funasr.models.sense_voice.model import SenseVoiceEncoderSmall
        from funasr.models.llm_asr.adaptor import Transformer

        cfg = yaml.safe_load((root/"config.yaml").read_text())
        self.frontend = WavFrontend(**dict(cfg["frontend_conf"], dither=0.))
        self.encoder = SenseVoiceEncoderSmall(input_size=self.frontend.output_size(), **cfg["audio_encoder_conf"])
        self.ctc_decoder = Transformer(**cfg["ctc_decoder_conf"])
        state = torch.load(root/"model.pt", weights_only=True, mmap=True, map_location="cpu")
        for part, module in (("audio_encoder.", self.encoder), ("ctc_decoder.", self.ctc_decoder)):
            module.load_state_dict({k[len(part):]:v for k,v in state.items() if k.startswith(part)}, strict=True)
            module.cuda().eval().requires_grad_(False)
            print(part, sum(p.numel() for p in module.parameters()), flush=True)
        self.w = state["ctc.ctc_lo.weight"].float().cuda()
        self.b = state["ctc.ctc_lo.bias"].float().cuda()
        self.blank = cfg["ctc_conf"].get("blank_id", len(self.b)-1)
        with (root/"multilingual.tiktoken").open("rb") as f:
            self.pieces = {int(i):base64.b64decode(data) for data,i in (line.split() for line in f if line.strip())}
        print("CTC classes", len(self.b), "blank", self.blank, "text", len(self.pieces), flush=True)

    def encode(self, waves):
        from torch.nn.utils.rnn import pad_sequence
        samples = pad_sequence([torch.as_tensor(w) for w in waves], batch_first=True)
        x, lengths = self.frontend(samples, torch.tensor(list(map(len, waves))))
        audio, lens = self.encoder(x.cuda(), lengths.cuda())[:2]
        if isinstance(audio, tuple):
            audio = audio[0]
        hidden, sizes = self.ctc_decoder(audio, lens)
        return hidden, sizes.tolist()

    def decode(self, paths, lengths):
        rows = []
        for path, n in zip(paths, lengths, strict=True):
            ids = torch.unique_consecutive(path[:n]).tolist()
            data = b"".join(self.pieces.get(i,b"") for i in ids if i != self.blank)
            rows.append(data.decode(errors="replace").strip())
        return rows


@torch.no_grad()
def run(args):
    speech = TimestampCTC(args.weights)
    clips = load_clips(args.golden, per_split=args.per_split)
    hypotheses = []
    start = monotonic()
    for i in range(0,len(clips),args.batch):
        batch = clips[i:i+args.batch]
        hidden, lengths = speech.encode([c.load() for c in batch])
        ids = torch.nn.functional.linear(hidden, speech.w, speech.b).argmax(-1)
        hypotheses.extend(speech.decode(ids, lengths))
        if i % (args.batch*20) == 0:
            print("Decoded",i+len(batch),"of",len(clips),"peak GB",round(torch.cuda.max_memory_allocated()/1.e9,2))
    write_predictions(args.out, clips, hypotheses, [{} for _ in clips], monotonic()-start)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("weights", "golden", "out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--per-split",type=int,default=0)
    run(p.parse_args())
