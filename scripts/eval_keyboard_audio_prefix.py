#!/usr/bin/env python3
"""Measure whether a decoder uses the content of continuous acoustic frames.

Usage: python scripts/eval_keyboard_audio_prefix.py --checkpoint voice/step_000800.pt
Use scripts/eval_commute_audio.py --prefix CHECKPOINT for independent audio.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.mobile_qat import prepare_keyboard
from train_homophone_pairs import load_candidate
from train_keyboard_audio_prefix import Recordings, SpeechPrefix, embed_audio, objective


class Predictor:
    def __init__(self, checkpoint, device):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        config = state["schedule"]
        self.config = config
        self.device = device
        self.net = load_candidate(Path(config["keyboard"]), Path(config["initial"]), checkpoint)
        self.net = self.net.float().to(device).requires_grad_(False)
        prepare_keyboard(self.net)
        self.scale = self.net.embed.weight.detach().float().square().mean().sqrt()
        self.prefix = SpeechPrefix(config["width"], self.net.net.cfg.d_model)
        self.prefix.load_state_dict({k[7:]:v for k,v in state["model"].items() if k.startswith("prefix.")})
        self.prefix = self.prefix.eval().to(device)

    def decode(self, frames, lengths, cap):
        values, valid = embed_audio(self.net, self.prefix, self.scale, frames, lengths)
        return self.net.generate(values, valid, speech=True, max_new=cap)


def transcriber(checkpoint):
    from songyan_omni.train_utils import MelExtractor
    from train_microphone_encoder import setup

    device = torch.device("cuda")
    model = Predictor(checkpoint, device)
    tower = setup(Path(model.config["reader"])).eval()
    # The prefix takes the original audio projection. Never use the speech
    # reader's decoded text, its token probabilities or an ASR prompt.
    del tower.decoder
    mel = MelExtractor(device)

    @torch.inference_mode()
    def recognize(waves):
        with torch.autocast("cuda", torch.bfloat16):
            frames, lengths = tower.features(waves, mel)
            return model.decode(frames.half().float(), lengths, 384)

    return recognize


def other_frames(frames, lengths, parents):
    """Resample another speaker turn to the original duration, preserving padding."""
    n = len(lengths)
    result = torch.zeros_like(frames)
    for i, size in enumerate(lengths):
        j = next((i+k)%n for k in range(1, n) if parents[i] != parents[(i+k)%n])
        where = torch.linspace(0, lengths[j]-1, size, device=frames.device).round().long()
        result[i, :size] = frames[j].index_select(0, where)
    return result


@torch.inference_mode()
def audit(args):
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_num_threads(1)
    device = torch.device("cuda")
    model = Predictor(args.checkpoint, device)
    config = model.config
    data = Recordings(Path(config["frames"]), Path(config["keyboard"]))
    order = np.random.default_rng(71259).permutation(data.validation)[:args.limit]
    order = order[np.argsort(data.table[order,1])]
    totals, tokens = torch.zeros((2,2), device=device), 0
    scores = []
    for ix in np.array_split(order, max(1, len(order)//args.batch)):
        frames, lengths, labels = data.load(ix, device)
        mixed = other_frames(frames, lengths, data.table[ix,4])
        n = sum(len(t)+1 for t in labels)
        with torch.autocast("cuda", torch.bfloat16):
            for i, values in enumerate([frames, mixed]):
                totals[i] += n*torch.stack(objective(model.net, model.prefix, model.scale,
                                                      (values, lengths, labels)))
            preds = model.decode(frames, lengths, args.cap)
        tokens += n
        for answer, guess in zip(labels, preds, strict=True):
            ref = model.net.tok.decode(answer)
            scores.append(compute_normalized_mer(ref, guess, lang="cmn", yue_semantic_parity=False))
        print("Decoded", len(scores), "training holdout", round(100*np.mean(scores),3), flush=True)
    print("Held true and swapped CE / token error", (totals/tokens).tolist(), "free MER",
          round(100*np.mean(scores),3), "n", len(scores), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--cap", type=int, default=192)
    audit(p.parse_args())
