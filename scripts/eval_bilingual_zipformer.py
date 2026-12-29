#!/usr/bin/env python3
"""Measure a frozen Auden Chinese-English transducer on complete utterances.

Usage: PYTHONPATH=src:/path/to/Auden/src python scripts/eval_bilingual_zipformer.py \
  --model DIR --golden DIR --out DIR
"""

import argparse
import math
from pathlib import Path
from time import monotonic

import torch
from torch.nn.utils.rnn import pad_sequence

from eval_ctc_refinement import write_predictions
from songyan_omni.golden import load_clips, load_switch_panel


def bank(wave, device):
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.dither = 0.
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, wave.tolist())
    fbank.input_finished()
    import numpy as np
    return torch.from_numpy(np.stack([fbank.get_frame(t) for t in range(fbank.num_frames_ready)])).to(device)


@torch.inference_mode()
def evaluate(args):
    from auden.auto.auto_model import AutoModel
    from auden.models.asr.decode import greedy_search_batch

    device = torch.device("cuda")
    model = AutoModel.from_pretrained(str(args.model)).to(device).eval()
    print("Parameters", sum(p.numel() for p in model.parameters()), "vocab", model.vocab_size)
    clips = load_clips(args.golden) if args.golden else load_switch_panel(args.panel)
    results = {p: [] for p in args.blank_penalty}
    start = monotonic()
    for i in range(0, len(clips), args.batch):
        batch = clips[i:i+args.batch]
        x = [bank(c.load(), device) for c in batch]
        sizes = torch.tensor([len(a) for a in x], device=device)
        feats = pad_sequence(x, batch_first=True, padding_value=math.log(1.e-10))
        encoded = model.encoder(feats, sizes)
        for penalty, texts in results.items():
            path = greedy_search_batch(model=model, encoder_out=encoded["encoder_out"],
                                       encoder_out_lens=encoded["encoder_out_lens"], blank_penalty=penalty)
            hyp = model.tokenizer.batch_decode(path, skip_special_tokens=True)
            if not i and not penalty and model.generate((feats, sizes)) != hyp:
                raise ValueError("Decoded text differs from the upstream greedy implementation")
            texts.extend(hyp)
        if i % (args.batch * 10) == 0:
            print(i+len(batch), len(clips), "elapsed", round(monotonic()-start, 2),
                  "peak_gb", round(torch.cuda.max_memory_allocated()/1.e9, 3), flush=True)
    for penalty, texts in results.items():
        out = args.out / (f"blank{penalty:g}" if penalty else "greedy")
        write_predictions(out, clips, texts, [{}]*len(texts), monotonic()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--blank-penalty", type=float, nargs="+", default=[0.])
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--golden", type=Path)
    group.add_argument("--panel", type=Path)
    evaluate(p.parse_args())
