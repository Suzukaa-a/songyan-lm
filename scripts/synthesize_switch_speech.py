#!/usr/bin/env python3
"""Read mixed Mandarin and English sentences in designed voices, with VoxCPM 2.0.3.

Usage: python scripts/synthesize_switch_speech.py --input phrases.jsonl \
  --model extdata/vox2 --out synthetic --batch 32 --limit 160
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import tarfile
import time

import torch

from songyan_omni.data_utils import check_audio_hygiene, encode_opus_16k


class SpeechBatch:
    """No reference audio. Equal prompt lengths allow one KV position for a full batch."""

    def __init__(self, model, batch, steps, cfg, capacity=192):
        self.m = model
        self.batch, self.steps, self.cfg = batch, steps, cfg
        self.capacity = capacity
        dtype = model.base_lm.embed_tokens.weight.dtype
        for decoder in (model.base_lm, model.residual_lm):
            decoder.setup_cache(batch, capacity, "cuda", dtype)
        self.pos = torch.zeros(1, device="cuda", dtype=torch.long)
        self.main = torch.zeros((batch, model.config.lm_config.hidden_size), device="cuda", dtype=dtype)
        self.residual = torch.zeros_like(self.main)
        self.previous = torch.zeros((batch, model.patch_size, model.feat_dim), device="cuda", dtype=dtype)
        self.stop = torch.zeros(batch, device="cuda", dtype=torch.bool)
        self.graph = None

    def prefill(self, ids):
        m = self.m
        scale = m.config.lm_config.scale_emb if m.config.lm_config.use_mup else 1.
        x = m.base_lm.embed_tokens(ids) * scale
        h, kv = m.base_lm(inputs_embeds=x, is_causal=True)
        m.base_lm.kv_cache.fill_caches(kv)
        self.main.copy_(h[:, -1])
        # The acoustic channel starts at zero until the first generated patch.
        fused = m.fusion_concat_proj(torch.cat((h, torch.zeros_like(h)), -1))
        h, kv = m.residual_lm(inputs_embeds=fused, is_causal=True)
        m.residual_lm.kv_cache.fill_caches(kv)
        self.residual.copy_(h[:, -1])
        self.pos.fill_(ids.shape[1])
        self.previous.zero_()

    def advance(self):
        m = self.m
        seed = torch.cat((m.lm_to_dit_proj(self.main), m.res_to_dit_proj(self.residual)), -1)
        z = m.feat_decoder(mu=seed, n_timesteps=self.steps, patch_size=m.patch_size,
                           cond=self.previous.transpose(1, 2).contiguous(), cfg_value=self.cfg)
        self.previous.copy_(z.transpose(1, 2))
        self.stop.copy_(m.stop_head(m.stop_actn(m.stop_proj(self.main))).argmax(-1) == 1)
        emb = m.enc_to_lm_proj(m.feat_encoder(self.previous.unsqueeze(1)))[:, 0]
        self.main.copy_(m.fsq_layer(m.base_lm.forward_step(emb, self.pos)))
        residual = m.fusion_concat_proj(torch.cat((self.main, emb), -1))
        self.residual.copy_(m.residual_lm.forward_step(residual, self.pos))
        self.pos.add_(1)

    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.advance()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.advance()

    def generate(self, batch):
        import torchaudio.functional as audio

        m = self.m
        ids = torch.tensor([t for _, t in batch], device="cuda")
        n = min(96, self.capacity - ids.shape[1])
        if self.graph is None:
            self.prefill(ids)
            self.capture()
        self.prefill(ids)
        patches, flags = [], []
        for i in range(n):
            self.graph.replay()
            patches.append(self.previous.clone())
            flags.append(self.stop.clone() if i > 2 else torch.zeros_like(self.stop))
            if (i+1) % 8 == 0 and torch.stack(flags).any(0).all().item():
                break
        done = torch.stack(flags).transpose(0, 1)
        lengths = torch.where(done.any(1), done.int().argmax(1)+1, 0).tolist()
        latents = torch.cat(patches, dim=1).transpose(1, 2).contiguous().float()
        hop = m.audio_vae.decode_chunk_size * m.patch_size
        waves = []
        # Separate decoding limits the activation peak of the 48 kHz waveform generator.
        for block in latents.split(4):
            rate = torch.full((len(block),), m.sample_rate, dtype=torch.int32, device="cuda")
            waves.append(audio.resample(m.audio_vae.decode(block, rate)[:, 0], m.sample_rate, 16000))
        pcm = torch.cat(waves, 0).cpu().numpy()
        return [w[:length*hop*16000//m.sample_rate] for w, length in zip(pcm, lengths, strict=True)]


def batches(opts, model):
    rng = random.Random(opts.seed)
    pools = defaultdict(list)
    with opts.input.open() as source:
        for i, r in enumerate(map(json.loads, source)):
            if i < opts.start:
                continue
            ids = list(model.text_tokenizer("("+r["voice"]+")"+r["text"])) + [model.audio_start_token]
            if len(ids) <= 90:
                pools[len(ids)].append((r, ids))
    groups = []
    for pool in pools.values():
        rng.shuffle(pool)
        groups.extend(pool[i:i+opts.batch] for i in range(0, len(pool), opts.batch))
    rng.shuffle(groups)
    if not groups:
        raise ValueError("No eligible mixed sentences")
    print("Batches", len(groups), "sentences", sum(map(len, groups)), flush=True)
    return groups[:opts.limit//opts.batch] if opts.limit else groups


def encode(wav):
    valid, reason, _ = check_audio_hygiene(wav, min_dur=1., max_dur=14.)
    if not valid:
        return reason, b""
    return "", encode_opus_16k(wav)


@torch.inference_mode()
def synthesize(opts):
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    torch.manual_seed(opts.seed)
    model = VoxCPM2Model.from_local(str(opts.model), device="cuda", optimize=False)
    runner = SpeechBatch(model, opts.batch, opts.steps, opts.cfg)
    groups = batches(opts, model)
    dest = opts.out / "real_shards"
    dest.mkdir(exist_ok=True, parents=True)
    stats, elapsed = Counter(), time.monotonic()
    previous = None
    name = opts.name

    with (ThreadPoolExecutor(6) as executor, tarfile.open(dest/(name+".tar"), "x:") as tar,
          (opts.out/(name+".jsonl")).open("x") as output):
        for index in range(len(groups)+1):
            if index < len(groups):
                next_batch = groups[index]
                # CUDA graphs require a fixed shape. Drop padded copies before audio checks.
                padded = next_batch + [next_batch[-1]] * (opts.batch-len(next_batch))
                audio = runner.generate(padded)[:len(next_batch)]
                futures = [executor.submit(encode, wave) for wave in audio]
            if previous:
                batch, waves, jobs = previous
                for (row, _), wav, job in zip(batch, waves, jobs, strict=True):
                    reason, data = job.result()
                    stats["seen"] += 1
                    if reason:
                        stats[reason] += 1
                        continue
                    filename = f"{name}_{stats['seen']:06}.opus"
                    entry = tarfile.TarInfo(filename)
                    entry.size = len(data)
                    offset = tar.offset + 512
                    tar.addfile(entry, io.BytesIO(data))
                    record = dict(row, source="openbmb/VoxCPM2", group="synth:cmn:vox2", lang="cmn",
                                  is_synth=True, is_csw=True, is_regional=False, member=filename,
                                  tar=name+".tar", duration=len(wav)/16000, offset=offset, size=len(data))
                    print(json.dumps(record, ensure_ascii=False), file=output)
                    stats["written"] += 1
                    stats["frames"] += len(wav)
                if index <= 3 or index % 10 == 0 or index == len(groups):
                    tar.fileobj.flush()
                    output.flush()
                    seconds = time.monotonic() - elapsed
                    print(index, dict(stats), round(seconds, 1), "seconds",
                          round(stats["frames"]/(seconds*16000), 2), "x real time",
                          round(torch.cuda.max_memory_allocated()/2**30, 2), "GiB", flush=True)
            if index < len(groups):
                previous = next_batch, audio, futures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("input", "model", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--name", default="mixed")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=52698)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--cfg", type=float, default=2.)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    synthesize(parser.parse_args())
