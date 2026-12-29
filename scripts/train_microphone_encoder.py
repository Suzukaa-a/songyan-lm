#!/usr/bin/env python3
"""Train only the W8 microphone encoder through a fixed bilingual speech reader.

Usage: python scripts/train_microphone_encoder.py --reader bilingualReader \
    --packed recovery/training/packed/editset.json --eligible selected/eligible.jsonl.gz \
    --turns training/short.jsonl.gz training/medium.jsonl.gz --rooms trainingRooms \
    --out microphone --preflight
Omit --rooms for the matched no-corruption control. Use --resume with the
same schedule to continue from the saved optimizer and sampling position.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from calibrate_mandarin_reader import speech_inputs
from eval_mandarin_reader import network
from speech_training_audio import corrupt
from select_training_speech import selected_ids
from songyan_omni.acoustic_channel import MobileChannel
from songyan_omni.attention_adaptation import AttentionAdapters
from songyan_omni.mobile_qat import MergedLinear, row8
from songyan_omni.tokenizer import BYTE_OFFSET, EOS_ID
from songyan_omni.train_utils import MelExtractor, cosine_warmup_lr_scale
from songyan_omni.unified_batches import bucket
from train_compact_conformer import snapshot
from train_mandarin_reader import epoch_batches, packed_recordings, read, reference_recordings, spoken_turns


def input_order(args):
    manifest = json.loads(args.packed.read_text())
    data = packed_recordings(args.packed.parent, manifest, selected_ids(args.eligible))
    # Preserve whole utterances and their short conversational counterparts.
    sources = [reference_recordings(data), *(spoken_turns(data, p) for p in args.turns)]
    rows = [r for group in sources for r in group if .6 <= r[0] <= 16.]
    batches = epoch_batches(rows, args.seed, args.batch, 1)
    if len(batches) < args.steps:
        raise ValueError(f"Only {len(batches)} distinct training batches")
    batches = batches[:args.steps]
    mix = Counter(bucket(r) for group in batches for _, parts in group for _, r in parts)
    print("Microphone", [len(group) for group in sources], "scheduled", dict(mix),
          "hours", round(sum(t for group in batches for t, _ in group)/3600, 3), flush=True)
    return batches


def encoder_paths(net):
    return [name for name, layer in net.named_modules()
            if (name.startswith("encoder.layers.") and name.endswith((".q_proj", ".v_proj")))
            or name in ("encoder.proj1", "encoder.proj2")]


def attach(net, rank):
    paths = encoder_paths(net)
    updates = AttentionAdapters(net, rank, False, paths=paths, attach=False).cuda()
    # The device uses the same row-wise scales after merging. Training two
    # separate FP16 paths would understate the rounding error at export.
    for path, update in zip(paths, updates.updates, strict=True):
        layer = net.get_submodule(path)
        layer.weight.data = layer.weight.data.float()
        net.set_submodule(path, MergedLinear(layer, update))
    return updates


def setup(reader):
    net = network(reader, activations=True, encoder_bits=8, decoder_bits=8)
    net.tok.use_subword_targets()
    return net


@torch.no_grad()
def fold(net, state):
    """Use the exact same frozen base as training without retaining a LoRA path."""
    if state["spec"]["paths"] != encoder_paths(net):
        raise ValueError("The adapter does not belong to this audio tower")
    for i, name in enumerate(state["spec"]["paths"]):
        w = net.get_submodule(name).weight
        a, b = (state["model"][f"updates.{i}.{k}"].to(w.device) for k in ("a", "b"))
        w.copy_(row8(torch.addmm(w.float(), b, a)))


def train(args):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.manual_seed(args.seed)
    batches = input_order(args)
    bank = MobileChannel.load(args.rooms, "train") if args.rooms else None
    if bank:
        print("Training rooms / ambient / speakers", len(bank.rooms), len(bank.ambient), len(bank.competing))
    net = setup(args.reader)
    mel = MelExtractor(torch.device("cuda"))
    spec = dict(reader=str(args.reader), rank=args.rank, encoder_window_mode="noncausal_104",
                encoder_lora_active=True, speech_text_ffn_dim=0, paths=encoder_paths(net),
                speech_rows=len(net.text_rows), decoder_layers=len(net.decoder.layers),
                quantization="w8a8_q8g32_kv", objective="transcript_ce")
    adapter = attach(net, args.rank)
    print("Reader", spec["speech_rows"], spec["decoder_layers"], "encoder blocks", len(net.encoder.layers),
          "adapted", len(spec["paths"]), "scalars", adapter.n, "decoder frozen",
          not any(p.requires_grad for p in net.decoder.parameters()), flush=True)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    schedule = dict(steps=args.steps, lr=args.lr, warmup=80, packed=str(args.packed), turns=list(map(str, args.turns)),
                    eligible=str(args.eligible), rooms=str(args.rooms) if args.rooms else None)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ((ck["spec"], ck["schedule"], ck["seed"], ck["batch"]) !=
                (spec, schedule, args.seed, args.batch)):
            raise ValueError("Resume requires the same data, encoder and training schedule")
        adapter.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["gpu_rng"])
        start = ck["step"]
        print("Restored", start, "Adam slots", len(optimizer.state), flush=True)
    if args.preflight:
        batches = [batches[start], max(batches, key=lambda g:sum(t for t, _ in g)), batches[len(batches)//2]]
        start = 0
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out/"config.json").write_text(json.dumps(vars(args), default=str, sort_keys=True))
    if start == len(batches):
        return
    def sample(i):
        waves, text = read(batches[i])
        return corrupt(waves, bank, args.seed, i+1), text

    begin = monotonic()
    totals = torch.zeros(4, device="cuda")
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(sample, start)
        for i in range(start, len(batches)):
            step = i+1
            waves, text = future.result()
            if step < len(batches):
                future = pool.submit(sample, step)
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, 80, .08)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x, positions, labels = speech_inputs(net, mel, waves, text)
                valid = (labels>=BYTE_OFFSET)|(labels==EOS_ID)
                labels = labels[valid]
                z = net.supervised(x, positions[valid]).masked_fill(~net.text_rows, -torch.inf)
                loss = F.cross_entropy(z, labels)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(adapter.parameters(), .5, error_if_nonfinite=True)
            if args.preflight:
                optimizer.param_groups[0]["lr"] = 0.
            optimizer.step()
            totals += torch.stack([loss.detach()*len(labels), (z.detach().argmax(-1)!=labels).sum(),
                                   g, loss.new_tensor(len(labels))])
            del z, loss, x
            if args.preflight or step in (start+1, 32, args.steps) or step%100 == 0:
                total, errors, norm, n = totals.tolist()
                print("Acoustic", step, "CE", round(total/n, 4), "token error", round(100*errors/n, 3),
                      "grad", round(norm/(step-start), 4), "elapsed", round(monotonic()-begin, 2),
                      "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 3),
                      "reserved GiB", round(torch.cuda.max_memory_reserved()/2**30, 3), flush=True)
            if not args.preflight and (step in (250, args.steps) or step%args.save_every == 0):
                snapshot(args, step, adapter, optimizer, spec, schedule)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("reader", "packed", "eligible", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--turns", nargs="+", type=Path, required=True)
    p.add_argument("--rooms", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1.6e-4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=52718)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--gpu-memory-fraction", type=float, default=.36,
                   help="CUDA allocator fraction. Use 0.8 for one training job on a 16 GiB card")
    p.add_argument("--preflight", action="store_true")
    train(p.parse_args())
