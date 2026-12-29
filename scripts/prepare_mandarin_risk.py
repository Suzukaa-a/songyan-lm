#!/usr/bin/env python3
"""Collect competing transcripts on screened training recordings for edit-risk optimization.

Usage: python scripts/prepare_mandarin_risk.py --reader bilingualReader --checkpoint DIR/step_002400.pt \
    --packed recovery/training/packed/shards.json --eligible eligible.jsonl.gz --out reading_risk --preflight
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
from time import monotonic

import torch

from eval_mandarin_reader import network
from select_training_speech import selected_ids
from songyan_omni.beam import mandarin_beam
from songyan_omni.ctc_choices import distance
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import bucket
from train_mandarin_reader import packed_recordings, read, reference_recordings, spoken_turns


def risk_examples(tokenizer, text, paths):
    reference = tokenize_for_mer(text, lang="cmn")
    choices = {}
    for ids, _ in paths:
        transcript = tokenizer.decode(ids)
        if not transcript or "\ufffd" in transcript:
            continue
        units = tuple(tokenize_for_mer(transcript, lang="cmn"))
        if units and units not in choices:
            choices[units] = (ids, int(distance(reference, units)))
    return list(choices.values())


@torch.inference_mode()
def prepare(args):
    started = monotonic()
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.set_num_threads(3)
    if args.checkpoint:
        source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        print("Source", source["step"], source["spec"], flush=True)
        del source
    print("Reader", args.reader, "precision", args.encoder_bits, args.decoder_bits,
          "GPU", torch.cuda.mem_get_info(), flush=True)
    selection = json.loads(args.packed.read_text())
    data = packed_recordings(args.packed.parent, selection, selected_ids(args.eligible))
    source_rows = spoken_turns(data, args.spoken_only) if args.spoken_only else reference_recordings(data)
    groups = Counter(bucket(c[0][1]) for _, c in source_rows)
    random.Random(args.seed).shuffle(source_rows)
    print("Training references", dict(groups), "hours", round(sum(n for n, _ in source_rows)/3600, 3),
          "longest", round(max(n for n, _ in source_rows), 2), flush=True)
    blocks = [source_rows[i:i+1024] for i in range(0, len(source_rows), 1024)]
    if args.preflight:
        blocks = [sorted(source_rows, key=lambda row: row[0])[-args.batch:]]
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if not args.spoken_only:
            config.pop("spoken_only")
        config["selection"] = selection
        dest = args.out/"config.json"
        if dest.exists() and json.loads(dest.read_text()) != config:
            raise ValueError("Use the original data and search settings to resume candidate collection")
        dest.write_text(json.dumps(config))
    net = network(args.reader, args.checkpoint, activations=True, encoder_bits=args.encoder_bits,
                  decoder_bits=args.decoder_bits).eval()
    mel = MelExtractor(torch.device("cuda"))
    for part, block in enumerate(blocks):
        path = args.out/f"train_{part:04d}.jsonl.gz"
        if not args.preflight and path.exists():
            continue
        block.sort(key=lambda row: row[0])
        batches = [block[i:i+args.batch] for i in range(0, len(block), args.batch)]
        result = []
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(read, batches[0])
            for i, batch in enumerate(batches):
                waves, texts = future.result()
                if i+1 < len(batches):
                    future = pool.submit(read, batches[i+1])
                audio, lengths = net.features(waves, mel)
                limit = min(382, 24+int(10*max(map(len, waves))/16000))
                paths = mandarin_beam(net, audio, lengths, beam=args.width, max_new=limit, return_units=True)
                for (_, clips), text, beam in zip(batch, texts, paths, strict=True):
                    row = clips[0][1]
                    options = risk_examples(net.tok, text, beam)
                    result.append([row["source"], row.get("choice_id", row["id"]), options])
                if i % 8 == 0:
                    print("Decoded", part, len(result), "time", round(monotonic()-started, 1), flush=True)
        informative = sum(any(c for _, c in opts) for _, _, opts in result)
        varying = [opts for _, _, opts in result if len({c for _, c in opts}) > 1]
        ceiling = sum(opts[0][1]-min(c for _, c in opts) for opts in varying)
        print("Shard", part, len(result), "with errors", informative, "different costs", len(varying),
              "recoverable edits", ceiling,
              "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        if not args.preflight:
            with gzip.open(path.with_suffix(".pending"), "wt") as f:
                for row in result:
                    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
            path.with_suffix(".pending").replace(path)
    print("Complete", len(blocks), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("reader", "packed", "eligible", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Leave out for the unadapted quantized reader")
    parser.add_argument("--spoken-only", type=Path, help="Verified short training spans and their recording offsets")
    parser.add_argument("--encoder-bits", type=int, choices=(4,8), default=4)
    parser.add_argument("--decoder-bits", type=int, choices=(4,8), default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23002)
    parser.add_argument("--preflight", action="store_true")
    prepare(parser.parse_args())
