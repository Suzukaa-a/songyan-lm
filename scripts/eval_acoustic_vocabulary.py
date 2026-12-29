#!/usr/bin/env python3
"""Measure readout loss on full recordings while keeping the acoustic model identical.

Usage: PYTHONPATH=src python scripts/eval_acoustic_vocabulary.py --model DIR --counts FILE \
  --tokenizer FILE --golden DIR --out DIR
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from songyan_omni.acoustic_ctc import AcousticCTC
from songyan_omni.acoustic_vocabulary import collapse_path, fit_vocabulary, readout_rows, retained, source_pieces
from songyan_omni.golden import load_clips, score
from songyan_omni.tokenizer import SongyanUnifiedTokenizer


def candidates(tok, pieces, counts, mixed):
    if mixed:
        yield "whole", fit_vocabulary(tok, pieces, counts, 1., mixed=True, cover=True)
        yield "shared", fit_vocabulary(tok, pieces, counts, .25, mixed=True)
        yield "typed", fit_vocabulary(tok, pieces, counts, 3., mixed=True)
        return
    yield "fixed", tok
    for weight in (0., .1, 1., 10.):
        yield f"mix{int(weight*10)}", fit_vocabulary(tok, pieces, counts, weight)


def save_results(output, name, rows, predictions):
    root = output / ("metrics_sv_" + name)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "predictions.jsonl").open("w") as f:
        for clip, text in zip(rows, predictions, strict=True):
            print(json.dumps(dict(split=clip.split, id=clip.uid, hyp=text), ensure_ascii=False), file=f)
    report = score(rows, predictions)
    (root / "metrics.json").write_text(json.dumps(report, indent=2))
    print(name, len(rows), report["clean7_mer_pct"])


@torch.inference_mode()
def main(args):
    from sentencepiece import SentencePieceProcessor

    model = AcousticCTC(args.model, torch.device("cuda"))
    sp = SentencePieceProcessor(model_file=str(args.model / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
    pieces = source_pieces([sp.id_to_piece(i) for i in range(sp.vocab_size())])
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    counts = json.loads(args.counts.read_text())
    clips = load_clips(args.golden)
    args.out.mkdir(exist_ok=True, parents=True)
    maps = {}
    for name, candidate in candidates(tok, pieces, counts, args.mixed):
        src, dest = zip(*readout_rows(candidate, pieces))
        maps[name] = candidate, torch.tensor(src, device="cuda"), dest
        candidate.save(args.out / (name + ".json"))
        print(name, retained(tok, candidate, pieces, counts))

    # Reuse the reference frontend, auto language queries and ITN. The CTC layer sees
    # four query positions followed by one hidden vector for every 60 ms of speech.
    scores, lengths = [], []
    def encoder_hook(module, inputs, output):
        lengths.append(output[1].tolist())
    def readout_hook(module, inputs, output):
        scores.append(output)
    encoder = model.model.encoder.register_forward_hook(encoder_hook)
    readout = model.model.ctc.ctc_lo.register_forward_hook(readout_hook)
    all_text = defaultdict(list)
    queries = []
    try:
        for i in range(0, len(clips), args.batch):
            batch = clips[i:i+args.batch]
            reference = model.transcribe([clip.load() for clip in batch], [""] * len(batch))
            all_text["original"].extend(reference)
            logits, sizes = scores.pop(), lengths.pop()
            tags = [[sp.id_to_piece(t) for t in row] for row in logits[:, :4].argmax(-1).tolist()]
            for clip, tag in zip(batch, tags, strict=True):
                queries.append(dict(split=clip.split, id=clip.uid, tags=tag))
            for name, (target, src, dest) in maps.items():
                paths = logits[:, 4:].index_select(-1, src).argmax(-1).tolist()
                for path, n, tag in zip(paths, sizes, tags, strict=True):
                    ids = collapse_path(path[:n-4], dest)
                    text = target.decode(ids).strip()
                    all_text[name].append(text)
                    if name == "whole":
                        all_text["query"].append("" if "<|nospeech|>" in tag else text)
            if i % (args.batch * 10) == 0:
                print(len(all_text["original"]), "of", len(clips))
            del logits
    finally:
        encoder.remove()
        readout.remove()
    (args.out / "queries.json").write_text(json.dumps(queries, ensure_ascii=False))
    for name, text in all_text.items():
        save_results(args.out, name, clips, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "counts", "tokenizer", "golden", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--batch", default=32, type=int)
    parser.add_argument("--mixed", action="store_true")
    main(parser.parse_args())
