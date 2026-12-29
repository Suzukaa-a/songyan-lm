#!/usr/bin/env python3
"""Prepare short-speech training features for train_asr_short_adapter.py.

Usage: python scripts/cache_asr_short_features.py --base q06 --panels data \
    --corpus speech --manifest turns/train.jsonl speech/train.jsonl --output frozen/train

The panel manifests contain panel/number, the archive manifest contains tar/offset/size.
All rows provide bucket, text and duration. Supply only authorized training partitions.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

from prepare_commute_audio import excerpts
from songyan_omni.unified_batches import read_record
from train_asr_short_adapter import save


LANGUAGE = {"cmn": "Chinese", "regional_cmn": "Chinese", "csw": "Chinese",
            "en": "English", "yue": "Cantonese"}


def target(tokenizer, row):
    prefix = tokenizer.encode("language " + LANGUAGE[row["bucket"]] + "<asr_text>", add_special_tokens=False)
    pieces = tokenizer.encode(row["text"], add_special_tokens=False)
    # Unknown tokens and characters lost to tokenization would silently change the label.
    if not pieces or tokenizer.decode(pieces, clean_up_tokenization_spaces=False) != row["text"]:
        raise ValueError("Training label does not round-trip through the base tokenizer")
    return torch.tensor(prefix + pieces + [tokenizer.eos_token_id]), len(prefix)


@torch.inference_mode()
def generate(engine, rows, audio, output, *, readers=4, block=384):
    model = engine.model.thinker.eval()
    processor = engine.processor
    prompt = engine._build_text_prompt(context="", force_language=None)
    labels = [target(processor.tokenizer, row) for row in rows]

    def prepare(row):
        # A shared padded waveform can change an utterance's encoder output.
        return processor(text=[prompt], audio=[audio(row)], return_tensors="pt", padding=True)

    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("batch_*.pt")):
        raise FileExistsError(f"Use a fresh output directory, found existing feature shards in {output}")
    projection = model.audio_tower.proj1
    features = []
    hook = projection.register_forward_pre_hook(lambda module, args: features.append(args[0]))
    try:
        with ThreadPoolExecutor(readers) as pool:
            for start in range(0, len(rows), block):
                shard = []
                for i, packet in enumerate(pool.map(prepare, rows[start:start+block]), start):
                    ids = packet["input_ids"][0]
                    positions = torch.nonzero(ids == model.config.audio_token_id).flatten()
                    before, after = ids[:int(positions[0])], ids[int(positions[-1])+1:]
                    if i == 0:
                        head, tail = before.clone(), after.clone()
                    elif not torch.equal(head, before) or not torch.equal(tail, after):
                        raise ValueError("The base prompt must stay constant across utterances")
                    mel = packet["input_features"].to(projection.weight)
                    mask = packet["feature_attention_mask"].to(mel.device)
                    model.get_audio_features(mel, feature_attention_mask=mask)
                    frames = features.pop()
                    if len(frames) != len(positions):
                        raise ValueError("The number of audio placeholders differs from the projected frames")
                    words, prefix_len = labels[i]
                    row = rows[i]
                    shard.append((frames.cpu().clone(), words, row["bucket"], prefix_len, float(row["duration"])))
                save(output / f"batch_{start:05d}.pt", {"start": start, "head": head, "tail": tail, "row": shard})
                print("Cached", start + len(shard), "of", len(rows), flush=True)
    finally:
        hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--readers", type=int, default=4)
    args = parser.parse_args()
    from qwen_asr import Qwen3ASRModel

    rows = []
    for path in args.manifest:
        with path.open() as source:
            rows.extend(map(json.loads, source))
    panels = {name: excerpts(args.panels / name, "original") for name in {r["panel"] for r in rows if "panel" in r}}

    def audio(row):
        if "panel" in row:
            return panels[row["panel"]][row["number"]]
        return read_record(args.corpus, row)

    torch.set_num_threads(1)
    model = Qwen3ASRModel.from_pretrained(str(args.base), dtype=torch.bfloat16, device_map="cuda:0")
    generate(model, rows, audio, args.output, readers=args.readers)


if __name__ == "__main__":
    main()
