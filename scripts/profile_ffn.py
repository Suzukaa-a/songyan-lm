#!/usr/bin/env python3
"""Compare temporary FFN masks using independent speech labels and keyboard examples.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/profile_ffn.py --model FILE \
  --tokenizer FILE --speech DIR --typing DIR --typing-tokenizer FILE --out DIR
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from prepare_unified_typing import corrupt
from profile_aligned_decoder import observed_loss
from songyan_omni.aligned import AlignedModel, speech_answer
from songyan_omni.structured import TaskSensitivity, protected_channels
from songyan_omni.tokenizer import IME_PY_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import (
    TypingStream, bucket, collate_text, keyboard_prompt, read_record, recode_example,
)


def blocks(items, count):
    for start in range(0, len(items), count):
        yield items[start:start+count]


@torch.no_grad()
def audio_samples(model, opts, rng, cal, test):
    device = model.embed.weight.device
    mel = MelExtractor(device)
    for group, path in ((cal, "train.jsonl"), (test, "independent.jsonl")):
        pools = defaultdict(list)
        with (opts.speech / path).open() as source:
            for record in map(json.loads, source):
                pools[bucket(record)].append(record)
        for name, rows in sorted(pools.items()):
            if group is cal:
                rows = rng.sample(rows, opts.examples)
            rows.sort(key=lambda r: r["duration"])
            for batch in blocks(rows, opts.batch):
                waves = [read_record(opts.speech, r) for r in batch]
                refs = [speech_answer(model.tok, r["lang"], r["text"]) for r in batch]
                audio, lengths = model.features(waves, mel)
                x, ix, labels = model.audio_inputs(audio, lengths, [""]*len(waves), refs)
                group["asr_"+name].append((x, ix, labels, labels))


def typo(seq, start, tok, syllables, rng):
    sounds = seq[seq.index(IME_PY_ID)+1:start-1]
    if not all(i in syllables for i in sounds):
        return
    keys = "".join(syllables[i] for i in sounds)
    if len(keys) < 4 or not (keys.isascii() and keys.isalpha()):
        return
    wrong = corrupt(keys, rng)
    if keys != wrong:
        prompt = keyboard_prompt(tok, "full_pinyin", wrong)
        return prompt + seq[start:], len(prompt)


@torch.no_grad()
def typing_samples(model, opts, rng, cal, test):
    original = SongyanUnifiedTokenizer.load(opts.typing_tokenizer)
    data = TypingStream(opts.typing)
    device = model.embed.weight.device
    syllables = {v: k for k, v in model.tok.pinyin_to_id.items()}
    # Sample without replacement. The keyboard check is held out of calibration,
    # but still comes from training data. It is not the engine regression test.
    for name in ("cmn", "en", "csw", "yue", "py", "jp", "flypy", "mix_keys", "typo"):
        table = data.ids["py" if name == "typo" else name]
        examples = []
        for k in rng.sample(range(len(table)), opts.examples*4):
            a, n, start, _ = data.index[table[k]].tolist()
            seq, start = recode_example(data.seq[a:a+n], start, original, model.tok)
            if name == "typo":
                row = typo(seq, start, model.tok, syllables, rng)
                if row is None:
                    continue
                seq, start = row
            examples.append((seq, start))
            if len(examples) == 2*opts.examples:
                break
        for group, rows in ((cal, examples[:opts.examples]), (test, examples[opts.examples:])):
            rows.sort(key=lambda pair: len(pair[0]))
            for block in blocks(rows, opts.batch*2):
                ids, ix, labels = collate_text(block, device)
                group["typing_"+name].append((model.embed(ids), ix, labels, None))


def profiles(model, cal):
    stats = TaskSensitivity(model.decoder.layers)
    energies, gradients = [], []
    try:
        for name, batches in cal.items():
            for x, ix, labels, speech in batches:
                stats.batch(x, ix)
                inputs = x.detach().requires_grad_()
                logits = model.supervised(inputs, ix, speech_labels=speech)
                F.cross_entropy(logits.float(), labels, reduction="sum").backward()
            energy, gradient = stats.finish_task()
            energies.append(energy)
            gradients.append(gradient)
            print("Measured", name, "labels", sum(len(b[2]) for b in batches), flush=True)
    finally:
        stats.close()
    energy, gradient = torch.stack(energies), torch.stack(gradients)
    return dict(random=torch.rand_like(energy[0]), pooled=energy.sum(0),
                protected=protected_channels(energy), gradient=protected_channels(gradient))


@torch.no_grad()
def compare(model, test, scores, opts):
    def evaluate():
        return {k: observed_loss(model, v) for k, v in test.items()}

    baseline = evaluate()
    projections = [layer.mlp.down_proj.weight for layer in model.decoder.layers]
    originals = [w.detach().clone() for w in projections]
    trials = []
    try:
        for size in opts.widths:
            for method, priority in scores.items():
                # Zeroing columns in W_down leaves the checkpoint and routing unchanged.
                for i, w in enumerate(projections):
                    ids = priority[i].topk(w.shape[1]-size, largest=False).indices
                    w.copy_(originals[i]).index_fill_(1, ids, 0.)
                after = evaluate()
                delta = {k: round(100*(v["ce"]/baseline[k]["ce"]-1), 3) for k, v in after.items()}
                trials.append(dict(width=size, method=method, stats=after, relative_ce_pct=delta))
                print(size, method, delta, flush=True)
                (opts.out/"masks.json").write_text(json.dumps(dict(baseline=baseline, masks=trials), indent=2))
    finally:
        for w, source in zip(projections, originals, strict=True):
            w.copy_(source)


def main():
    ap = argparse.ArgumentParser()
    for name in ("model", "tokenizer", "speech", "typing", "typing-tokenizer", "out"):
        ap.add_argument("--"+name, required=True, type=Path)
    ap.add_argument("--examples", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--widths", type=int, nargs="+", default=[2944, 2816, 2560])
    ap.add_argument("--seed", type=int, default=24987)
    opts = ap.parse_args()
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    rng = random.Random(opts.seed)
    torch.manual_seed(opts.seed)
    model = AlignedModel.from_checkpoint(opts.model, tok).requires_grad_(False).eval().bfloat16().cuda()
    if "experts" in model.spec or any(w >= model.spec["decoder"]["intermediate_size"] or w <= 0 for w in opts.widths):
        ap.error("Choose a dense decoder and positive widths smaller than its MLP")
    opts.out.mkdir(parents=True, exist_ok=False)
    cal, test = defaultdict(list), defaultdict(list)
    audio_samples(model, opts, rng, cal, test)
    typing_samples(model, opts, rng, cal, test)
    scores = profiles(model, cal)
    for name, ranking in scores.items():
        torch.save(ranking.cpu(), opts.out / (name+".pt"))
    compare(model, test, scores, opts)


if __name__ == "__main__":
    main()
