#!/usr/bin/env python3
"""Draw labelled typing examples and price the competing paths with the mobile dictionary.

Usage: PYTHONPATH=build:src python scripts/prepare_key_ranking.py --typing typing_fixed \
    --source-tokenizer artifacts/v10/tokenizer_v10.json --keyboard smallTyping \
    --spelling spelling.sykl --out keyChoices --draws 200000
Build ctc_training_search with --runtime first. Add --mobile path/to/keyboard.sym
for competing predictions from the complete on-device neural beam.
Use --aligned training.npz with a numeric spelling index for standalone
training on full Pinyin, Xiaohe and nine-key typos.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np

from songyan_omni.tokenizer import EOS_ID, IME_HZ_ID, LAYOUT_TOKEN, SongyanUnifiedTokenizer
from songyan_omni.unified_batches import TypingStream


def key_row(sequence, start, tokenizer, *, extended=False):
    if start < 6 or sequence[3] not in LAYOUT_TOKEN.values() or sequence[start-1] != IME_HZ_ID:
        return None
    keys = tokenizer.decode(sequence[4:start-1])
    if not re.fullmatch("[a-z]{4,128}" if extended else "[a-z]{4,32}", keys):
        return None
    stop = len(sequence)-int(sequence[-1] == EOS_ID)
    label = tokenizer.decode(sequence[start:stop])
    if not re.fullmatch("[\u3400-\u9fff]{2,42}" if extended else "[\u3400-\u9fff]{2,10}", label):
        return None
    return int(sequence[3]), keys, label


def alternatives(search, sample, letters, width, *, detailed=False):
    if sample is None:
        return None
    layout, keys, label = sample
    if not all(ch in letters for ch in label):
        return None
    paths = search.choose(layout, keys, label, width)
    if not paths:
        return None
    # The mobile beam emits one Han row per step. Keep the best allowed
    # segmentation of each spelling, including the labelled one.
    options = [p for p in paths if all(ch in letters for ch in p[0])]
    if len(options) < 2:
        return None
    if detailed:
        return layout, paths[0][2], keys, options
    return layout, paths[0][2], [(s, score) for s, score, _ in options]


def replay_rows(path):
    """Read the screened, already recoded training subset, excluding speech and free text."""
    with np.load(path, allow_pickle=False) as source:
        table, pieces, names = source["table"], source["ids"], source["groups"].tolist()
    ids = {name: np.flatnonzero(table[:, 3] == names.index(name))
           for name in (*LAYOUT_TOKEN, "long_keys") if name in names}
    return table, pieces, ids


def aligned_blocks(args):
    from songyan_omni.keystrokes import ALPHABETS, OFFSETS
    from train_keystrokes import Phrases

    # Draw only from the training buckets. The partition follows the phrase
    # even when the corruption, reading or physical key layout changes.
    data = Phrases(args.aligned, "cpu")
    for j in range(0, args.draws, 1024):
        block = []
        left = min(1024, args.draws-j)
        for part, layout in enumerate((32, 30, 32, 31)):
            count = (left+3-part)//4
            if not count:
                continue
            mode = layout-30
            (sounds, text), gen = data.sample_pairs(j//256+part, count, args.seed)
            typed, _ = data.channel.draw(mode, sounds, text, gen)
            letters, start = ALPHABETS[mode], OFFSETS[mode]
            for keys, chars in zip(typed.tolist(), text.tolist(), strict=True):
                word = "".join(data.chars[x-1] for x in chars if x)
                raw = "".join(letters[x-start] for x in keys if x)
                block.append((layout, raw, word))
        yield j, block


def observed_blocks(args, target):
    if args.replay:
        table, pieces, by_layout = replay_rows(args.replay)
        original = target
    else:
        stream = TypingStream(args.typing)
        original = SongyanUnifiedTokenizer.load(args.source_tokenizer)
        table, pieces, by_layout = stream.index, stream.seq, stream.ids
    ids = np.concatenate([by_layout[name] for name in LAYOUT_TOKEN])
    rng = np.random.default_rng(args.seed)
    sampled = rng.choice(ids, size=args.draws-args.long_draws, replace=False)
    if args.long_draws:
        # Long utterances include the same layout token but come from a
        # separate speech-derived pool with occasional double edits.
        extra = rng.choice(by_layout["long_keys"],size=args.long_draws,replace=False)
        sampled = np.concatenate([sampled,extra])
        rng.shuffle(sampled)

    def parse(row):
        offset, length, boundary, _ = row
        return key_row(pieces[offset:offset+length], boundary, original,
                       extended=bool(args.long_draws or args.detailed))

    for j in range(0, args.draws, 1024):
        yield j, list(map(parse, table[sampled[j:j+1024]].tolist()))


def prepare(args):
    from ctc_training_search import KeyChoices

    target = SongyanUnifiedTokenizer.load(args.keyboard/"tokenizer.json")
    search = KeyChoices(str(args.spelling), str(args.mobile or ""), str(args.syllables or ""))
    blocks = aligned_blocks(args) if args.aligned else observed_blocks(args, target)
    counts = Counter()
    start = monotonic()

    def generate(parsed):
        return alternatives(search, parsed, target.unicode_char_to_id, args.width, detailed=args.detailed)

    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with (args.out/"groups.jsonl").open("w") as output, ThreadPoolExecutor(args.workers) as pool:
        for j, block in blocks:
            for result in pool.map(generate, block):
                if result is None:
                    continue
                layout, cost = result[:2]
                counts[layout, bool(cost)] += 1
                print(json.dumps(result, ensure_ascii=False, separators=(",", ":")), file=output)
            if j % 16384 == 0 or j+len(block) == args.draws:
                output.flush()
                print("Keystrokes", j+len(block), "pairs", sum(counts.values()), "by layout and edit",
                      dict(counts), "seconds", round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--typing", type=Path)
    source.add_argument("--aligned", type=Path, help="Screened keyboard phrases from pack_key_sequences")
    source.add_argument("--replay", type=Path, help="Screened replay.npz from prepare_homophone_pairs")
    p.add_argument("--source-tokenizer", type=Path, help="Original vocabulary for --typing")
    for name in ("keyboard", "spelling", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--mobile", type=Path, help="Collect hard negatives from a frozen mobile keyboard")
    p.add_argument("--syllables", type=Path, help="Match the mobile keyboard's syllable lookahead")
    p.add_argument("--detailed", action="store_true",
                   help="Retain the raw keys and individual edit costs for whole-phrase ranking")
    p.add_argument("--seed", type=int, default=928361)
    p.add_argument("--draws", type=int, default=200000)
    p.add_argument("--long-draws", type=int, default=0,
                   help="Use up to 128 keys and draw this many of the examples from long_keys")
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    opts = p.parse_args()
    if opts.syllables and not opts.mobile:
        p.error("--syllables requires --mobile")
    if opts.typing and not opts.source_tokenizer:
        p.error("--typing requires --source-tokenizer")
    if opts.aligned and opts.long_draws:
        p.error("--long-draws requires an indexed typing corpus")
    if not 0 <= opts.long_draws <= opts.draws:
        p.error("Long examples count towards the total number of draws")
    prepare(opts)
