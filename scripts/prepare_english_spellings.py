#!/usr/bin/env python3
"""Recreate the English spelling experiment without using any test words as a lexicon.

    python scripts/prepare_english_spellings.py names --tables cc0 --out englishPublic
    python scripts/prepare_english_spellings.py fit --speech readConnected --uncut englishContinuous \
        --spoken variedTraining --narration spokenR4 --parakeet refPara --fastconformer model.nemo --out englishPublic
    python scripts/prepare_english_spellings.py control --data sourceDev --parliament vp --fleurs fleurs \
        --narration spokenR4 --parakeet refPara --fastconformer model.nemo --out englishPublic

Use the en partitions of labels and aliases at the revisions in index_public_spellings.SOURCES,
saved as labels-en-part-*.parquet and aliases-en-part-*.parquet.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import islice
import json
from pathlib import Path
import random

SELECTION = {"long_read": 3800, "short_read": 1200, "long_real": 500, "book": 900,
             "conversation": 500, "everyday": 900}


def names(tables, out):
    import duckdb
    from index_public_spellings import SOURCES

    files = []
    for category in SOURCES:
        parts = sorted(tables.glob(category + "-en-part-*.parquet"))
        if not parts:
            raise FileNotFoundError(f"Missing English {category} in {tables}")
        files.extend(map(str, parts))
    with duckdb.connect(config={"threads": 4, "memory_limit": "14GB"}) as conn:
        conn.read_parquet(files).create_view("inventory")
        conn.sql("""
            create table labels as
            select lower(value) as label from inventory
            where length(value) between 4 and 45
            and regexp_full_match(value, '[A-Z][a-z]{1,24}( [A-Z][a-z]{1,24}){0,3}')
        """)
        # Retain duplicate names as votes. The calibrator extracts adjacent pairs from whole names.
        words = conn.sql("""
            select word, count(*)::integer as freq
            from (select unnest(string_split(label,' ')) as word from labels)
            where length(word) >= 3 group by word
        """)
        words.write_parquet(str(out/"word.parquet"), compression="zstd")
        multi = conn.sql("select label from labels where contains(label,' ')")
        multi.write_parquet(str(out/"pair.parquet"), compression="zstd")
        print("Spelling inventory", conn.sql("select count(*) from labels").fetchone()[0])


def training(args):
    from train_english_expert import groups, read_record

    pool = defaultdict(list)
    for group, item in groups(args):
        if group in SELECTION:
            pool[group].append(item)
    rng = random.Random(84721)
    chosen = [(root, r, text, group) for group, count in SELECTION.items()
              for root, r, text in rng.sample(pool[group], count)]
    chosen.sort(key=lambda x: -x[1]["duration"])

    def fetch(item):
        root, row, text, group = item
        return read_record(root, row), text, group

    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(chosen), 120):
            yield from pool.map(fetch, chosen[i:i+120])


def validation(args):
    from validate_fleurs import recordings
    from validate_parliament_speech import examples
    from validate_shared_speech import narration
    from validate_source_speech import readings

    for wave, text, lang, group in narration(args.narration):
        if lang == "en":
            yield wave, text, group
    for (wave, text, _, group), _ in readings(args.data, limit=180):
        yield wave, text, group
    for (wave, text, _, group), _ in examples(args.parliament):
        yield wave, text, group+("_22" if len(wave) >= 22*16000 else "_15")
    excluded = set(map(tuple, json.loads((args.fleurs/"excluded.json").read_text())))
    for (wave, text, lang, _), _, _ in recordings(args.fleurs, excluded):
        if lang == "en":
            yield wave, text, "en_read_long" if len(wave) >= 15*16000 else "en_read_short"


def drafts(args):
    import torch
    from compare_english_acoustics import load
    from audit_duration_search import search

    torch.set_num_threads(2)
    net, proc, words = load(args.parakeet, args.fastconformer, durations=True)
    if args.command == "fit":
        recordings = training(args)
    else:
        recordings = iter(sorted(validation(args), key=lambda x: -len(x[0])))
    counts = Counter()
    with gzip.open(args.out/(args.command+".jsonl.gz"), "wt") as file, torch.inference_mode():
        while batch := list(islice(recordings, 32)):
            features = proc([x[0] for x in batch], sampling_rate=16000, padding=True,
                            return_attention_mask=True, return_tensors="pt").to(net.device)
            enc = net.encoder(**features, output_attention_mask=True)
            path, _ = search(net, enc.last_hidden_state, enc.attention_mask.sum(-1), 1)
            for (_, text, tag), ids in zip(batch, path[:, 0], strict=True):
                guess = "".join(words[i] for i in ids if i < len(words)).replace("▁", " ").strip()
                print(json.dumps((tag, text, guess)), file=file)
                counts[tag] += 1
    print("Spelling transcripts", args.command, dict(counts))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for mode, keys in (("names", ["tables"]), ("fit", ["speech", "uncut", "spoken"]),
                       ("control", ["data", "parliament", "fleurs"])):
        p = modes.add_parser(mode)
        if mode != "names":
            keys += ["parakeet", "fastconformer", "narration"]
        for key in ["out", *keys]:
            p.add_argument("--"+key, type=Path, required=True)
        if mode == "fit":
            p.set_defaults(archives=12, preserve_case=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.command == "names":
        names(args.tables, args.out)
    else:
        drafts(args)

