#!/usr/bin/env python3
"""Build vocabulary controls from training transcripts without consulting ASR predictions.

Usage: PYTHONPATH=src python scripts/measure_asr_vocabulary.py --source DIR --tokenizer FILE \
  --train corpus/train.jsonl --out DIR
"""

from collections import Counter
import argparse
from itertools import islice
import json
import math
from pathlib import Path

from songyan_omni.aligned import CONTROL_MAP
from songyan_omni.tokenizer import BYTE_OFFSET, PHONETIC_START, SongyanUnifiedTokenizer, _gpt2_unicode_to_bytes


def training_counts(source, path):
    from transformers import Qwen2TokenizerFast
    tok = Qwen2TokenizerFast.from_pretrained(source, local_files_only=True)
    counts = Counter()
    with path.open() as f:
        while lines := list(islice(f, 2048)):
            batch = tok([json.loads(s)["text"] for s in lines], add_special_tokens=False)
            for ids in batch.input_ids:
                counts.update(ids)
    return counts


def coverage_rows(vocab, counts, single_han, ascii_mass):
    # A single rare character can expand into opaque bytes. A frequent two-character
    # word is less fragile when both of its components survive the cut.
    lookup = _gpt2_unicode_to_bytes()
    categories = {"han": [], "ascii": []}
    for piece, idx in vocab.items():
        if not counts[idx]:
            continue
        raw = bytes(lookup[c] for c in piece)
        if raw.isascii():
            categories["ascii"].append(idx)
        elif len(raw) == 3 and "\u3400" <= raw.decode(errors="ignore") <= "\u9fff":
            categories["han"].append(idx)
    for group, target in (("han", single_han), ("ascii", ascii_mass)):
        ids = sorted(categories[group], key=lambda i: (-counts[i], i))
        total = sum(counts[i] for i in ids)
        n = retained = 0
        for idx in ids:
            if retained >= target * total:
                break
            n += 1
            retained += counts[idx]
            yield idx
        if n:
            print(group, "selected", n, "coverage", round(retained / total, 6))


def select_rows(tokenizer, vocab, counts, *, keep_cjk_prefixes=False, single_han=0., ascii_mass=0.):
    # Reserve the same space for control, pronunciation and spare tokens in both conditions.
    available = PHONETIC_START - BYTE_OFFSET
    byte_name = {b: c for c, b in _gpt2_unicode_to_bytes().items()}
    single = [vocab[byte_name[b]] for b in range(256)]
    common = set(single)
    if keep_cjk_prefixes:
        # Most native byte pairs at the start of a Han character are rare
        # standalone targets, yet they are the fallback for many removed pieces.
        prefixes = {chr(n).encode("utf-8")[:2] for n in range(0x3400, 0xa000, 64)}
        for raw in prefixes:
            pair = vocab.get("".join(byte_name[b] for b in raw))
            if pair is not None:
                common.add(pair)
        print("CJK byte pairs", len(common) - len(single))
    if single_han or ascii_mass:
        common.update(coverage_rows(vocab, counts, single_han, ascii_mass))
        if len(common) > available:
            raise ValueError(f"Coverage targets need {len(common)} text rows, only {available} fit")
    for token, _ in counts.most_common():
        if len(common) >= available:
            break
        if token < len(vocab):
            common.add(token)
    direct = set()
    for raw in tokenizer.id_to_bytes[BYTE_OFFSET:PHONETIC_START]:
        token = vocab.get("".join(byte_name[b] for b in raw))
        if token is not None:
            direct.add(token)
    controls = set(CONTROL_MAP.values())
    matched = set(single)
    target = len(direct | controls)
    size = len(matched | controls)
    for token, _ in counts.most_common():
        if size == target:
            break
        if token < len(vocab) and token not in matched and token not in controls:
            matched.add(token)
            size += 1
    return {"direct": direct, "matched": matched, "common": common}


def main():
    p = argparse.ArgumentParser()
    for name in ("source", "tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", type=Path)
    group.add_argument("--counts", type=Path, help="Reuse the training histogram")
    p.add_argument("--keep-cjk-prefixes", action="store_true",
                   help="Reserve native UTF-8 byte pairs for uncommon Han characters")
    p.add_argument("--single-han", type=float, default=0., help="Cover this fraction of native Han character tokens")
    p.add_argument("--ascii-mass", type=float, default=0., help="Cover this fraction of native ASCII tokens")
    opt = p.parse_args()
    if any(not 0 <= x <= 1 for x in (opt.single_han, opt.ascii_mass)):
        p.error("Use fractions between zero and one for coverage targets")
    vocab = json.loads((opt.source/"vocab.json").read_text())
    tokenizer = SongyanUnifiedTokenizer.load(opt.tokenizer)
    opt.out.mkdir(exist_ok=True, parents=True)
    if opt.counts:
        counts = Counter(dict(json.loads(opt.counts.read_text())))
    else:
        counts = training_counts(opt.source, opt.train)
        (opt.out/"counts.json").write_text(json.dumps(counts.most_common()))
    controls = set(CONTROL_MAP.values())
    by_name = select_rows(tokenizer, vocab, counts, keep_cjk_prefixes=opt.keep_cjk_prefixes,
                          single_han=opt.single_han, ascii_mass=opt.ascii_mass)
    for name, active in by_name.items():
        share = sum(counts[i] for i in active | controls) / counts.total()
        print(name, "text rows", len(active), "native training-token coverage", round(share, 5))
        (opt.out/f"{name}.json").write_text(json.dumps(sorted(active | controls)))
    decode_byte = _gpt2_unicode_to_bytes()
    pieces = {bytes(decode_byte[c] for c in raw): idx for raw, idx in vocab.items() if idx in by_name["common"]}
    tokens = [bytes([i]) for i in range(256)] + sorted(raw for raw in pieces if len(raw) > 1)
    rows = tokenizer.id_to_bytes.copy()
    rows[BYTE_OFFSET:PHONETIC_START] = tokens
    total = counts.total()
    costs = [round(256 * math.log(total / max(1, counts[pieces[raw]]))) for raw in tokens]
    compact = SongyanUnifiedTokenizer(rows, piece_costs=costs)
    compact.save(opt.out/"tokenizer.json")


if __name__ == "__main__":
    main()
