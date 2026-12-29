#!/usr/bin/env python3
"""Prepare compact training-only inputs for train_homophone_pairs.py.

Usage: PYTHONPATH=src python scripts/prepare_homophone_pairs.py --tokenizer pool/tokenizer.json \
    --original tokenizer_v10.json --typing typing_fixed.tar.gz --speech screened_training_labels.jsonl.gz \
    --article article.tar.gz --keyboard keyboard.tar.gz --exclude exclusions.json --out paired
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np
from pypinyin import Style, lazy_pinyin

from songyan_omni.ctc_ranking import spoken_reference
from songyan_omni.eval_isolator import EvalIsolator, normalize_for_isolation
from songyan_omni.tokenizer import BOS_ID, EOS_ID, PHONETIC_START, UNK_ID, VOCAB_SIZE, SongyanUnifiedTokenizer
from songyan_omni.unified_batches import recode_example


def allowed(text, hold):
    # The older exclusion format only indexes complete strings of length >= 4.
    return len(normalize_for_isolation(text)) >= 4 and not hold.is_leaked(text)[0]


def replay(typing, speech, original, tok, hold, *, count=400000, seed=87124):
    """Sample original supervised targets. Ignore cached acoustic hypotheses."""
    with tarfile.open(fileobj=typing, mode="r|gz") as src:
        for member in src:
            if member.name == "typing_fixed/typing.json":
                metadata = json.load(src.extractfile(member))
            elif member.name == "typing_fixed/index.u32":
                index = np.frombuffer(src.extractfile(member).read(), "<u4").reshape(-1, 4)
            elif member.name == "typing_fixed/ids.u16":
                tokens = np.frombuffer(src.extractfile(member).read(), "<u2")
    groups = metadata["groups"]
    rng = np.random.default_rng(seed)
    requested = dict(full_pinyin=.205, flypy=.17, long_keys=.12, mix_keys=.08, py=.10,
                     csw=.11, cmn=.085, en=.07, yue=.04, jp=.01, slang=.01)
    output, raw, seen, stats = [], bytearray(), set(), Counter()

    def add(name, ids, first):
        if not 1 <= first < len(ids) <= 160 or UNK_ID in ids[first:]:
            stats["unsupported"] += 1
            return
        payload = np.asarray(ids, dtype="<u2").tobytes()
        if payload in seen:
            stats["duplicate"] += 1
            return
        seen.add(payload)
        output.append((len(raw)//2, len(ids), first, groups[name]))
        raw.extend(payload)
        stats[name] += 1

    for name, probability in requested.items():
        if name not in groups:
            continue
        available = np.flatnonzero(index[:, 3] == groups[name])
        chosen = np.sort(rng.choice(available, min(len(available), round(count*probability)), replace=False))
        for start, n, first, _ in index[chosen].tolist():
            ids = tokens[start:start+n]
            if not allowed(original.decode(ids[first:]), hold):
                stats["reserved"] += 1
                continue
            add(name, *recode_example(ids, first, original, tok))
        print("Text", name, stats[name], flush=True)
    with gzip.open(speech, "rt", encoding="utf8") as rows:
        for group, text, _ in map(json.loads, rows):
            if not allowed(text, hold):
                stats["reserved"] += 1
                continue
            name = "speech_" + group
            groups.setdefault(name, len(groups))
            add(name, [BOS_ID, *tok.encode(spoken_reference(text, group)), EOS_ID], 1)
    print("Replay", dict(stats), flush=True)
    return dict(ids=np.frombuffer(raw, dtype="<u2"), table=np.asarray(output, dtype="<u4"),
                groups=np.asarray(sorted(groups, key=groups.get)))


def contextual_codes(texts, tok):
    """Resolve a polyphone in its original sentence, before choosing either rival.

    The code encodes both the keyboard syllable and the lexical tone. Tone is
    only a training constraint. The typing prompt still carries no tone marks.
    """
    from pypinyin.constants import PHRASES_DICT

    def code(pronunciation):
        phone = tok.pinyin_to_id.get(pronunciation[:-1])
        if not phone or pronunciation[-1:] not in ("1", "2", "3", "4", "5"):
            return 0
        return (phone-PHONETIC_START+1)*5+int(pronunciation[-1])-1

    def pronounce(word):
        return [code(s) for s in lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True)]

    default = np.zeros(VOCAB_SIZE, dtype=np.uint16)
    chars = np.zeros(VOCAB_SIZE, dtype="<u2")
    for c, i in tok.unicode_char_to_id.items():
        if "一" <= c <= "鿿":
            default[i] = pronounce(c)[0]
            chars[i] = ord(c)
    # A greedy segmentation can turn 窗外行人 into 窗 + 外行人. Mark
    # a disputed sound negative to exclude it from prompts and contrasts.
    trie = {}
    for word in PHRASES_DICT:
        node = trie
        for c in word:
            node = node.setdefault(c, {})
        node[None] = word
    codes = default[texts].astype(np.int16)
    phrases = {}
    for j, row in enumerate(texts):
        text = chars[row].tobytes().decode("utf-16le").rstrip("\x00")
        chosen = {}
        for start, c in enumerate(text):
            node = trie.get(c)
            stop = start+1
            while node and stop < len(text):
                node = node.get(text[stop])
                stop += 1
                if not node or None not in node:
                    continue
                word = node[None]
                if word not in phrases:
                    phrases[word] = pronounce(word)
                for k, sound in enumerate(phrases[word], start):
                    prior = chosen.get(k)
                    if prior is None:
                        chosen[k] = sound
                    elif abs(prior) != sound:
                        chosen[k] = -abs(prior)
        for k, sound in chosen.items():
            codes[j, k] = sound
        if (j+1) % 250000 == 0:
            print("Disambiguated", j+1, len(texts), len(phrases), flush=True)
    return codes


def keyboard_phones(codes):
    return np.where(codes > 0, codes.astype(np.int32)//5-1+PHONETIC_START, 0).astype(np.uint16)


def sample_text(stream, source, tok, hold, *, size=700000, seed=3228, width=24):
    rng = np.random.default_rng(seed)
    parts, stats = [], Counter()
    with tarfile.open(fileobj=stream, mode="r|gz") as src:
        for item in src:
            if item.name == f"reviewText/{source}.json":
                meta = json.load(src.extractfile(item))
                total = sum(p["segments"] for p in meta["parts"].values())
            elif item.name.startswith(f"reviewText/{source}_") and item.name.endswith(".u16"):
                raw = np.frombuffer(src.extractfile(item).read(), "<u2").reshape(-1, meta["width"])
                subset = rng.choice(len(raw), min(len(raw), round(size*len(raw)/total)), replace=False)
                selected = raw[subset]
                length = (selected != 0).sum(1)
                begin = (rng.random(len(length)) * np.maximum(1, length-width+1)).astype(int)
                cut = selected[np.arange(len(selected))[:, None], begin[:, None]+np.arange(width)]
                good = ~(cut == UNK_ID).any(1)
                stats["unknown"] += int((~good).sum())
                # A new crop can exactly match a protected short phrase even if the parent did not.
                for j in np.flatnonzero(good):
                    if not allowed(tok.decode(cut[j, :length[j]]), hold):
                        good[j] = False
                        stats["reserved"] += 1
                parts.append(cut[good])
                stats["kept"] += len(parts[-1])
                print(source, item.name, dict(stats), flush=True)
                del raw
    return np.concatenate(parts)


def paired_windows(texts, codes, *, seed=26450):
    """Sample two contexts per window and pair each with a different spelling.

    Group by the sound at this occurrence. The same character can belong to
    different groups, as in 银行 and 行走. Edges index flattened token positions.
    """
    rng = np.random.default_rng(seed)
    choices = []
    frequency = np.bincount(texts.ravel())
    # Preserve the common confusions but give less frequent content words a turn.
    weight = (frequency+80.)**.3
    width = texts.shape[1]
    for start in range(0, len(texts), 16384):
        words = texts[start:start+16384]
        sounds = codes[start:start+len(words)]
        live = ((words == 0) | (sounds != 0)).all(1)
        good = (sounds[:, 1:-1] > 0) & (words[:, 2:] != 0) & live[:, None]
        costs = rng.exponential(size=good.shape) * weight[words[:, 1:-1]]
        costs[~good] = np.inf
        n = min(good.shape[1], 2)
        a = np.argpartition(costs, n-1, axis=1)[:, :n]
        b = np.arange(len(words))[:, None]
        choices.append(((b+start)*width+a+1)[good[b, a]])
    flat = np.concatenate(choices)
    glyph = texts.ravel()[flat]
    sounds = codes.ravel()[flat].astype(np.int32)
    order = np.lexsort((glyph, sounds))
    counts = np.bincount(sounds)
    starts = counts.cumsum() - counts
    # Locate the interval for each (tone-bearing syllable, glyph) within the
    # larger syllable bucket, then skip it when drawing the second occurrence.
    changed = (np.diff(sounds[order]) != 0) | (np.diff(glyph[order]) != 0)
    blocks = np.r_[0, np.flatnonzero(changed)+1, len(order)]
    lengths = np.diff(blocks)
    sizes, first = np.empty_like(flat), np.empty_like(flat)
    sizes[order] = np.repeat(lengths, lengths)
    first[order] = np.repeat(blocks[:-1], lengths)
    room = counts[sounds] - sizes
    draw = starts[sounds] + (rng.random(len(flat))*room).astype(int)
    draw += (draw >= first)*sizes
    left = np.flatnonzero(room)
    right = order[draw[left]]
    a, b = flat[left], flat[right]
    nearby = np.array([-1, 1])
    one, two = (texts.ravel()[q[:, None]+nearby] for q in (a, b))
    keep = ((one != two).any(1)) & (a//width != b//width)
    edges = np.column_stack([a[keep], b[keep]]).astype(np.int32)
    print("Contexts", len(texts), "pairs", len(edges), "glyphs", len(np.unique(texts.ravel()[edges])),
          "readings", len(np.unique(codes.ravel()[edges])), flush=True)
    return dict(words=texts, edges=edges, phones=keyboard_phones(codes), readings=codes.ravel()[edges[:, 0]])


def run(args):
    args.out.mkdir(parents=True)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    original = SongyanUnifiedTokenizer.load(args.original)
    hold = EvalIsolator.load(args.exclude)
    with args.typing.open("rb") as keys, args.speech.open("rb") as labels:
        np.savez_compressed(args.out/"replay.npz", **replay(keys, labels, original, tok, hold, count=args.replay))
    samples = []
    for name in ("keyboard", "article"):
        with getattr(args, name).open("rb") as src:
            samples.append(sample_text(src, name, tok, hold, size=args.windows))
    words = np.concatenate(samples)
    np.savez_compressed(args.out/"contexts.npz", **paired_windows(words, contextual_codes(words, tok)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("tokenizer", "original", "typing", "speech", "article", "keyboard", "exclude", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--replay", type=int, default=400000)
    parser.add_argument("--windows", type=int, default=700000)
    run(parser.parse_args())
