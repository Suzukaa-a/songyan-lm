#!/usr/bin/env python3
"""Test whether a pronunciation bottleneck helps with competing Mandarin spellings.

Usage: python scripts/eval_phonetic_decode.py --recordings peaks.json.gz --index spelling.sykl \
    --native build --keyboard keyboard.sym --results metrics.npz
--word-paths looks up exact syllable arcs before pruning. --tokenizer adds IME-conditioned scores.
Use a development JSONL from collect_phonetic_evidence.py or a packed JSON array.
Each packed row holds the split, number of samples, reference, CTC top path and per-character
alternatives from the same pass. Targets enter the audit only after search.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import gzip
import heapq
import json
import math
import mmap
import struct
from pathlib import Path
import re
import sys
import threading
from time import monotonic

import numpy as np
from pypinyin import Style, lazy_pinyin, pinyin

from eval_mobile_runtime import Session, Spelling
from songyan_omni.data_utils import _levenshtein, tokenize_for_mer, to_simplified
from songyan_omni.tokenizer import BOS_ID, SongyanUnifiedTokenizer

HAN = re.compile("[一-鿿]+")
TOKEN = re.compile("[一-鿿]+|[^一-鿿]+")


@lru_cache(maxsize=65536)
def sounds(word):
    return tuple(lazy_pinyin(word, style=Style.TONE3, neutral_tone_with_five=True))


@lru_cache(maxsize=8192)
def tones(char):
    return frozenset(pinyin(char, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True)[0])


def plain(code):
    return code.rstrip("12345")


def readings(chars, views, limit=3, gap=5.):
    """Project the nonblank CTC peaks to an approximate tone-bearing syllable lattice."""
    columns = []
    for char, best, view in zip(chars, sounds(chars), views, strict=True):
        log_mass = defaultdict(float)
        for choice, delta in view.items():
            if delta > gap:
                continue
            # The main run can disambiguate polyphonic characters. An isolated
            # alternative has no independent evidence favouring one pronunciation.
            possible = (best,) if choice == char else tones(choice)
            for code in possible:
                log_mass[code] += math.exp(-delta) / len(possible)
        top = max(log_mass.values())
        columns.append({v: math.log(top / log_mass[v]) for v in
                        sorted(log_mass, key=lambda x: (-log_mass[x], x))[:limit]})
    return columns


def phone_paths(columns, width):
    paths = [(0., ())]
    for choices in columns:
        paths = heapq.nsmallest(width, ((old+extra, previous+(code,))
                                        for old, previous in paths for code, extra in choices.items()))
    return paths


def characters(run, alternatives):
    result = []
    for c, row in zip(run, alternatives, strict=True):
        scores = {c: 0.}
        for u, penalty in row.items():
            normalized = to_simplified(u)
            if len(normalized) == 1 and HAN.fullmatch(normalized):
                scores[normalized] = min(scores.get(normalized, math.inf), penalty)
        result.append(scores)
    return result


@dataclass
class Span:
    raw: str
    codes: list
    choices: list
    penalty: list
    sound_cost: list
    char_cost: list


def spell(index, columns, paths, width):
    """Search the actual keyboard vocabulary using only sound and boundary information."""
    unique = {}
    for delta, pronunciation in phone_paths(columns, paths):
        stem = tuple(map(plain, pronunciation))
        key = "".join(stem)
        if not key.isascii() or not key.isalpha() or not key.islower():
            continue
        for rank, (word, distance) in enumerate(index.search("full_pinyin", key, 32)):
            if distance or len(word) != len(columns) or not HAN.fullmatch(word):
                continue
            # A concatenated spelling can admit a different syllable split.
            if any(all(plain(code) != s for code in tones(c)) for c, s in zip(word, stem)):
                continue
            mismatch = sum(code not in tones(c) for c, code in zip(word, pronunciation))
            cost = delta + 2.5*mismatch
            combined = cost + math.log1p(rank)
            if word not in unique or combined < unique[word][0]:
                unique[word] = combined, cost
    return [(word, *unique[word]) for word in sorted(unique, key=lambda w: unique[w])[:width]]


class WordIndex:
    """Read exact full-pinyin word arcs from the keyboard's SYKL index.

    Speech supplies syllable boundaries. Traverse exact word arcs before
    pruning, so key insertions cannot push a correct spelling out of the beam.
    """

    def __init__(self, name):
        with name.open("rb") as src:
            self.data = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, size, count, entries, fly, doubles, length = struct.unpack_from("<4s7I", self.data)
        self.offsets = 128 + 8*(count+1)
        self.words = self.offsets + 4*(entries+doubles) + 8*(fly+1)
        if (magic, version, size, self.words+length) != (b"SYKL", 1, len(self.data), size):
            self.close()
            raise ValueError("Expected a complete version 1 keyboard spelling index")
        self.lookup = lru_cache(32768)(self._lookup)

    def close(self):
        self.data.close()

    def _lookup(self, key):
        if not key.isascii() or not key.isalpha():
            return ()
        node = 0
        mask = (1 << 27) - 1
        for letter in key:
            first, _, stop = struct.unpack_from("<3I", self.data, 128 + 8*node)
            for child in range(first & mask, stop & mask):
                if self.data[131+8*child] >> 3 == ord(letter)-97:
                    node = child
                    break
            else:
                return ()
        begin, _, end = struct.unpack_from("<3I", self.data, 132+8*node)
        result = []
        for j in range(begin, end):
            offset = self.words + struct.unpack_from("<I", self.data, self.offsets+4*j)[0]
            score, n = struct.unpack_from("<fB", self.data, offset)
            word = self.data[offset+5:offset+5+n].decode()
            if HAN.fullmatch(word):
                result.append((word, -score-2.))
        return tuple(result)


def incoming_words(index, columns, size, paths):
    """Use word-length sound beams independently of sentence-length text beams."""
    for length in range(1, min(size, len(columns))+1):
        for delta, pron in phone_paths(columns[-length:], paths):
            stem = tuple(map(plain, pron))
            for word, prior in index.lookup("".join(stem)):
                if len(word) != length:
                    continue
                cost = delta
                for c, syllable, code in zip(word, stem, pron):
                    readings_for_c = tones(c)
                    if code in readings_for_c:
                        continue
                    if not any(plain(v) == syllable for v in readings_for_c):
                        break
                    cost += 2.5
                else:
                    yield word, cost + .25*prior


def extend(rows, arcs, width, acoustic):
    # Collapse alternative segmentations before spending slots on new text.
    pool = {}
    for word, (penalty, ctc) in arcs.items():
        for prefix, cost, gap in rows[-max(1, len(word))]:
            total, raw = cost+penalty, gap+ctc
            weight = total + acoustic*raw
            value = prefix + word
            if value not in pool or weight < pool[value][0]:
                pool[value] = (weight, total, raw)
    return [(word, *pool[word][1:]) for word in heapq.nsmallest(width, pool, key=pool.get)]


def word_paths(index, draft, peaks, size, paths, width):
    """Compare phonetic and joint search with identical word boundaries and priors."""
    raw = [("", 0., 0.)]
    phone, joint = [raw], [raw]
    records = []
    original = [0.]
    for match in TOKEN.finditer(draft):
        text = match.group()
        if not HAN.fullmatch(text):
            for c in text:
                original.append(original[-1])
                for rows in (joint, phone):
                    rows.append([(p+c, a, b) for p,a,b in rows[-1]])
            records.append(Span(text, [], [], [], [], []))
            continue
        view = characters(text, peaks[match.start():match.end()])
        columns = readings(text, view)
        for end, c in enumerate(text, 1):
            arcs = {}
            for word, prior in incoming_words(index, columns[max(0,end-size):end], size, paths):
                if word not in arcs or prior < arcs[word][0]:
                    gap = sum(min(8., row.get(g, 8.)) for g, row in zip(word, view[end-len(word):end]))
                    arcs[word] = (prior, gap)
            # A missing unigram may still be part of a multi-character word.
            if not any(len(w) == 1 for w in arcs):
                arcs[""] = (10., 8.)
            phone.append(extend(phone, arcs, width, 0.))
            arcs.pop("", None)
            for u, cost in view[end-1].items():
                arcs.setdefault(u, (4.5, cost))
            original.append(min(original[-len(w)] + prior for w, (prior, _) in arcs.items()
                                if w and text[:end].endswith(w)))
            joint.append(extend(joint, arcs, width, .85))
        records.append(Span(text, columns, [], [], [], []))
    if all(t != draft for t, _, _ in joint[-1]):
        # Reserve a slot for the unmodified transcription in both short
        # and long utterances. This path is never constructed from a label.
        joint[-1][-1] = (draft, original[-1], 0.)
    return records, phone[-1], joint[-1]


def build_spans(index, draft, peaks, size, paths, width):
    for match in TOKEN.finditer(draft):
        text = match.group()
        if not HAN.fullmatch(text):
            yield Span(text, [], [], [], [], [])
            continue
        # Equal-sized pieces avoid an arbitrary one-character final composition.
        blocks = math.ceil(len(text)/size)
        view = characters(text, peaks[match.start():match.end()])
        voice = readings(text, view)
        for step in range(blocks):
            i, j = step*len(text)//blocks, (step+1)*len(text)//blocks
            raw = text[i:j]
            words = spell(index, voice[i:j], paths, width)
            options = [w for w, _, _ in words]
            char_cost = [sum(min(slot.get(c, 8.), 8.) for slot, c in zip(view[i:j], w))
                         for w in options]
            yield Span(raw, voice[i:j], options, [z for _, z, _ in words],
                       [z for _, _, z in words], char_cost)


def assess(reference, draft, spans, *, fixed_spans=True):
    from analyze_unified_csw import align

    target = tokenize_for_mer(reference)
    seq = tokenize_for_mer(draft)
    baseline = _levenshtein(target, seq)
    records = Counter(chars=len(target), errors=baseline)
    if fixed_spans:
        pure = "".join(s.choices[0] if s.choices else "" if s.codes else s.raw for s in spans)
        records["unscored"] = sum(len(s.raw) for s in spans if s.codes and not s.choices)
        records["dictionary"] = _levenshtein(target, tokenize_for_mer(pure))
    if not HAN.fullmatch(draft) or not all(HAN.fullmatch(s) and len(s) == 1 for s in target):
        return records
    pos, _, _ = align(seq, target)
    truth = sounds("".join(target))
    cursor = 0
    for s in spans:
        at = pos[cursor:cursor+len(s.raw)]
        cursor += len(s.raw)
        for k, col, c in zip(at, s.codes, s.raw, strict=True):
            if k is None:
                continue
            records["aligned"] += 1
            records["top_reading"] += truth[k] == next(iter(col))
            records["in_readings"] += truth[k] in col
            if c != target[k]:
                records["substitutions"] += 1
                records["same_sound"] += next(iter(col)) == truth[k]
        if not fixed_spans or None in at or at[-1]-at[0]+1 != len(at):
            continue
        answer = "".join(target[k] for k in at)
        records["spans"] += 1
        records["aligned_units"] += len(at)
        records["reachable"] += answer in s.choices
        records["unchanged"] += answer == s.raw
        records["lost"] += answer == s.raw and answer not in s.choices
        records["rescuable"] += answer != s.raw and answer in s.choices
        records["raw_span_edits"] += _levenshtein(answer, s.raw)
        records["potential_edits"] += min(_levenshtein(answer, proposal) for proposal in [s.raw, *s.choices])
    return records


def sentences(spans, width, *, anchored):
    paths = [("", 0., 0.)]
    for s in spans:
        alts = list(zip(s.choices, s.penalty, s.char_cost, strict=True))
        if not s.codes:
            alts = [(s.raw, 0., 0.)]
        elif anchored:
            if s.raw not in s.choices:
                # A rare word missing from the keyboard must still compete.
                alts.append((s.raw, math.log1p(len(s.choices)), 0.))
        elif not alts:
            alts.append(("", 0., 0.))
        pool = [(base+w, prior+p, penalty+c)
                for base, prior, penalty in paths for w, p, c in alts]
        paths = heapq.nsmallest(width, pool, key=lambda row: row[1]+(.85*row[2] if anchored else 0.))
    if anchored:
        original = "".join(s.raw for s in spans)
        if not any(item[0] == original for item in paths):
            paths[-1] = (original, sum(next((p for w, p in zip(s.choices, s.penalty)
                                           if w == s.raw), math.log1p(len(s.choices))) for s in spans), 0.)
    return paths


def paths_for(index, text, options, size, paths, width):
    spans = list(build_spans(index, text, options, size, paths, width))
    plain_rows = sentences(spans, width, anchored=False)
    joint_rows = sentences(spans, width, anchored=True)
    return spans, plain_rows, joint_rows


def score_paths(net, paths, control, typed=None):
    # Both searches share the same BOS-only keyboard score. The speech labels
    # cannot supply any part of the left context, even on the first segment.
    words = list(dict.fromkeys(word for group in (paths, control) for word, _, _ in group))
    if len(words) > 1:
        start = net.forward(typed or [BOS_ID])
        choices = [word for word in words if word]
        values = dict(zip(choices, net.rank(start, choices, normalize=True, eos=typed is not None), strict=True))
        values[""] = -math.inf
    else:
        values = {words[0]: 0.}

    def choose(group, lm, lexical, acoustic):
        return max(group, key=lambda r: lm*values[r[0]]-lexical*r[1]-acoustic*r[2])[0]

    return {
        "phone_lm": choose(paths, 1., 0., 0.),
        "phone_joint": choose(paths, 1., .5, 0.),
        "anchored_lm": choose(control, 1., 0., 0.),
        "anchored_joint": choose(control, .5, .25, 1.),
    }


def read_rows(source):
    """Read packed development alignments or the output of collect_phonetic_evidence.py."""
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as f:
        if ".jsonl" in source.suffixes:
            return [(group, round(sec*16000), ref, text, alts)
                    for group, text, ref, sec, _, alts in map(json.loads, f)
                    if group in ("cmn", "fleurs_dev")]
        return json.load(f)


def run(args):
    library = args.native / ("libsongyan_mobile.dylib" if sys.platform == "darwin" else "libsongyan_mobile.so")
    rows = read_rows(args.recordings)
    sample = np.arange(len(rows))
    if args.limit:
        sample = np.sort(np.random.default_rng(333).choice(len(rows), args.limit, replace=False))
    index = WordIndex(args.index) if args.word_paths else Spelling(library, args.index)
    search = word_paths if args.word_paths else paths_for
    net = Session(library, args.keyboard) if args.keyboard else None
    tokenizer = SongyanUnifiedTokenizer.load(args.tokenizer) if args.tokenizer else None
    local = threading.local()
    children = []

    def worker(i):
        _, _, _, draft, alts = rows[i]
        spans, plain_rows, joint = search(index, draft, alts, args.size, args.paths, args.width)
        variants = {"ctc": draft, "lexicon": plain_rows[0][0], "anchored": joint[0][0]}
        if net:
            if not hasattr(local, "net"):
                local.net = net.new_context(512)
                children.append(local.net)
            scores = score_paths(local.net, plain_rows, joint)
            variants.update(scores)
            if tokenizer:
                # Non-Chinese portions pass through in their observed order.
                syllables = [plain(next(iter(col))) if s.codes else s.raw
                             for s in spans for col in (s.codes or [None])]
                typed = tokenizer.encode_ime_pinyin("", syllables, "", add_eos=False)
                rescore = score_paths(local.net, plain_rows, joint, typed)
                variants.update({"ime_"+k: v for k, v in rescore.items()})
        reference = rows[i][2]
        counts = assess(reference, draft, spans, fixed_spans=not args.word_paths)
        labels = tokenize_for_mer(reference)
        edits = {v: _levenshtein(labels, tokenize_for_mer(v)) for v in
                 {s[0] for s in plain_rows + joint} | {draft}}
        totals = {k: edits[v] for k, v in variants.items()}
        for k, group in (("phone_oracle", plain_rows), ("anchored_oracle", joint)):
            totals[k] = min(edits[v[0]] for v in group)
        return counts, totals

    found = Counter()
    results = defaultdict(list)
    start = monotonic()
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for i, (counts, scores) in enumerate(pool.map(worker, sample), 1):
                found.update(counts)
                for key, distance in scores.items():
                    results[key].append(100*distance/max(1, counts["chars"]))
                if i % 100 == 0:
                    print("Decoded", i, len(sample), round(monotonic()-start, 2), flush=True)
    finally:
        for child in children:
            child.close()
        if net:
            net.close()
        index.close()
    print("Coverage", dict(found), flush=True)
    for k, errors in results.items():
        deltas = np.asarray(errors)-np.asarray(results["ctc"])
        print(k, len(errors), round(float(np.mean(errors)),4), int((deltas < -1e-5).sum()),
              int((deltas > 1e-5).sum()), flush=True)
    if args.results:
        np.savez_compressed(args.results, indices=sample, **results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("native", "recordings", "index", "keyboard", "results", "tokenizer"):
        parser.add_argument("--"+name, type=Path, required=name in ("native", "recordings", "index"))
    for name, default in (("size", 6), ("paths", 3), ("width", 12), ("workers", 1), ("limit", 0)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--word-paths", action="store_true", help="Search exact words across syllable boundaries")
    options = parser.parse_args()
    if options.tokenizer and not options.keyboard:
        parser.error("--tokenizer requires --keyboard")
    if min(options.size, options.paths, options.width, options.workers) < 1:
        parser.error("Use a positive span length, beam sizes and worker count")
    run(options)
