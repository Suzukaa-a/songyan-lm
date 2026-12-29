"""Fit a SenseVoiceSmall CTC readout to the same text rows as keyboard inference."""

from collections import Counter
from itertools import groupby
import re

from .tokenizer import ASCII_START, CHAR_START, PHONETIC_START, SongyanUnifiedTokenizer


def source_pieces(labels):
    """SentencePiece's boundary marker occupies a real space in the shared vocabulary."""
    return [b"" if re.fullmatch(r"<.*>", s) else s.replace("▁", " ").encode() for s in labels]


def fit_vocabulary(original, pieces, counts, typing_weight, *, mixed=False, cover=False):
    """Keep existing row numbers wherever possible, including every single ASCII key."""
    rows = original.id_to_bytes.copy()
    reward = Counter()
    n_audio = sum(counts["speech"])
    n_key = sum(counts["typing"])
    for data, n in zip(pieces, counts["speech"], strict=True):
        reward[data] += n / n_audio
    for i in range(CHAR_START, PHONETIC_START):
        reward[rows[i]] += typing_weight * counts["typing"][i] / n_key

    def fill(first, last, source):
        current = set(rows[first:last])
        source = set(source)
        options = current.union(source)

        def key(data):
            single_key = len(data) == 1 and data.isascii()
            return single_key, cover and data in source, reward[data], data in current, data
        chosen = set(sorted(options, key=key, reverse=True)[:last-first])
        extra = iter(sorted(chosen - current))
        for i in range(first, last):
            if rows[i] not in chosen:
                rows[i] = next(extra)

    if mixed:
        # Keep complete word boundaries. Omitting leading spaces can turn two English
        # words into a new word even if the letters were recognized correctly.
        def compatible(s):
            if s.isascii():
                return bool(s)
            ch = s.decode()
            return len(ch) == 1 and not "가" <= ch <= "힣"
        fill(CHAR_START, PHONETIC_START, (s for s in pieces if compatible(s)))
        # New English suffixes like “gan” can split previously familiar Pinyin input.
        # They stay available to both modalities as text, never as a key abbreviation.
        text_only = [i for i in range(CHAR_START, PHONETIC_START)
                     if rows[i] != original.id_to_bytes[i] and rows[i].isascii()]
        return SongyanUnifiedTokenizer(rows, mixed_text=True, text_only_ascii=text_only)

    fill(CHAR_START, ASCII_START, (s for s in pieces if not s.isascii() and len(s.decode()) == 1))
    fill(ASCII_START, PHONETIC_START, (s for s in pieces if s and s.isascii()))
    return SongyanUnifiedTokenizer(rows)


def readout_rows(tok, pieces):
    """The blank is row zero. Exclude query tags and byte fallback fragments."""
    mapping = {tok.id_to_bytes[i]: i for i in range(CHAR_START, PHONETIC_START)}
    return [(0, 0)] + [(i, mapping[s]) for i, s in enumerate(pieces) if i and s and s in mapping]


def collapse_path(path, target_rows):
    return [target_rows[i] for i, _ in groupby(path) if i]


def retained(original, tok, pieces, counts):
    matching = [i for i, _ in readout_rows(tok, pieces) if i]
    kept = [i for i, (a, b) in enumerate(zip(original.id_to_bytes, tok.id_to_bytes, strict=True)) if a == b]
    return dict(compatible_rows=len(matching), replaced=tok.vocab_size-len(kept),
                speech_percent=100*sum(counts["speech"][i] for i in matching)/sum(counts["speech"]),
                typing_percent=100*sum(counts["typing"][i] for i in kept)/sum(counts["typing"]))


def unalignable(ids, allowed, frames):
    if any(t not in allowed for t in ids):
        return "unknown" if 0 in ids else "excluded"
    if len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) > frames:
        return "short"
    return None
