"""An opt-in control for short, recurring phrases in public English speech.

The strict EvalIsolator remains the default. No evaluation text is needed to
establish phrase frequency. Only count speakers in the named training splits.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
import hashlib
import re

from .eval_isolator import EvalIsolator, normalize_for_isolation

TRAINING = frozenset({"openslr/librispeech_asr:train.100", "openslr/librispeech_asr:train.360",
                      "facebook/voxpopuli:en/train"})


@lru_cache(maxsize=200_000)
def _fingerprint(fragment: str) -> str:
    return hashlib.blake2b(fragment.encode("utf-8"), digest_size=8).hexdigest()


class EnglishSpeechControl:
    def __init__(self, held: EvalIsolator):
        self.held = held
        self.speakers = defaultdict(set)

    def _overlaps(self, text):
        # Preserve the positions of complete English words in the same
        # punctuation-free coordinate system as the existing exclusion index.
        if not re.fullmatch(r"[a-zA-Z\s'.,?!-]+", text):
            return None
        words = [s for token in text.split() if (s := normalize_for_isolation(token))]
        ends = []
        offset = 0
        for word in words:
            offset += len(word)
            ends.append(offset)
        plain = "".join(words)
        spans = []
        for i in range(len(plain)-11):
            if _fingerprint(plain[i:i+12]) not in self.held.ngram_hashes:
                continue
            # Keep single-word collisions, including proper names, out entirely.
            if bisect_right(ends, i) == bisect_right(ends, i+11):
                return None
            if spans and i <= spans[-1][1]:
                spans[-1][1] = i+12
            else:
                spans.append([i, i+12])
        phrases = []
        for start, stop in spans:
            first, last = bisect_right(ends, start), bisect_right(ends, stop-1)
            if stop-start >= 20 or last-first >= 5 or (first == 0 and last == len(words)-1):
                return None
            phrases.append(tuple(words[first:last+1]))
        return phrases

    def observe(self, text, source, uid, speaker):
        if source not in TRAINING or not speaker or not uid:
            raise ValueError("Only labelled training speakers can establish independent phrase frequency")
        blocked, why = self.held.is_leaked(text, source_tag=source, audio_id=uid)
        if not blocked or why != "ngram12_overlap":
            return
        for phrase in self._overlaps(text) or ():
            self.speakers[phrase].add((source.partition(":")[0], str(speaker)))

    def decision(self, text, source, uid):
        """Return an auditable category. Callers opt in to the recurring-phrase class."""
        if source not in TRAINING or not uid:
            return "not_public_training"
        blocked, why = self.held.is_leaked(text, source_tag=source, audio_id=uid)
        if not blocked:
            return "strict"
        if why != "ngram12_overlap":
            return why.partition(":")[0]
        phrases = self._overlaps(text)
        if phrases and all(len(self.speakers.get(p, ())) >= 3 for p in phrases):
            return "recurring_phrase"
        return why
