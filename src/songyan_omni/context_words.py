"""Optional caller-supplied phrases for dictation. The phrase order carries no prior."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import re

from .data_utils import to_simplified


PARTS = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?|[\u3400-\u9fff]|[0-9]")
HAN = re.compile(r"[\u3400-\u9fff]")


def lexicon(path):
    syllables, scores = {}, {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            word, code, value = line.rstrip().split("\t")[:3]
            if len(word)==1 and float(value)>scores.get(word, -float("inf")):
                scores[word] = float(value)
                syllables[word] = code
    return syllables


class Edits:
    """Incremental edit distances to a fixed pattern as words are appended."""

    def __init__(self, pattern):
        self.size = len(pattern)
        self.last = 1 << (self.size-1)
        self.rows = defaultdict(int)
        for i, c in enumerate(pattern):
            self.rows[c] |= 1 << i

    def ends(self, units, start):
        plus, minus, cost = -1, 0, self.size
        n = 0
        for j in range(start, len(units)):
            word = units[j]
            n += len(word)
            if n > self.size*1.65+1:
                break
            for c in word:
                x = self.rows[c] | minus
                bits = (((x & plus)+plus) ^ plus) | x
                inc = minus | ~(bits | plus)
                dec = plus & bits
                cost += bool(inc & self.last) - bool(dec & self.last)
                inc = (inc << 1) | 1
                plus = (dec << 1) | ~(bits | inc)
                minus = bits & inc
            if n >= .5*self.size:
                yield j+1, cost


@dataclass(frozen=True)
class Match:
    first: int
    end: int
    phrase: str
    error: float
    length: int


class Readings:
    def __init__(self, syllables, phones):
        self.syllables, self.phones = syllables, phones

    @lru_cache(maxsize=65536)
    def sound(self, word):
        if HAN.fullmatch(word):
            return self.syllables.get(word, word)
        # Compare phone IDs for known words, spellings for names outside the lexicon.
        if word in self.phones:
            return "".join(chr(0xe000+i) for i in self.phones[word])
        return word

    def matches(self, text, phrases):
        parts = list(PARTS.finditer(text))
        words = [to_simplified(m.group().casefold()) for m in parts]
        heard = [self.sound(w) for w in words]
        for phrase in sorted(set(phrases)):
            terms = PARTS.findall(to_simplified(phrase.casefold()))
            if not terms:
                continue
            pattern = "".join(terms)
            sound = "".join(self.sound(w) for w in terms)
            same = {i for i in range(len(words)) if words[i:i+len(terms)] == terms}
            if same:
                # A present term is not evidence that another word must be changed.
                continue
            spans = {}
            for canonical, units in ((pattern, words), (sound, heard)):
                edits = Edits(canonical)
                for i in range(len(units)):
                    for end, cost in edits.ends(units, i):
                        error = cost/max(1, edits.size)
                        if error <= .5:
                            score = error + .025*abs(end-i-len(terms))
                            spans[i,end] = min(score, spans.get((i,end), 1.))
            if spans:
                i, j = min(spans, key=spans.get)
                yield Match(parts[i].start(), parts[j-1].end(), phrase, spans[i,j], len(sound))


def apply(text, matches, threshold):
    valid = []
    for m in matches:
        if m.error > threshold or m.length < 4 or (m.length < 7 and m.error > .1):
            continue
        valid.append(m)
    chosen = []
    for m in sorted(valid, key=lambda x: (x.error, -x.length)):
        if any(k.first < m.end and k.end > m.first for k in chosen):
            continue
        chosen.append(m)
    for m in sorted(chosen, key=lambda x:-x.first):
        text = text[:m.first]+m.phrase+text[m.end:]
    return text
