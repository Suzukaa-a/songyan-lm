"""Train the same intermediate states to predict syllables and English spelling from speech or keys."""

from functools import lru_cache
import re

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import BYTE_OFFSET, PHONETIC_START

LEXICAL = re.compile(r"[\u3400-\u9fff]+|[a-z]+")
IGNORE = -100


class PronunciationForecast(nn.Module):
    """Read a causal hidden state. Reference tokens are used only to build loss targets."""

    def __init__(self, phones, width, letters=4):
        super().__init__()
        self.phones = phones
        self.letters = letters
        self.first = nn.Linear(width, len(phones.rows))
        # Each subsequent position reads the same state, including those inside a single BPE piece.
        self.spelling = nn.Linear(width, (letters-1)*27)
        self.pieces = []
        for i, raw in enumerate(phones.tok.id_to_bytes):
            piece = raw.decode("utf8", errors="replace") if BYTE_OFFSET <= i < PHONETIC_START else "\0"
            self.pieces.append(piece.lower())

    @lru_cache(maxsize=16384)
    def word(self, word, lang):
        if word[0].isascii():
            chars = [ord(c)-96 for c in word]
            # Zero denotes the word boundary. No target after a word boundary may leak from the next word.
            return tuple((self.phones.lookup[self.phones.spelling[c]], *chars[j+1:j+self.letters],
                          *([0] if len(chars)-j < self.letters else [])) for j, c in enumerate(word))
        sounds = self.phones.syllabify(word, lang)
        ids = self.phones.syllables[lang]
        return tuple((self.phones.lookup[ids[s]],) if s in ids else () for s in sounds)

    def row_targets(self, ids, dialect):
        """Resolve polyphones in context. Align each piece to its first pronounceable character."""
        segments = [self.pieces[i] for i in ids]
        owners = [i for i, segment in enumerate(segments) for _ in segment]
        result = [()] * len(ids)
        for match in LEXICAL.finditer("".join(segments)):
            labels = self.word(match[0], dialect)
            for j, label in enumerate(labels, match.start()):
                owner = owners[j]
                if label and not result[owner]:
                    result[owner] = label
                    # Training text varies in Han/Latin spacing. At an intervening space,
                    # also ask for the first sound before the space is predicted.
                    if j == match.start() and owner and segments[owner-1].isspace():
                        result[owner-1] = label
        return result

    def targets(self, languages, width, ix, labels):
        rows = (ix // width).tolist()
        ids = labels.tolist()
        result = []
        start = 0
        while start < len(ids):
            end = start+1
            while end < len(ids) and rows[end] == rows[start]:
                end += 1
            dialect = "yue" if languages[rows[start]] in ("jp", "yue") else "cmn"
            result.extend(self.row_targets(ids[start:end], dialect))
            start = end
        dense = [(*items, *([IGNORE]*(self.letters-len(items)))) for items in result]
        return torch.tensor(dense, device=labels.device, dtype=torch.long).view(-1, self.letters)

    def forward(self, states, targets):
        x = F.rms_norm(states.float(), (states.size(-1),))
        first = self.first(x).float()
        tail = self.spelling(x).float().reshape(-1, 27)

        def cost(logits, y):
            total = F.cross_entropy(logits, y, reduction="sum", ignore_index=IGNORE)
            return total / (y != IGNORE).sum().clamp_min(1)

        return cost(first, targets[:, 0]), cost(tail, targets[:, 1:].reshape(-1))
