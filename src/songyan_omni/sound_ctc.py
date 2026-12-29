"""Training-only English phone or spelling CTC on a bilingual acoustic sequence."""

import re
import string
import unicodedata
from pathlib import Path

import torch
from torch import nn

from .pronunciation import Pronunciation

ARPABET = "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
SYMBOLS = ["<blank>", "<han>", "<digit>", *string.ascii_lowercase, *ARPABET]
TOKEN = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|[\u3400-\u9fff]|[0-9]")
INDEX = {s: i for i, s in enumerate(SYMBOLS)}


def dictionary(path: Path):
    """Read the primary unstressed US pronunciations from the CMUdict text file."""
    words = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            row = line.partition("#")[0].split()
            if not row or row[0].endswith(")"):
                continue
            words[row[0].lower()] = tuple(INDEX[p.rstrip("012")] for p in row[1:])
    return words


class EnglishCTC(nn.Module):
    """Hold audio timing, output size and the original spelling loss fixed across both arms."""

    def __init__(self, dim, cmudict=None):
        super().__init__()
        self.lexicon = dictionary(cmudict) if cmudict else {}
        self.readout = nn.Linear(dim, 2*len(SYMBOLS))
        # Both heads start with the same blank preference on unvoiced frames.
        with torch.no_grad():
            self.readout.bias.view(2, -1)[:, 0].fill_(2.)

    def targets(self, text):
        result, english = [], False
        for word in TOKEN.findall(unicodedata.normalize("NFKC", text).replace("’", "'")):
            if not word.isascii():
                # The existing Pinyin and Jyutping CTC supplies full syllable identities.
                result.append(INDEX["<han>"])
            elif word.isdecimal():
                result.append(INDEX["<digit>"])
            else:
                english = True
                # Unseen names and initialisms retain their letters. A normal word in the
                # lexicon can have a different reading as an acronym, e.g. US or IT.
                initialism = word.isupper() and 2 <= len(word) <= 4
                ids = None if initialism else self.lexicon.get(word.lower())
                result.extend(ids or [INDEX[c] for c in word.lower() if c != "'"])
        return result if english else []

    def forward(self, frames, lengths, texts):
        targets = [self.targets(t) for t in texts]
        keep = [i for i, units in enumerate(targets) if units]
        if not keep:
            return frames.sum()*0., 0, 0
        active = frames.index_select(0, torch.tensor(keep, device=frames.device))
        scores = self.readout(active).reshape(len(keep), -1, len(SYMBOLS))
        loss, skipped = Pronunciation.loss_from_targets(
            scores, [lengths[i] for i in keep], [targets[i] for i in keep])
        return loss, len(keep)-skipped, skipped
