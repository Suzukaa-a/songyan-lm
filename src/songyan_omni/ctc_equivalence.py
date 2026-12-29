"""Training-only marginalization of case, script and optional punctuation for CTC."""

from collections import defaultdict
import re
import unicodedata

import torch

from .data_utils import to_simplified


def spelling(piece):
    text = unicodedata.normalize("NFKC", piece)
    # The tokenizer can emit a word boundary separately, as in "a way" versus "away".
    if text == " ":
        return text
    if not text.strip(" \t，。、！？…；：,.!?;:\"“”()（）「」—~"):
        return ""
    # Do not strip a leading space. " or" starts a word and "or" can finish a word.
    return to_simplified(text).lower()


def transcript(text):
    # Only map out-of-vocabulary variants. Keep Cantonese vocabulary and sentence order intact.
    return text.translate(str.maketrans({"噉": "咁", "揾": "搵", "～": "，", "⋯": "…", "–": "-"}))


def spoken_word_starts(text):
    """Format word boundaries for the acoustic tokenizer, preserving the original words."""
    # The standalone or leading-space piece is a word onset. Tokenizing a
    # mixed transcript without it teaches a suffix where the next word begins.
    return re.sub(r"(?<=[\u3400-\u9fff，。、！？：；…!?;:])(?=[a-z])", " ", text.lower())


class EquivalentCTC:
    """Several readout rows can represent the same scored symbol, including the blank.

    Sum their path probabilities before CTC. The model still predicts the original surface
    forms at inference. Group equal-sized sets so no padded batch × time × vocab × variants
    tensor is needed.
    """

    def __init__(self, pieces, device):
        groups = defaultdict(list)
        groups[""].append(0)
        for index, piece in enumerate(pieces[1:], 1):
            groups[spelling(piece)].append(index)
        ordered = [groups.pop("")] + sorted(groups.values(), key=len)
        self.classes = {src: dst for dst, group in enumerate(ordered) for src in group}
        self.leaders = torch.tensor([g[0] for g in ordered], device=device)
        sizes = defaultdict(list)
        for group in ordered[1:]:
            sizes[len(group)].append(group)
        self.blank = torch.tensor(ordered[0], device=device)
        self.batches = [(size, torch.tensor(rows, device=device).flatten()) for size, rows in sizes.items()]

    def targets(self, labels):
        return [self.classes[i] for i in labels if self.classes[i]]

    def merge(self, logits):
        blank = logits.index_select(-1, self.blank).logsumexp(-1, keepdim=True)
        columns = [blank]
        for size, indices in self.batches:
            x = logits.index_select(-1, indices)
            columns.append(x if size == 1 else x.unflatten(-1, (-1, size)).logsumexp(-1))
        return torch.cat(columns, -1)
