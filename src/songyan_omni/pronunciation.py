"""Phonetic and English spelling targets tied to the keyboard's input embeddings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import string
import unicodedata

import torch
from torch.nn import functional as F

from .data_utils import VerifiedPhoneticViterbi
from .tokenizer import CTC_BLANK_ID, UNK_ID

HAN = re.compile(r"[\u3400-\u9fff]+")
PARTS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


class Pronunciation:
    def __init__(self, tok, directory: Path):
        self.tok = tok
        self.spelling = {c: tok.encode(c)[0] for c in string.ascii_lowercase + string.digits}
        self.syllables = {"cmn": tok.pinyin_to_id, "yue": tok.jyutping_to_id}
        self.lexicons = {
            lang: VerifiedPhoneticViterbi.from_tsv(directory / name, frozenset(self.syllables[lang]))
            for lang, name in (("cmn", "v9_word_py.tsv.gz"), ("yue", "jyutping_lexicon.tsv.gz"))
        }
        self.rows = [CTC_BLANK_ID, UNK_ID, *self.spelling.values(), *tok.pinyin_to_id.values(),
                     *tok.jyutping_to_id.values()]
        self.lookup = {k: i for i, k in enumerate(self.rows)}
        self.languages = [-1] * len(self.rows)
        for c in string.ascii_lowercase:
            self.languages[self.lookup[self.spelling[c]]] = 1
        for name, category in (("cmn", 0), ("yue", 2)):
            for idx in self.syllables[name].values():
                self.languages[self.lookup[idx]] = category

    @lru_cache(maxsize=65536)
    def syllabify(self, text, lang):
        lex = self.lexicons[lang]
        syllables = lex.convert(text)
        if syllables:
            return tuple(syllables)
        # One unknown character must not erase an utterance's other acoustic targets.
        return tuple((lex.convert(c) or (None,))[0] for c in text)

    def encode(self, text, lang):
        dialect = "yue" if lang == "yue" else "cmn"
        units = []
        for s in PARTS.findall(unicodedata.normalize("NFKC", text).lower()):
            if HAN.fullmatch(s):
                units.extend(self.syllables[dialect].get(p, UNK_ID) for p in self.syllabify(s, dialect))
            else:
                units.extend(self.spelling[c] for c in s)
        return [self.lookup[u] for u in units]

    def loss(self, logits, lengths, texts, languages):
        targets = [self.encode(t, lang) for t, lang in zip(texts, languages, strict=True)]
        return self.loss_from_targets(logits, lengths, targets)

    @staticmethod
    def loss_from_targets(logits, lengths, targets):
        steps = [n * 2 for n in lengths]
        keep = [i for i, r in enumerate(targets)
                if len(r) + sum(a == b for a, b in zip(r, r[1:])) <= steps[i]]
        if not keep:
            return logits.sum() * 0., len(targets)
        if len(keep) != len(targets):
            logits = logits[keep]
        y = torch.tensor([u for i in keep for u in targets[i]], device=logits.device, dtype=torch.long)
        sizes = [len(targets[i]) for i in keep]
        # A fixed weight per acoustic frame avoids large gradients for short or empty transcripts.
        logp = logits.float().log_softmax(-1).transpose(0, 1)
        loss = F.ctc_loss(logp, y, [steps[i] for i in keep], sizes, blank=0, reduction="sum")
        return loss / sum(steps[i] for i in keep), len(targets) - len(keep)



def score_transcripts(phones, logits, lengths, groups):
    """Return the acoustic CTC cost for each candidate without access to the reference language."""
    targets, repeats, indices = [], [], []
    for i, group in enumerate(groups):
        # Share the logits across paths by gathering only the labels needed by the current batch.
        for text, _, _ in group:
            for language in ("cmn", "yue"):
                target = phones.encode(text, language)
                targets.append(target)
                repeats.append(2*lengths[i])
                indices.append(i)
    y = torch.tensor([j for t in targets for j in t], dtype=torch.long, device=logits.device)
    idx = torch.tensor(indices, device=logits.device)
    logp = logits.float().log_softmax(-1)
    # Restrict the class dimension after log normalization, preserving the true sequence likelihood.
    rows, inverse = torch.unique(torch.cat((y.new_zeros(1), y)), sorted=True, return_inverse=True)
    factors = logp.index_select(2, rows).index_select(0, idx).transpose(0, 1)
    costs = F.ctc_loss(factors, inverse[1:], repeats, list(map(len, targets)), blank=0, reduction="none")
    return costs.view(len(groups), -1, 2).amin(-1).tolist()


def rescore(group, costs, weight):
    import math
    if weight == 0:
        return group[0][0]
    best_cost = min(costs)
    if not math.isfinite(best_cost):
        return group[0][0]
    ranked = [(value - weight * (nll-best_cost)) / ((5. + length)/6.)**.6
              for (_, value, length), nll in zip(group, costs, strict=True)]
    return group[max(range(len(group)), key=ranked.__getitem__)][0]

class HomophoneLoss:
    """Rank spelling alternatives given the same Mandarin or Cantonese pronunciation."""

    def __init__(self, phones: Pronunciation, device):
        from collections import defaultdict

        table = torch.zeros(2, phones.tok.vocab_size, dtype=torch.long)
        groups = [[0]]
        for dialect, lang in enumerate(("cmn", "yue")):
            readings = defaultdict(set)
            peers = defaultdict(set)
            for word, (sounds, _) in phones.lexicons[lang].word_syls.items():
                for ch, sound in zip(word, sounds, strict=True):
                    tid = phones.tok.unicode_char_to_id.get(ch)
                    if tid is not None and HAN.fullmatch(ch):
                        readings[tid].add(sound)
                        peers[sound].add(tid)
            for tokens in peers.values():
                if len(tokens) > 1:
                    # Polyphonic characters may compete but cannot specify the group from the label alone.
                    anchors = [t for t in tokens if len(readings[t]) == 1]
                    table[dialect, anchors] = len(groups)
                    groups.append(sorted(tokens))
        width = max(map(len, groups))
        self.options = torch.tensor([g + [-1] * (width-len(g)) for g in groups], device=device)
        self.table = table.to(device)

    def __call__(self, logits, target, ix, width, languages):
        dialect = target.new_tensor([int(lang in ("jp", "yue")) for lang in languages])
        group = self.table[dialect[ix // width], target]
        tokens = self.options[group]
        scores = logits.gather(1, tokens.clamp_min(0)).float().masked_fill(tokens < 0, -torch.inf)
        active = group.ne(0)
        gold = logits.gather(1, target[:, None]).flatten().float()
        cost = (scores.logsumexp(-1) - gold).masked_fill(~active, 0.)
        picked = tokens.gather(1, scores.argmax(1, keepdim=True)).flatten()
        n = active.sum()
        return cost.sum() / n.clamp_min(1), (active & picked.eq(target)).sum(), n

