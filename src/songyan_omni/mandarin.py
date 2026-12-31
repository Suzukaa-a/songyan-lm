"""A speech-only sequence reader whose emissions expand into keyboard tokens."""

import json
from pathlib import Path
import re

import torch
from torch import nn

from .aligned import AlignedModel, NativeTranscriptControl
from .data_utils import caption_units as caption_units
from .tokenizer import BYTE_OFFSET, PHONETIC_START, EOS_ID, _gpt2_unicode_to_bytes


# Speech row IDs are 32-bit. Only the paths back to keyboard IDs use uint16.
MAX_EMISSIONS = 131072
DISCOURSE_MARKERS = frozenset("啊嗯呃额噢哦喔哎呀诶哇哟唉咦嘛呐哈欸啦咯唷呗呦哼咳嘻咧哩")


def source_bytes(source):
    table = json.loads((Path(source)/"vocab.json").read_text())
    decode = _gpt2_unicode_to_bytes()
    return {k:bytes(decode[ch] for ch in text) for text,k in table.items()}


def bilingual_units(primary, pieces):
    """Keep Mandarin IDs stable and append the English source merges in order."""
    used = set(primary)
    return [*primary, *sorted(i for i, raw in pieces.items()
                              if i not in used and len(raw) <= 32 and raw.isascii())]


def mandarin_units(pieces, counts, limit, *, switches=None, switch_weight=.3):
    """Keep byte fallback and CJK prefixes even for unseen names."""
    if not 256 <= limit <= MAX_EMISSIONS-BYTE_OFFSET or len(pieces) < limit:
        raise ValueError("Choose a speech inventory within the mobile projection size")

    def priority(k):
        b = pieces[k]
        if len(b)==1 or (len(b)==2 and 0xe3<=b[0]<=0xe9 and b[1]&192==128):
            return (0,k)
        try:
            text = b.decode()
        except UnicodeDecodeError:
            text = ""
        han = text and all("\u3400"<=c<="\u9fff" for c in text)
        if han and len(text)==1 and counts[k]:
            return (1,k)
        if not han and not b.isascii() and counts[k]>=2:
            return (2,k)
        if switches is not None:
            # Preserve trained characters, then let Latin wordpieces compete
            # with Han phrases. Unseen phrases must not evict common words.
            return (3,-counts[k]-switch_weight*switches[k],k)
        return (3 if han else 4,-counts[k],k)

    # Order the byte rows by byte value. The keyboard and internal decoder
    # can then share the exact same one-byte fallback.
    raw = {value:i for i,value in pieces.items() if len(value)==1}
    singles = [raw[bytes([b])] for b in range(256)]
    ranked = sorted((i for i,b in pieces.items() if len(b)>1),key=priority)
    return singles+ranked[:limit-len(singles)]


def homophone_choices(pieces, *, offset=BYTE_OFFSET):
    """Index same-tone competitors in the acoustic vocabulary, including wordpieces."""
    from collections import defaultdict
    from pypinyin import Style, pinyin
    from .data_utils import to_simplified

    by_sound = defaultdict(set)
    spellings = {}
    for i, piece in enumerate(pieces, offset):
        try:
            text = piece.decode()
        except UnicodeDecodeError:
            continue
        if not re.fullmatch(r"[\u3400-\u9fff]+", text):
            continue
        text = spellings[i] = to_simplified(text)
        # Avoid the Cartesian product of polyphonic readings inside phrases.
        readings = pinyin(text, style=Style.TONE3, heteronym=len(text) == 1,
                          neutral_tone_with_five=True)
        if len(text) == 1:
            for syllable in readings[0]:
                by_sound[(syllable,)].add(i)
        else:
            by_sound[tuple(s[0] for s in readings)].add(i)

    groups = [set() for _ in range(offset+len(pieces))]
    for ids in by_sound.values():
        for i in ids:
            # Script variants that score identically must not compete.
            groups[i].update(j for j in ids if spellings[j] != spellings[i])
    width = 1 + max(map(len, groups))
    return torch.tensor([[i, *sorted(g), *([-1]*(width-1-len(g)))] for i,g in enumerate(groups)])


def homophone_loss(logits, targets, choices):
    """Negative log probability of the original spelling given its pronunciation."""
    selected = choices.index_select(0, targets)
    scores = logits.gather(1, selected.clamp_min(0)).float().masked_fill(selected < 0, -torch.inf)
    # A row with no competitors contributes zero. Keep the same token denominator
    # as the main objective, including for short and code-switched utterances.
    return (scores.logsumexp(-1) - scores[:, 0]).mean()


def han_alternatives(pieces, *, offset=BYTE_OFFSET):
    """Map complete Han pieces to their length and simplified spelling class."""
    from .data_utils import to_simplified

    names = {}
    rows = [(0, 0)]*offset
    for piece in pieces:
        value = piece.decode(errors="replace")
        if not re.fullmatch(r"[\u3400-\u9fff]+", value):
            rows.append((0, 0))
            continue
        word = to_simplified(value)
        rows.append((len(word), names.setdefault(word, len(names)+1)))
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def competing_words(scores, labels, positions, width, batch, table):
    # A prefix and a longer word can represent the same continuation. Only
    # compare complete, equally long words with distinct normalized spellings.
    gold = table[labels]
    values, top = scores.topk(min(8, scores.size(-1)), dim=-1)
    ids = table[top]
    valid = (ids[..., 0] == gold[:, :1]) & (ids[..., 1] != gold[:, 1:]) & (gold[:, :1] > 0)
    alt, col = values.masked_fill(~valid, -torch.inf).max(dim=-1)
    gap = (scores.gather(1, labels[:, None]).flatten().float()-alt.float()).abs()
    # Use at most one substitution per recording so that the following
    # token probabilities have one unambiguous counterfactual prefix.
    owner = positions//width
    minima = gap.new_full((batch,), torch.inf)
    minima.scatter_reduce_(0, owner, gap, reduce="amin")
    indices = torch.arange(len(gap), device=gap.device)
    first = owner.new_full((batch,), len(gap))
    first.scatter_reduce_(0, owner, indices.masked_fill((gap != minima[owner]) | (gap > 6.), len(gap)),
                          reduce="amin")
    keep = first[first < len(gap)]
    return keep, top[keep, col[keep]]


def sequence_spelling_loss(net, x, positions, scores, labels, table, *, following=5):
    """Expected substitution cost for a competing word and the same labelled suffix."""
    active, wrong = competing_words(scores, labels, positions, x.size(1), x.size(0), table)
    if not len(active):
        return scores.new_zeros((), dtype=torch.float32), 0
    # The row that predicts a token is one step before its input embedding.
    # Neither the acoustic prefix nor a different recording may be overwritten.
    changed = x.flatten(0, 1).index_copy(0, positions[active]+1, net.embed(wrong).to(x.dtype)).view_as(x)
    nearby = active[:, None]+torch.arange(1, following+1, device=x.device)
    within = nearby < len(labels)
    nearby = nearby.clamp_max(len(labels)-1)
    within &= positions[nearby]//x.size(1) == positions[active, None]//x.size(1)
    rows = nearby[within]
    others = net.supervised(changed, positions[rows]).masked_fill(~net.text_rows, -torch.inf)
    raw = scores[active, wrong].float()-scores[active, labels[active]].float()
    clean_cost = torch.nn.functional.cross_entropy(scores[rows].float(), labels[rows], reduction="none")
    changed_cost = torch.nn.functional.cross_entropy(others.float(), labels[rows], reduction="none")
    suffix = raw.new_zeros(within.shape).masked_scatter(within, clean_cost-changed_cost)
    # With exactly two continuations, the posterior probability of the
    # incorrect word is its expected word error count.
    return ((raw+suffix.sum(-1))/1.5).sigmoid().sum()/len(x), len(active)


def omission_loss(net, x, positions, scores, labels, table, *, following=5):
    """Compare each intact answer with a one-character omission and the same suffix."""
    width = x.size(1)
    owner = positions // width
    with torch.no_grad():
        # Pick one plausible omission in each recording. A byte fragment, an
        # alternate spelling of the same token and a repeated token would not
        # provide two different next-token decisions at this position.
        i = torch.arange(len(labels)-1, device=labels.device)
        valid = ((owner[:-1] == owner[1:]) & (table[labels[:-1], 0] == 1)
                 & (table[labels[:-1], 1] != table[labels[1:], 1]))
        gap = scores[i, labels[:-1]].float() - scores[i, labels[1:]].float()
        gap = gap.abs().masked_fill(~valid, torch.inf)
        closest = gap.new_full((len(x),), torch.inf)
        closest.scatter_reduce_(0, owner[:-1], gap, reduce="amin")
        first = owner.new_full((len(x),), len(labels))
        first.scatter_reduce_(0, owner[:-1], i.masked_fill((gap != closest[owner[:-1]]) | (gap > 6.), len(labels)),
                              reduce="amin")
        active = first[first < len(labels)]
    if not len(active):
        return scores.new_zeros((), dtype=torch.float32), 0

    rows = active[:, None] + torch.arange(1, following+1, device=labels.device)
    valid = rows < len(labels)
    rows = rows.clamp_max(len(labels)-1)
    valid &= owner[rows] == owner[active, None]
    selected = rows[valid]
    # The first suffix token replaces the dropped token in the prediction,
    # not in the prompt. Shift its input and each subsequent input left once.
    later = rows[:, 1:][valid[:, 1:]]
    flat = x.flatten(0, 1)
    shifted = flat.index_copy(0, positions[later]-1, flat[positions[later]]).view_as(x)
    alternative = net.supervised(shifted, positions[selected]-1).masked_fill(~net.text_rows, -torch.inf)
    ce = torch.nn.functional.cross_entropy
    full = ce(scores[active].float(), labels[active], reduction="none")
    clean = ce(scores[selected].float(), labels[selected], reduction="none")
    omitted = ce(alternative.float(), labels[selected], reduction="none")
    difference = full + full.new_zeros(rows.shape).masked_scatter(valid, clean-omitted).sum(-1)
    return (difference/1.5).sigmoid().sum()/len(x), len(active)


def emission_path(piece, keyboard):
    """UTF-8 prefixes on the acoustic side need not be complete characters."""
    try:
        text = piece.decode()
    except UnicodeDecodeError:
        return [BYTE_OFFSET+k for k in piece]
    ids = keyboard.encode(text)
    if any(i<BYTE_OFFSET or i>=PHONETIC_START for i in ids) or keyboard.decode(ids)!=text:
        return [BYTE_OFFSET+k for k in piece]
    return ids


def split_removed_piece(piece, retained):
    """Prefer recognizable subwords to a run of independent UTF-8 bytes."""
    # The speech inventory includes each byte, including incomplete code points.
    # Keep both sides of a removed boundary intact so the adjacent labels and
    # the cross-tokenizer teacher continue to share the exact transcript prefix.
    paths = [(0, 0, ())]
    for end in range(1, len(piece)+1):
        paths.append(min((singles+int(end-start == 1), count+1, rows+(retained[part],))
                         for start, (singles, count, rows) in enumerate(paths)
                         if (part := piece[start:end]) in retained))
    return paths[-1][2]


def reader_precision(encoder_bits, decoder_bits):
    """Identify the deployed arithmetic when loading a trained attention update."""
    return {(4, 4): "w4g32_tied8", (4, 8): "enc4g32_dec8_tied8",
            (8, 4): "enc8_dec4g32_tied8", (8, 8): "w8_tied8"}[encoder_bits, decoder_bits]


class MandarinUnits:
    def __init__(self, source, alphabet, keyboard, directory):
        self.source = source
        self.keyboard = keyboard
        self.rows = {i:k+BYTE_OFFSET for k,i in enumerate(alphabet)}
        table = source_bytes(directory)
        self.raw = table
        self.ids = list(alphabet)
        self.replacements = None
        self.paths = [[] for _ in range(BYTE_OFFSET)]
        self.paths.extend(emission_path(table[i], keyboard) for i in alphabet)

    @property
    def id_to_bytes(self):
        # Acoustic units occupy the full inventory, including the keyboard's phonetic range.
        return [b""] * BYTE_OFFSET + [self.raw[k] for k in self.ids]

    def use_subword_targets(self):
        from functools import lru_cache
        retained = {self.raw[k]: row for k, row in self.rows.items()}
        self.replacements = lru_cache(maxsize=32768)(lambda raw: split_removed_piece(raw, retained))

    def encode(self,text):
        output = []
        for row in self.source.encode(text,add_special_tokens=False):
            if row in self.rows:
                output.append(self.rows[row])
            elif self.replacements is not None:
                output.extend(self.replacements(self.raw[row]))
            else:
                output.extend(BYTE_OFFSET+b for b in self.raw[row])
        return output

    def expand(self, acoustic):
        return [unit for k in acoustic for unit in self.paths[k]]

    def decode(self, acoustic):
        return self.keyboard.decode(self.expand(acoustic))


@torch.no_grad()
def load_reader(directory, alphabet, keyboard):
    reference = NativeTranscriptControl(directory)
    net = AlignedModel.from_source(directory,reference)
    if len(alphabet)>MAX_EMISSIONS-BYTE_OFFSET:
        raise ValueError("The acoustic projection exceeds the mobile speech vocabulary limit")
    idx = torch.tensor([*range(BYTE_OFFSET),*(BYTE_OFFSET+i for i in alphabet)])
    bank = net.embed.weight[idx].contiguous()
    net.decoder.embed_tokens = nn.Embedding.from_pretrained(bank)
    net.decoder.config.vocab_size = len(bank)
    net.text_rows = torch.arange(len(bank))>=BYTE_OFFSET
    net.text_rows[EOS_ID] = True
    net.spec["decoder"]["vocab_size"] = len(bank)
    net.spec.pop("native_control")
    net.spec["emission_units"] = len(alphabet)
    net.tok = MandarinUnits(reference.source,alphabet,keyboard,directory)
    return net.eval().requires_grad_(False)


def may_read(text):
    # CTC evidence for another language should take precedence over a fluent
    # monolingual hypothesis, even for a short product name or acronym.
    if re.search("[A-Za-z佢喺嘅咗冇啲係唔嗰嘢咩嚟咁]",text):
        return False
    return sum("\u3400"<=ch<="\u9fff" for ch in text)>=12


def usable(text, prediction):
    if not prediction or "\ufffd" in prediction:
        return False
    a,b = [sum("\u3400"<=ch<="\u9fff" or ch.isdecimal() for ch in x) for x in (text,prediction)]
    return 3*a<=4*b and 3*b<=4*a



def keep_words(draft, revised):
    """Take new Chinese context while keeping embedded words between shared Han anchors."""
    def anchors(s):
        return [(i,c) for i,c in enumerate(s) if "\u3400"<=c<="\u9fff"]

    x,y = anchors(draft),anchors(revised)
    n,m = len(x),len(y)
    if not min(n,m) or max(n,m)>768:
        return draft
    table = [[0]*(m+1) for _ in range(n+1)]
    for i,(_,a) in enumerate(x,1):
        row,prev = table[i],table[i-1]
        for j,(_,b) in enumerate(y,1):
            row[j] = prev[j-1]+1 if a==b else max(prev[j],row[j-1])
    pairs = [(len(draft),len(revised))]
    i,j = n,m
    while i and j:
        if x[i-1][1]==y[j-1][1]:
            pairs.append((x[i-1][0],y[j-1][0]))
            i,j = i-1,j-1
        elif table[i-1][j]>=table[i][j-1]:
            i -= 1
        else:
            j -= 1
    out = []
    i = j = 0
    for a,b in reversed(pairs):
        prev,nxt = draft[i:a],revised[j:b]
        # A foreign word may have turned into several Han characters or
        # shifted across an anchor. Never introduce a second spelling of it.
        out.append(prev if re.search("[A-Za-z]",prev) or re.search("[A-Za-z]",nxt) else nxt)
        out.append(revised[b:b+1])
        i,j = a+1,b+1
    result = "".join(out)
    # Count agreement after restoring the words. Phonetic renderings of an
    # English name introduce extra Han characters but carry no Chinese context.
    return result if 3*table[n][m]>=2*max(n,len(anchors(result))) else draft
