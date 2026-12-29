"""Anneal temporary BPE rows into a fixed keyboard vocabulary using labelled text."""

from collections import Counter
from functools import lru_cache
from heapq import heapify, heappop, heappush
import json
import math
import random

import torch
from torch import nn

from .resegmentation import PieceRecovery
from .tokenizer import BYTE_OFFSET, PHONETIC_START, VOCAB_SIZE, _gpt2_unicode_to_bytes


def leaf_order(parents, removable, frequencies):
    """Retire leaves of the temporary merge graph, propagating usage to their parts.

    Kept pieces are directly addressable by bytes in the final tokenizer. They
    need not keep the original BPE's otherwise unused intermediate merges alive.
    """
    uses = Counter(p for i in removable for p in parents[i] if p in removable)
    counts = Counter(frequencies)
    leaves = [(counts[i], i) for i in removable if not uses[i]]
    heapify(leaves)
    order = []
    while leaves:
        mass, i = heappop(leaves)
        order.append(i)
        for p in parents[i]:
            if p in removable:
                counts[p] += mass
                uses[p] -= 1
                if not uses[p]:
                    heappush(leaves, (counts[p], p))
    return order


def retirement_plan(path, target, counts_file):
    vocab = json.loads((path/"vocab.json").read_text())
    counts = dict(json.loads(counts_file.read_text()))
    raw = _gpt2_unicode_to_bytes()
    pieces = [b""] * len(vocab)
    for word, i in vocab.items():
        pieces[i] = bytes(raw[c] for c in word)
    parents = {}
    for line in (path/"merges.txt").read_text().splitlines():
        if line.startswith("#version:"):
            continue
        a, b = line.split(" ")
        parents[vocab[a+b]] = (vocab[a], vocab[b])
    keep = {target.id_to_bytes[i]: i for i in range(BYTE_OFFSET, PHONETIC_START)}
    extra = {i for i, word in enumerate(pieces) if word not in keep}
    if len(pieces) - len(extra) != PHONETIC_START - BYTE_OFFSET or not extra.issubset(parents):
        raise ValueError("The final BPE vocabulary must use source pieces and retain all 256 bytes")
    order = leaf_order(parents, extra, counts)
    # Contiguous tails can be removed without renumbering any survivor.
    temporary = order[::-1]
    row = {i: keep[word] for i, word in enumerate(pieces) if word in keep}
    row.update({i: VOCAB_SIZE+j for j, i in enumerate(temporary)})
    by_name = {word: row[i] for word, i in vocab.items()}
    children = {row[i]: (row[a], row[b]) for i, (a, b) in parents.items() if i in extra}
    return temporary, by_name, children, [pieces[i] for i in temporary]


class InterimVocabulary:
    """Read intermediate checkpoints for speech diagnostics without shipping extra IDs."""

    def __init__(self, target, extra):
        self.tokens = target.id_to_bytes + [bytes.fromhex(x) for x in extra]
        self.encode = target.encode

    def decode(self, ids):
        raw = b"".join(self.tokens[i] for i in ids if BYTE_OFFSET <= i < PHONETIC_START or i >= VOCAB_SIZE)
        return raw.decode("utf-8", errors="replace")


class VocabularyCurriculum(PieceRecovery):
    def __init__(self, source, target, unchanged_weight, plan, stages, seed):
        super().__init__(source, target, unchanged_weight)
        self.order, self.lookup, self.children, self.extra = plan
        self.rng = random.Random(seed + 1319)
        self.ends = list(stages)
        self.stage = 0
        self.start = 0
        self.size = VOCAB_SIZE + len(self.order)
        if not self.ends or self.ends[-1][1] != VOCAB_SIZE:
            raise ValueError("End the vocabulary schedule at 24576 rows")
        last, n = 0, self.size
        for end, limit in self.ends:
            if end <= last or limit >= n:
                raise ValueError("Increase step counts and decrease vocabulary sizes at each stage")
            last, n = end, limit

    @property
    def remaining(self):
        return self.extra[:self.size - VOCAB_SIZE]

    def attach(self, model, directory):
        from .aligned import load_weights

        old = load_weights(directory)["thinker.model.embed_tokens.weight"]
        temporary = old.index_select(0, torch.tensor(self.order)).to(model.embed.weight.dtype)
        w = torch.cat([model.embed.weight.detach(), temporary])
        model.decoder.embed_tokens = nn.Embedding.from_pretrained(w, freeze=True)
        model.spec["decoder"]["vocab_size"] = self.size
        print("Full rows", self.size, "training only", len(self.order), flush=True)

    def begin_step(self, step):
        if self.stage == len(self.ends):
            self.cut = self.size
            self.prob = 0.
            self.penalty = 0.
            return
        end, self.cut = self.ends[self.stage]
        fraction = (step-self.start) / (end-self.start)
        # Stop assigning an original target before driving its logit far below
        # the replacement. This avoids penalizing a still-supervised token.
        self.prob = math.cos(.5*math.pi*min(1., fraction/.8))**2 if fraction < .8 else 0.
        self.penalty = math.log(max(.01, self.prob)) - 80.*max(0., fraction-.8)

    @lru_cache(maxsize=180000)
    def expand(self, idx, cut):
        if idx < cut:
            return (idx,)
        a, b = self.children[idx]
        return self.expand(a, cut) + self.expand(b, cut)

    def split(self, piece):
        idx = self.lookup[piece]
        if idx < VOCAB_SIZE:
            return [idx], False
        if idx < self.cut:
            return [idx], False
        if self.rng.random() < self.prob:
            return self.expand(idx, self.size), idx >= self.size
        if self.cut == VOCAB_SIZE:
            return super().split(piece)
        return self.expand(idx, self.cut), True

    def finish_step(self, model, step):
        if self.stage == len(self.ends) or step != self.ends[self.stage][0]:
            return False
        self.size = self.cut
        # These tied rows are frozen. Optimizer state belongs to the decoder
        # and remains intact across every vocabulary transition.
        w = model.embed.weight.detach()[:self.size].clone()
        model.decoder.embed_tokens = nn.Embedding.from_pretrained(w, freeze=True)
        model.spec["decoder"]["vocab_size"] = self.size
        self.start = step
        self.stage += 1
        print("Retained", self.size, "rows at step", step, flush=True)
        return True

