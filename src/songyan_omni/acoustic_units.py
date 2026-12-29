"""Compose training examples from reference-aligned pieces of recorded speech."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import random
import re

import torch

from .acoustic_alignment import pronunciation_posterior
from .acoustic_prompt import block
from .ctc_equivalence import spoken_word_starts
from .data_utils import tokenize_for_mer


def words(text):
    tokens = " ".join(tokenize_for_mer(text))
    return spoken_word_starts(re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", tokens))


def intervals(centers, n):
    # A CTC emission marks a point inside a syllable, not the entire interval.
    # Split gaps between successive emissions and trim distant recording edges.
    if not centers:
        return
    cuts = [max(0, centers[0]-2)]
    cuts.extend((i+j+1)//2 for i,j in zip(centers,centers[1:]))
    cuts.append(min(n, centers[-1]+3))
    for i, c in enumerate(centers):
        left, right = max(cuts[i], c-5), min(cuts[i+1], c+6)
        if left <= c < right and (not i or centers[i-1] < c) and (i+1==len(centers) or c < centers[i+1]):
            yield i, left, right


@contextmanager
def record_states(encoder, depths):
    values = {}
    handles = []
    for d in depths:
        def store(_layer, _args, out, key=d):
            values[key] = out[0].detach()
        handles.append(block(encoder, d).register_forward_hook(store))
    try:
        yield values
    finally:
        for h in handles:
            h.remove()


class UnitPool:
    def __init__(self, levels, *, seed, limit=8):
        self.levels = tuple(levels)
        self.examples = defaultdict(list)
        self.count = Counter()
        self.limit = limit
        self.rng = random.Random(seed)
        self.seeds = defaultdict(list)

    def offer(self, key, value):
        self.count[key] += 1
        entries = self.examples[key]
        if len(entries) < self.limit:
            entries.append(value.clone())
        else:
            i = self.rng.randrange(self.count[key])
            if i < self.limit:
                entries[i] = value.clone()

    @torch.no_grad()
    def collect(self, speech, scores, sizes, texts, states, languages):
        sequences, keep = speech.targets([words(t) for t in texts], sizes)
        if not keep:
            return
        lengths = [sizes[i] for i in keep]
        scores = scores[keep]
        post, labels, indices = pronunciation_posterior(scores, lengths, sequences)
        confidence, position = post.max(dim=1)
        winners = scores.argmax(-1).gather(1, position)
        certain = ((confidence > .55) & (winners == labels)).tolist()
        positions = position.tolist()
        features = torch.stack([states[k] for k in self.levels], dim=2).half().cpu()
        for j, old in enumerate(keep):
            h = features[old]
            lang = languages[old]
            if len(self.seeds[lang]) < 64:
                self.seeds[lang].append(h[:4].clone())
            columns = indices[j]
            centers = [positions[j][x] for x in columns]
            for i, left, right in intervals(centers, lengths[j]):
                if certain[j][columns[i]]:
                    self.offer(sequences[j][i], h[4+left:4+right])

    def make(self, seq, lang, rng, alternatives=None):
        parts = [rng.choice(self.seeds[lang])]
        for token in seq:
            key = rng.choice(alternatives[token]) if alternatives and token in alternatives else token
            if key not in self.examples:
                return
            parts.append(rng.choice(self.examples[key]))
        return torch.cat(parts, dim=0)


def replay_states(speech, depth, features):
    """Resume at a single acoustic block with a normal padding mask."""
    from torch.nn.utils.rnn import pad_sequence
    lens = [len(f) for f in features]
    target = pad_sequence(features, batch_first=True).to(speech.device)
    blank = speech.query.new_zeros(len(features), max(lens), speech.query.shape[-1])
    def supply(_layer, _args, result):
        return (target.to(result[0].dtype), *result[1:])
    hook = block(speech.encoder, depth).register_forward_hook(supply)
    try:
        output = speech.encoder(blank, torch.tensor(lens, device=speech.device))[0]
    finally:
        hook.remove()
    if isinstance(output, tuple):
        output = output[0]
    return speech.logits(output[:, 4:]), [n-4 for n in lens]


class MandarinReplay:
    """Use unpaired text only during training, with its original characters as labels."""

    def __init__(self, directory, base, seed):
        import json
        import numpy as np

        data = torch.load(directory/"units.pt", weights_only=True, map_location="cpu", mmap=True)
        if data["step"] != int(base.stem.split("_")[-1]):
            raise ValueError("Acoustic donor features must use the selected training base")
        self.depth = data["depth"]
        self.seed = seed
        self.queries = data["queries"]["cmn"]
        self.same_tone = data["same_tone"]
        self.pool = defaultdict(list)
        frames = torch.split(data["features"], data["lengths"])
        for k, chunk in zip(data["labels"], frames, strict=True):
            self.pool[k].append(chunk)
        layout = json.loads((directory/"layout.json").read_text())
        self.rows = {k:np.memmap(directory/(k+".u16"),dtype="<u2",mode="r").reshape(-1,n)
                     for k,n in layout.items()}

    def batch(self, step, size=12):
        rng = random.Random(self.seed+40111*step)
        targets, features = [], []
        substitutions = 0
        for index in range(size):
            rows = self.rows["articles" if index%2 else "keyboard"]
            row = rows[rng.randrange(len(rows))]
            tokens = row[1:1+int(row[0])].tolist()
            inputs = tokens.copy()
            candidates = [i for i,k in enumerate(tokens) if k in self.same_tone]
            # Keep enough intact neighbours to disambiguate the contested sound.
            for i in rng.sample(candidates,max(1,round(len(candidates)*.25))):
                inputs[i] = rng.choice(self.same_tone[tokens[i]])
                substitutions += 1
            query = self.queries[rng.randrange(len(self.queries))]
            parts = [rng.choice(self.pool[k]) for k in inputs]
            features.append(torch.cat([query,*parts]))
            targets.append(tokens)
        return features, targets, substitutions

    def loss(self, speech, step):
        from torch.nn import functional as F

        features, targets, changed = self.batch(step)
        z, lengths = replay_states(speech, self.depth, features)
        sizes = [len(y) for y in targets]
        y = torch.tensor([t for seq in targets for t in seq], device=z.device)
        lp = z.log_softmax(-1,dtype=torch.float32).transpose(0,1)
        nll = F.ctc_loss(lp, y, lengths, sizes, reduction="none", zero_infinity=True)
        value = (nll/z.new_tensor(sizes)).log1p().mean()
        return value, sum(sizes), changed
