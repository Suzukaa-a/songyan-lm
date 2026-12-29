"""Use the same natural utterance with and without a switch phrase for symmetric CTC training."""
from collections import Counter
import gzip
import json
import random

import torch
from torch.nn import functional as F

from .data_utils import tokenize_for_mer
from .eval_isolator import EvalIsolator
from .unified_batches import read_record


class PairedTurns:
    def __init__(self, speech, manifest, seed, count, *, trained=0, source_dev=None):
        self.speech, self.count = speech, count
        self.rng = random.Random(seed + 631)
        held = EvalIsolator()
        with (speech/"dev.jsonl").open() as f:
            for r in map(json.loads, f):
                held.add_sample(r["text"], r["member"])
        if source_dev:
            import pyarrow.parquet as pq
            for path, column in (("ascend", "transcription"), ("clean", "text"), ("other", "text")):
                for value in pq.read_table(source_dev/(path+".parquet"), columns=[column])[column].to_pylist():
                    held.add_sample(value)
        with gzip.open(manifest, "rt") as f:
            rows = list(map(json.loads, f))
        wanted = {r["line"] for r in rows}
        with (speech/"train.jsonl").open() as f:
            original = {i: json.loads(line) for i, line in enumerate(f) if i in wanted}
        self.items = []
        for r in rows:
            source = original[r["line"]]
            if source["member"] != r["member"] or source["group"] != "csw" or source.get("is_synth"):
                raise ValueError("Paired turns do not match the public training recording")
            segments = (r["full"], r["cut"])
            if any(held.is_leaked(s["text"], audio_id=r["member"])[0] for s in segments):
                continue
            full, cut = segments
            if not 0 <= full["start"] <= cut["start"] < cut["end"] <= full["end"]:
                raise ValueError("Paired speech must share the original recording")
            x, y = (tokenize_for_mer(s["text"]) for s in segments)
            if not (len(x) > len(y) > 0 and (
                    (full["start"] == cut["start"] and cut["end"] < full["end"] and x[:len(y)] == y) or
                    (full["end"] == cut["end"] and full["start"] < cut["start"] and x[-len(y):] == y))):
                raise ValueError("The two transcripts must agree over the shared interval")
            self.items.append((source, r))
        if not self.items:
            raise ValueError("No paired turns remain after isolating development speech")
        self.pending = []
        self.categories = Counter()
        self.seen = set()
        for _ in range(trained):
            self.draw()

    def draw(self):
        picked = []
        for _ in range(self.count):
            if not self.pending:
                self.pending = list(range(len(self.items)))
                self.rng.shuffle(self.pending)
            index = self.pending.pop()
            source, r = self.items[index]
            self.categories[r["kind"]] += 1
            self.seen.add(index)
            picked.append((source, r))
        return picked

    def batch(self):
        waves, labels = [], []
        for rec, row in self.draw():
            wave = read_record(self.speech, rec)
            if row["full"]["end"] > len(wave):
                raise ValueError("Paired speech extends beyond the source waveform")
            for s in (row["full"], row["cut"]):
                waves.append(wave[s["start"]:s["end"]])
                labels.append(s["text"])
        return waves, labels


def comparison(graph, logits, sizes, texts):
    """Require each crop to prefer the words actually present over the other crop's words."""
    alternatives = [texts[i ^ 1] for i in range(len(texts))]
    positive = graph.losses(logits, sizes, texts)
    negative = graph.losses(logits, sizes, alternatives)
    valid = torch.isfinite(positive) & torch.isfinite(negative)
    # Ignore a counterfactual that cannot fit in the shorter waveform. Downweight
    # gross label errors instead of letting a single bad cut dominate the batch.
    delta = torch.where(valid, negative-positive, 0.)
    losses = F.softplus(2.-delta).log1p()
    count = valid.float().sum().clamp_min(1.)
    loss = (losses*valid).sum()/count
    with torch.no_grad():
        right = (delta > 0).view(-1, 2)
        usable = valid.view(-1, 2)
        accuracy = (right & usable).sum(0).float()/usable.sum(0).clamp_min(1)
    return loss, torch.cat([accuracy, valid.float().mean().reshape(1)])

