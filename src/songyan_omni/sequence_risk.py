"""Offline N-best minimum error training on human or independently vetted transcripts."""

from collections import Counter
import json
import random

import torch
from torch.nn import functional as F

from .mobile import speech_targets
from .unified_batches import bucket, read_record


def sequence_objectives(costs, paths, counts, errors, temperature, *, equivalent=False,
                        conditional=False):
    """Score complete paths, including EOS. The first path in each group is the reference."""
    n = len(errors)
    path_nll = costs.new_zeros(n).scatter_add_(0, paths, costs)
    path_tokens = costs.new_zeros(n).scatter_add_(0, paths, torch.ones_like(costs))
    # Single-token and multi-piece errors have the same risk when they affect one word.
    width = max(counts)
    groups = [i*width+j for i, count in enumerate(counts) for j in range(count)]
    offsets = paths.new_tensor(groups)
    scores = costs.new_full((len(counts)*width,), -torch.inf)
    scores.scatter_(0, offsets, -path_nll/temperature)
    posterior = scores.view(-1, width).softmax(-1)
    risk = (posterior.view(-1)[offsets]*costs.new_tensor(errors)).sum()/len(counts)
    refs = offsets.remainder(width).eq(0)
    if equivalent:
        # A transcript can be spelled by disjoint complete sequences. The
        # reference likelihood uses their *untempered* mass. Temperature only
        # controls how strongly the risk objective weights near misses.
        exact = costs.new_tensor(errors).eq(0)
        good = costs.new_full(scores.shape, -torch.inf)
        good.scatter_(0, offsets, (-path_nll).masked_fill(~exact, -torch.inf))
        nll = -torch.logsumexp(good.view(-1, width), dim=1)
        probability = (posterior.flatten()[offsets]*exact).sum()/len(counts)
        if conditional:
            # Expected edit gradients vanish when all mass is on a wrong
            # transcript. Contrast the total probability of all correct
            # spellings with the complete candidate set in log space.
            accepted = torch.logsumexp(good.view(-1, width)/temperature, dim=1)
            risk = (torch.logsumexp(scores.view(-1, width), dim=1) - accepted).mean()
        return nll.sum()/(path_tokens*refs).sum(), risk, probability.detach()
    ce = (path_nll*refs).sum()/(path_tokens*refs).sum()
    return ce, risk, posterior[:, 0].mean().detach()



class ReaderChoices:
    """Compare complete read-speech paths against the original transcription."""

    def __init__(self, directory, reader, selection):
        import gzip

        setup = json.loads((directory/"config.json").read_text())
        if setup["reader"] != str(reader) or setup["selection"] != selection:
            raise ValueError("Choose hypotheses from this reader and training split")
        self.groups = {}
        for path in sorted(directory.glob("train_*.jsonl.gz")):
            with gzip.open(path, "rt") as f:
                for source, uid, candidates in map(json.loads, f):
                    key = (source, tuple(uid) if isinstance(uid, list) else uid)
                    if key in self.groups:
                        raise ValueError("Multiple candidate sets for a single recording")
                    self.groups[key] = candidates
        if not self.groups:
            raise ValueError("No complete training candidate shards")

    def lookup(self, clips):
        row = clips[0][1]
        return self.groups.get((row["source"], row.get("choice_id", row["id"])), ())

    def batch(self, net, mel, waves, texts, batch, *, optional_stops=False):
        from .aligned import speech_answer, LANG_CMN_ID, TRANSCRIPT, EOS_ID, BYTE_OFFSET

        audio, lengths = net.features(waves, mel)
        answers, errors, counts, owners = [], [], [], []
        for i, (text, (_, clips)) in enumerate(zip(texts, batch, strict=True)):
            target = speech_answer(net.tok, "cmn", text)
            answers.append(target)
            errors.append(0.)
            first = len(answers)-1
            if optional_stops and text and text[-1] not in "。？！.?!":
                # The cropped training labels omit the terminator. Supply
                # valid endings even when every beam has a lexical error.
                for mark in ("。", "？"):
                    answers.append(speech_answer(net.tok, "cmn", text+mark))
                    errors.append(0.)
            for units, edits in self.lookup(clips):
                # A different segmentation can produce an identical transcript.
                # Keep it in the posterior with zero cost, without duplicating the label.
                hypothesis = [LANG_CMN_ID, TRANSCRIPT, *units, EOS_ID]
                if hypothesis not in answers[first:]:
                    answers.append(hypothesis)
                    errors.append(edits)
            counts.append(len(answers)-first)
            owners.extend([i]*counts[-1])
        ix = torch.tensor(owners, device=audio.device)
        inputs, selected, labels = net.audio_inputs(audio.index_select(0, ix), [lengths[i] for i in owners],
                                                    [""]*len(answers), answers)
        live = (labels >= BYTE_OFFSET) | (labels == EOS_ID)
        positions = selected[live]
        path = positions // inputs.size(1)
        reference = path.new_tensor([j == 0 for count in counts for j in range(count)], dtype=torch.bool)
        return inputs, positions, labels[live], (path, counts, errors, reference[path])


class SequenceBatch:
    """Feed the same reference examples and alternatives to both arms."""

    def __init__(self, root, manifest, batch, seed):
        self.root, self.batch = root, batch
        self.rng = random.Random(seed)
        with manifest.open() as f:
            self.items = list(map(json.loads, f))
        if len(self.items) < batch:
            raise ValueError("Not enough recordings in the N-best training set")
        self.pending = []
        self.counts = Counter()
        self.hours = 0.

    def loss(self, model, mel, device, temperature):
        texts, errors, owner, counts, waves = [], [], [], [], []
        for i in range(self.batch):
            if not self.pending:
                self.pending = self.items.copy()
                self.rng.shuffle(self.pending)
            group = self.pending.pop()
            r = group["record"]
            waves.append(read_record(self.root, r))
            self.hours += len(waves[-1])/57600000
            self.counts[bucket(r)] += 1
            targets = [(r["text"], 0.), *group["negatives"]]
            counts.append(len(targets))
            for text, error in targets:
                texts.append(text)
                errors.append(error)
                owner.append(i)
        ids, ix, labels = speech_targets(model.tok, texts, [""]*len(texts), device)
        indices = ids.new_tensor(owner)
        # Only recorded text should contribute to the persistent expert load statistics.
        valid = ids.ne(0) & ids.new_tensor([x == 0. for x in errors], dtype=torch.bool)[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            memory, _, _ = model.from_audio(waves, mel)
            expanded = {k: tuple(x.index_select(0, indices) for x in part) for k, part in memory.items()}
            out = model.net(ids, audio_memory=expanded, valid=valid, return_logits=False)
            h = out["hidden"].flatten(0, 1).index_select(0, ix)
            logits = model.logits(h)
        nll = F.cross_entropy(logits, labels, reduction="none")
        return sequence_objectives(nll, ix//ids.size(1), counts, errors, temperature)
