"""Distill a frozen FireRed AED into a differently tokenized CTC model on aligned reference spans."""

from __future__ import annotations

from collections import Counter

import torch
from torch.nn import functional as F

from .cross_tokenizer import FireRedAcoustics, FireRedTeacher, canonical, class_mass, common_starts
from .ctc_equivalence import transcript
from .data_utils import to_simplified, tokenize_for_mer


def peak_distillation(student, teacher, assignment, gold, temperature, occupancy):
    """Transfer the visible symbol and encourage one emission at a trusted alignment.

    The AED cannot say which neighbouring frames should be blank. Only train
    presence at a transcript peak when it agrees with the labelled sound.
    """
    kl, trust = conditional_kl(student, teacher, assignment, gold, temperature)
    with torch.no_grad():
        reference = teacher.gather(1, gold[:, None]).squeeze(-1)
        weight = reference * occupancy * (teacher.argmax(-1) == gold)
    # Other source symbols and wordpiece boundaries are handled by surface CTC.
    visible = student[:, assignment.ne(0)].float().logsumexp(-1)
    missed = F.softplus(student[:, 0].float() - visible).log1p()
    return kl, (missed*weight).mean(), trust


def conditional_kl(student, teacher, assignment, gold, temperature, *, occupancy=None):
    """Condition on the common alphabet, never on CTC blank probability.

    A teacher that strongly prefers an incorrect character over the transcript gets
    near-zero weight. Transcript CTC remains active at all positions.
    """
    with torch.no_grad():
        t = teacher[:, 1:]
        mass = t.sum(1)
        p = teacher.gather(1, gold[:, None]).flatten()
        trust = (p / teacher.amax(1).clamp_min(1.e-20)).pow(temperature) * mass
        if occupancy is not None:
            trust = trust * occupancy
        t = t / mass[:, None].clamp_min(1.e-20)
    # Removing ignored rows before softmax avoids losing all relative precision on blank frames.
    valid = assignment != 0
    s = class_mass(student[:, valid], assignment[valid], teacher.size(1), temperature)[:, 1:]
    costs = F.kl_div(s.clamp_min(1.e-20).log(), t, reduction="none").sum(1) * temperature**2
    return (trust*costs).mean(), trust.mean()


class FrameTeacher(FireRedTeacher):
    def __init__(self, directory, speech, device, temperature=1.5):
        super().__init__(directory, speech.tokenizer, device, temperature)
        dest = speech.destination
        # The CTC blank does not supervise a visible character.
        self.classes = self.table.student_classes[torch.tensor(dest, device=device)]
        supported = torch.bincount(self.classes, minlength=self.table.classes) > 0
        self.teacher_ids = self.table.teacher_classes.masked_fill(~supported[self.table.teacher_classes], 0)
        if speech.equivalent:
            self.tokens = [dest[i] for i in speech.equivalent.leaders.tolist()]
        else:
            self.tokens = dest
        self.stats = Counter()

    @torch.no_grad()
    def targets_for_frames(self, waves, texts, sequences, positions):
        prefixes, audio, src, target, reference = [], [], [], [], []
        self.stats["reference_positions"] += sum(map(len, sequences))
        for i, seq in enumerate(sequences):
            if not seq:
                continue
            student = [self.tokens[k] for k in seq]
            _, teacher = self.engine.tokenizer.tokenize(to_simplified(transcript(texts[i])))
            matches = list(self.table.align(student, teacher))
            if not matches:
                continue
            for j, k in matches:
                # Adjacent equal labels share occupancy in the compact forward-backward pass.
                if (j and seq[j-1] == seq[j]) or (j+1 < len(seq) and seq[j+1] == seq[j]):
                    continue
                src.append((i, positions[i][j]))
                target.append((len(prefixes), k))
                reference.append(student[j])
            prefixes.append(teacher)
            audio.append(waves[i])
        if not src:
            return None
        self.stats["aligned_positions"] += len(src)
        memory, _, mask = self.encode(audio)
        b, t = torch.tensor(target, device=self.device).T
        hidden = self.decoder_states(memory, mask, prefixes)[b, t]
        logits = self.model.decoder.tgt_word_prj(hidden)
        probs = class_mass(logits, self.teacher_ids, self.table.classes, self.temperature)
        gold = self.table.student_classes[torch.tensor(reference, device=self.device)]
        return torch.tensor(src, device=self.device).T, probs, gold

    def on_peaks(self, speech, logits, sizes, waves, texts):
        from .acoustic_alignment import pronunciation_posterior

        # A transcript may be representable in surface CTC but not in the
        # canonical wordpiece encoding. Keep its surface loss either way.
        self.stats["recordings"] += len(texts)
        sequences, keep = speech.targets(texts, sizes)
        zero = logits.new_zeros(())
        if not any(sequences):
            return zero, zero, zero
        self.stats["canonical"] += len(keep)
        lookup = torch.as_tensor(keep, device=logits.device)
        scores = logits.detach().index_select(0,lookup)
        post, _, positions = pronunciation_posterior(scores, [sizes[i] for i in keep], sequences)
        del scores
        data = self.targets_for_frames([waves[i] for i in keep], [texts[i] for i in keep], sequences, positions)
        if data is None:
            return zero, zero, zero
        (b, p), probs, gold = data
        peak, time = post.max(1)
        return peak_distillation(logits[lookup[b],time[b,p]], probs, self.classes, gold,
                                 self.temperature, peak[b,p])

    def loss(self, speech, adjusted, occupancy, waves, texts, sequences):
        post, _, positions = occupancy
        data = self.targets_for_frames(waves, texts, sequences, positions)
        if data is None:
            zero = adjusted.new_zeros(())
            return zero, zero
        (b, t), probs, gold = data
        weights = post.transpose(1, 2)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.e-6)
        pooled = (weights @ adjusted.float())[b, t]
        return conditional_kl(speech.logits(pooled), probs, self.classes, gold, self.temperature)

class HanAlignment:
    """Match each visible Han character to its CTC states and its AED prefix."""

    def __init__(self, pieces, words, device):
        from .ctc_equivalence import spelling

        rows = [spelling(piece) for piece in pieces]
        self.words = [canonical(word) if word != "<unk>" else None for word in words]
        alphabet = sorted({s for s in rows[1:] if len(s) == 1 and "\u3400" <= s <= "\u9fff"}
                          .intersection(self.words))
        self.labels = {symbol: i+1 for i, symbol in enumerate(alphabet)}
        self.classes = 1+len(alphabet)
        self.student = torch.tensor([0, *(self.labels.get(s, 0) for s in rows[1:])], device=device)
        self.teacher = torch.tensor([self.labels.get(s, 0) for s in self.words], device=device)

    def matches(self, graph, text, prefix):
        words = tokenize_for_mer(transcript(text))
        # Only the first arc into a word can emit the complete Han character.
        # Multiple traditional forms at the same position share supervision.
        starts = {}
        for state in range(graph.end+1, len(graph.labels)):
            start = graph.predecessors[state][1]
            starts.setdefault(start, []).append(state)
        offset = 0
        positions = []
        for j, word in enumerate(words):
            positions.append(offset)
            offset += len(word) + int(j > 0 and word.isascii() and words[j-1].isascii())
        for j, t in common_starts(words, [self.words[i] for i in prefix]):
            label = self.labels.get(words[j])
            if label and words[j] == self.words[prefix[t]]:
                yield starts[positions[j]], t, label


def character_peaks(posterior, aligned):
    """Marginalize alternative CTC spellings before choosing each time step."""
    paths = [(b, state, i) for i, (b, states) in enumerate(aligned) for state in states]
    row, column, which = torch.tensor(paths, device=posterior.device).T
    at = posterior.new_zeros((len(aligned), posterior.shape[1]))
    at.index_add_(0, which, posterior[row, :, column])
    mass, time = at.max(dim=1)
    batch = torch.tensor([b for b, _ in aligned], device=posterior.device)
    return batch, time, mass


class SurfaceTeacher(FireRedAcoustics):
    """Teach Han alternatives without changing word boundaries or CTC blank timing."""

    def __init__(self, directory, pieces, device, temperature=1.5):
        super().__init__(directory, device)
        self.temperature = temperature
        self.alphabet = HanAlignment(pieces, self.engine.tokenizer.dict.id2word, device)

    @torch.no_grad()
    def targets(self, waves, texts, graphs, posterior):
        prefixes, audio, locations, indices, classes = [], [], [], [], []
        for b, (wave, text, graph) in enumerate(zip(waves, texts, graphs, strict=True)):
            if not any(ch in self.alphabet.labels for ch in to_simplified(text)):
                continue
            _, prefix = self.engine.tokenizer.tokenize(to_simplified(transcript(text)))
            pairs = list(self.alphabet.matches(graph, text, prefix))
            if pairs:
                for states, step, label in pairs:
                    locations.append((b, states))
                    indices.append((len(audio), step))
                    classes.append(label)
                prefixes.append(prefix)
                audio.append(wave)
        if not locations:
            return None
        batch, time, confidence = character_peaks(posterior, locations)
        memory, _, mask = self.encode(audio)
        b, t = torch.tensor(indices, device=self.device).T
        hidden = self.decoder_states(memory, mask, prefixes)[b, t]
        logits = self.model.decoder.tgt_word_prj(hidden)
        probs = class_mass(logits, self.alphabet.teacher, self.alphabet.classes, self.temperature)
        return batch, time, confidence, probs, torch.tensor(classes, device=self.device)

    def loss(self, logits, waves, texts, alignment):
        targets = self.targets(waves, texts, *alignment)
        if targets is None:
            zero = logits.new_zeros(())
            return zero, zero, zero
        b, t, peak, probs, gold = targets
        loss, weight = conditional_kl(logits[b, t], probs, self.alphabet.student, gold,
                                      self.temperature, occupancy=peak)
        return loss, weight, weight.new_tensor(len(b)/len(texts))


class HanContrast:
    """Condition a CTC emission on same-tone spellings, preserving script aliases."""

    def __init__(self, pieces, device):
        from .ctc_equivalence import spelling
        from .mandarin import homophone_choices

        # One shared probability for equivalent simplified and traditional rows.
        ids = {}
        groups = {}
        for i, raw in enumerate(pieces[1:], 1):
            symbol = spelling(raw)
            if len(symbol) == 1 and "\u3400" <= symbol <= "\u9fff":
                ids[i] = symbol
                groups.setdefault(symbol, []).append(i)
        words = list(groups)
        same = homophone_choices([s.encode() for s in words], offset=0)
        positive, competitors = [], []
        slots = {}
        for symbol, row in zip(words, same.tolist(), strict=True):
            alternatives = [j for i in row[1:] if i >= 0 for j in groups[words[i]]]
            if alternatives:
                slots[symbol] = len(positive)
                positive.append(groups[symbol])
                competitors.append(alternatives)
        self.slots = {i: slots[s] for i, s in ids.items() if s in slots}

        def pad(rows):
            width = max(map(len, rows), default=0)
            return torch.tensor([row+[-1]*(width-len(row)) for row in rows], device=device, dtype=torch.long)

        self.positive = pad(positive)
        self.competitors = pad(competitors)

    def loss(self, logits, alignment):
        graphs, posterior = alignment
        locations, choices = [], []
        for b, graph in enumerate(graphs):
            groups = {}
            for state in range(graph.end+1, len(graph.labels)):
                slot = self.slots.get(graph.labels[state])
                if slot is not None:
                    offset = graph.predecessors[state][1]
                    groups.setdefault((offset, slot), []).append(state)
            for (_, slot), states in groups.items():
                locations.append((b, states))
                choices.append(slot)
        if not choices:
            return logits.new_zeros(())
        b, t, confidence = character_peaks(posterior, locations)
        selected = torch.tensor(choices, device=logits.device)

        def total(table):
            ids = table.index_select(0, selected)
            z = logits[b[:, None], t[:, None], ids.clamp_min(0)].float()
            return z.masked_fill(ids < 0, -torch.inf).logsumexp(1)

        costs = F.softplus(total(self.competitors) - total(self.positive))
        return (confidence*costs).sum()/confidence.sum().clamp_min(1.)

