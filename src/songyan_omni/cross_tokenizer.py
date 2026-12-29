"""Speech supervision on shared transcript prefixes, with no auxiliary inference head."""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

import numpy as np
import torch
from torch.nn import functional as F

from .data_utils import to_simplified
from .tokenizer import BYTE_OFFSET, PHONETIC_START

_SYMBOLS = re.compile(r"[a-z0-9\u3400-\u9fff]")


@lru_cache(maxsize=65536)
def canonical(text):
    """Keep one normalized orthography for matching, not for student labels."""
    if text.startswith("<") and text.endswith(">"):
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(_SYMBOLS.findall(to_simplified(text)))


def common_starts(student, teacher):
    """Match only at equal visible prefixes, even if English words split differently.

    Each list contains the normalized strings of the respective tokens. An
    unknown token is None and makes all later boundaries untrustworthy.
    """
    def starts(pieces):
        text, positions = [], {}
        for i, piece in enumerate(pieces):
            if piece is None:
                break
            if piece:
                positions[len(text)] = i
                text.extend(piece)
        return text, positions

    left, a = starts(student)
    right, b = starts(teacher)
    for i, (u, v) in enumerate(zip(left, right)):
        if u != v:
            break
        if i in a and i in b:
            yield a[i], b[i]


def class_mass(logits, assignment, classes, temperature):
    """Sum the probability of interchangeable spellings and segmentations."""
    probs = (logits.float() / temperature).softmax(-1)
    mass = probs.new_zeros((len(probs), classes))
    mass.scatter_add_(1, assignment.expand_as(probs), probs)
    return mass


@dataclass
class SpeechTargets:
    index: torch.Tensor
    teacher: torch.Tensor
    student_classes: torch.Tensor
    gold: torch.Tensor
    temperature: float

    def loss(self, logits, labels, weight):
        """Keep full CE on missing rows and on errors made by the teacher.

        The residual bin contains items outside the shared alphabet. Condition
        both distributions on the shared symbols, discounting low overlap.
        """
        costs = F.cross_entropy(logits.float(), labels, reduction="none")
        ce = costs.mean()
        if not self.index.numel():
            return ce, ce.detach(), ce.new_zeros(()), ce.new_zeros(())
        t = self.teacher[:, 1:]
        s = class_mass(logits.index_select(0, self.index), self.student_classes,
                       self.teacher.size(1), self.temperature)[:, 1:]
        mass = t.sum(1)
        with torch.no_grad():
            gold = self.teacher.gather(1, self.gold[:, None]).flatten()
            confidence = (gold / self.teacher.amax(1).clamp_min(1.e-20)).pow(self.temperature)
            trust = confidence * mass
            t = t / mass[:, None].clamp_min(1.e-20)
        log_s = s.clamp_min(1.e-20).log() - s.sum(1, keepdim=True).clamp_min(1.e-20).log()
        kl = F.kl_div(log_s, t, reduction="none").sum(1) * self.temperature**2
        delta = trust * (kl - costs.index_select(0, self.index))
        return (ce + weight * delta.sum()/len(labels), ce.detach(),
                (trust*kl.detach()).sum()/len(labels), trust.sum()/len(labels))


class PrefixMap:
    """Map both full vocabularies into their shared next-character alphabet."""

    def __init__(self, tok, teacher_words, device, *, text_end=PHONETIC_START):
        self.tok = tok
        self.student = []
        for i, raw in enumerate(tok.id_to_bytes):
            if not BYTE_OFFSET <= i < text_end:
                self.student.append("")
                continue
            try:
                self.student.append(canonical(raw.decode("utf-8")))
            except UnicodeDecodeError:
                self.student.append(None)
        self.teacher = [canonical(w) if w != "<unk>" else None for w in teacher_words]
        first = {s[0] for s in self.student if s} & {s[0] for s in self.teacher if s}
        lookup = {ch: i+1 for i, ch in enumerate(sorted(first))}
        self.classes = 1 + len(lookup)

        def assign(pieces):
            return torch.tensor([lookup.get(s[0], 0) if s else 0 for s in pieces],
                                dtype=torch.long, device=device)
        self.student_classes = assign(self.student)
        self.teacher_classes = assign(self.teacher)
        self.shared = first

    def align(self, student, teacher):
        left = [self.student[i] for i in student]
        right = [self.teacher[i] for i in teacher]
        for i, j in common_starts(left, right):
            if left[i][0] in self.shared:
                yield i, j


class FireRedAcoustics:
    """Use the native frontend and acoustic model without decoder prompts."""

    def __init__(self, directory, device):
        from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
        config = FireRedAsr2Config(use_gpu=device.type == "cuda", use_half=device.type == "cuda", beam_size=1)
        self.engine = FireRedAsr2.from_pretrained("aed", str(directory), config)
        self.model = self.engine.model.eval().requires_grad_(False)
        self.device = device

    def encode(self, waves):
        utterances = [(16000, np.clip(w*32768, -32768, 32767).astype(np.int16)) for w in waves]
        keys = list(range(len(waves)))
        feats, sizes, _, _, kept = self.engine.feat_extractor(utterances, keys)
        if kept != keys:
            raise ValueError("Every speaker in the batch needs at least one valid audio frame")
        return self.model.encoder(feats.to(self.device, dtype=next(self.model.parameters()).dtype),
                                  sizes.to(self.device))

    @torch.no_grad()
    def transcribe_ctc(self, waves, contexts):
        memory, lengths, _ = self.encode(waves)
        scores = self.model.ctc.ctc_lo(memory)
        out = []
        for row, n in zip(scores.argmax(-1), lengths.tolist(), strict=True):
            ids = row[:n].unique_consecutive()
            text = self.engine.tokenizer.detokenize(ids[ids != 0].tolist())
            out.append(re.sub("<[^<>]+>", "", text).strip())
        return out

    def decoder_states(self, memory, mask, prefixes):
        """Parallel teacher forcing with the original causal attention mask."""
        dec = self.model.decoder
        width = max(map(len, prefixes))
        tokens = torch.tensor([[dec.sos_id, *ids, *([dec.pad_id]*(width-len(ids)))] for ids in prefixes],
                              device=self.device)
        allowed = dec.ignored_target_position_is_0(tokens, dec.pad_id)
        h = dec.dropout(dec.tgt_word_emb(tokens) * dec.scale + dec.positional_encoding(tokens))
        for layer in dec.layer_stack:
            h = layer(h, memory, allowed, mask)
        return dec.layer_norm_out(h)

    def decode(self, memory, mask, prefixes):
        return self.model.decoder.tgt_word_prj(self.decoder_states(memory, mask, prefixes))


class FireRedTeacher(FireRedAcoustics):
    """Use the original AED weights with human or independently sourced prefixes."""

    def __init__(self, directory, tok, device, temperature=1.5, *, text_end=PHONETIC_START):
        super().__init__(directory, device)
        self.temperature = temperature
        self.table = PrefixMap(tok, self.engine.tokenizer.dict.id2word, device, text_end=text_end)

    @torch.no_grad()
    def targets(self, waves, texts, *, native=False, encoded=None):
        offsets, alignments, prefixes, selected, symbols = [], [], [], [], []
        offset = 0
        for i, text in enumerate(texts):
            student = self.table.tok.encode(text)
            if student:
                _, teacher = self.engine.tokenizer.tokenize(to_simplified(text))
                matches = list(self.table.align(student, teacher))
                if matches:
                    alignments.extend((len(prefixes), t) for _, t in matches)
                    offsets.extend(offset+s for s, _ in matches)
                    symbols.extend(student[s] for s, _ in matches)
                    prefixes.append(teacher)
                    selected.append(i)
            # Speech CE includes EOS, which the punctuation-free teacher does not teach.
            offset += len(student)+1
        index = torch.tensor(offsets, device=self.device, dtype=torch.long)
        gold = self.table.student_classes[torch.tensor(symbols, dtype=torch.long, device=self.device)]
        if selected:
            if encoded is None:
                memory, _, mask = self.encode([waves[i] for i in selected])
            else:
                memory, _, mask = encoded
                if len(selected) != len(waves):
                    memory, mask = memory[selected], mask[selected]
            rows, pos = torch.tensor(alignments, device=self.device).T
            states = self.decoder_states(memory, mask, prefixes)[rows, pos]
            if native:
                reference = torch.tensor([prefixes[i][j] for i, j in alignments], device=self.device)
                return MatchedStates(index, states, reference)
            logits = self.model.decoder.tgt_word_prj(states)
            mass = class_mass(logits, self.table.teacher_classes,
                              self.table.classes, self.temperature)
        elif native:
            head = self.model.decoder.tgt_word_prj.weight
            return MatchedStates(index, head.new_empty(0, head.size(1)), index)
        else:
            mass = torch.empty(0, self.table.classes, device=self.device)
        return SpeechTargets(index, mass, self.table.student_classes, gold, self.temperature)



@dataclass
class MatchedStates:
    index: torch.Tensor
    hidden: torch.Tensor
    reference: torch.Tensor


def fit_conversion(inputs, targets, regularization):
    """Ridge regression on paired training prefixes. Keep a separate offset for each model."""
    source, dest = inputs.float(), targets.float()
    mu, out = source.mean(0), dest.mean(0)
    centered = source - mu
    gram = centered.T @ centered
    penalty = regularization * gram.diagonal().mean()
    gram.diagonal().add_(penalty)
    coefficients = torch.linalg.solve(gram, centered.T @ (dest-out))
    return coefficients.T.contiguous(), out - mu @ coefficients


def reference_confidence(logits, target):
    """Confidence relative to the teacher's best alternative on its own vocabulary."""
    scores = logits.float()
    return (scores.gather(1, target[:, None]).flatten() - scores.amax(1)).exp()


def teacher_divergence(logits, ref, temperature):
    prior = F.log_softmax(ref.float()/temperature, -1)
    posterior = F.log_softmax(logits.float()/temperature, -1)
    return F.kl_div(posterior, prior, reduction="none", log_target=True).sum(-1) * temperature**2


class DualReadout(torch.nn.Module):
    """Train-only projections at matched transcript positions, following the dual-space KD approach.

    The frozen AED classifier can distinguish English pieces that start with the same
    letter. The reverse readout learns to express the AED state in keyboard coordinates.
    No cross-prefix attention or reference embeddings enter the student's forward pass.
    """

    def __init__(self, student_width, teacher_width):
        super().__init__()
        self.to_student = torch.nn.Linear(teacher_width, student_width)
        self.to_teacher = torch.nn.Linear(student_width, teacher_width)

    @torch.no_grad()
    def calibrate(self, student, teacher, regularization=.04):
        for module, x, y in ((self.to_student, teacher, student), (self.to_teacher, student, teacher)):
            w, b = fit_conversion(x, y, regularization)
            module.weight.copy_(w)
            module.bias.copy_(b)

    def predictions(self, student, teacher, student_head, teacher_head):
        # Detach both classifiers. The conversion losses must not train either vocabulary table.
        native = F.linear(teacher, teacher_head.detach())
        teacher_read = F.linear(self.to_teacher(student), teacher_head.detach())
        student_read = F.linear(self.to_student(teacher.detach()), student_head.detach())
        return native, teacher_read, student_read

    def loss(self, hidden, logits, labels, soft, student_head, teacher_head, weight, temperature):
        ce = F.cross_entropy(logits.float(), labels)
        if not soft.index.numel():
            return ce, ce.detach(), ce.new_zeros(()), ce.new_zeros(())
        gold = labels.index_select(0, soft.index)
        with torch.autocast(device_type=hidden.device.type, dtype=torch.bfloat16, enabled=hidden.is_cuda):
            native, from_student, from_teacher = self.predictions(
                hidden.index_select(0, soft.index), soft.hidden, student_head, teacher_head)
        with torch.no_grad():
            trust = reference_confidence(native, soft.reference)
            # The reverse projection loses some word distinctions in English. Let it
            # improve from CE on its mistakes without teaching those mistakes to the student.
            mapped = trust * (from_teacher.argmax(1) == gold)
        # The bridge is supervised independently. Its own mistakes never overwrite the original label.
        fit = F.cross_entropy(from_teacher.float(), gold, reduction="none")
        t_loss = teacher_divergence(from_student, native.detach(), temperature)
        s_loss = teacher_divergence(logits.index_select(0, soft.index), from_teacher.detach(), temperature)
        kd = (trust * t_loss + mapped * s_loss).sum() / len(labels)
        bridge = (trust * fit).sum() / len(labels)
        return ce + weight * (kd + bridge), ce.detach(), kd.detach(), trust.sum()/len(labels)
