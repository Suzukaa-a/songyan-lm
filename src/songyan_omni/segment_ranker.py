"""Language-conditioned verification of CTC spans using a frozen keyboard and audio tower."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import BOS_ID, EOS_ID


class SegmentStream:
    def __init__(self, directory):
        self.audio = np.memmap(Path(directory)/"states.f16", np.float16, mode="r").reshape(-1, 512)
        self.rows = []
        with (Path(directory)/"groups.jsonl").open("rb") as f:
            while True:
                start = f.tell()
                if not f.readline():
                    break
                self.rows.append(start)
        self.meta = (Path(directory)/"groups.jsonl").open("rb")

    def read(self, index):
        self.meta.seek(self.rows[index])
        lang, pos, count, choices = json.loads(self.meta.readline())
        return lang, self.audio[pos:pos+count], choices

    def close(self):
        self.meta.close()


def collate(groups, device):
    audio = np.zeros((len(groups), max(len(h) for _, h, _ in groups), 512), np.float16)
    choices, sizes, group, row, yue, lengths = [], [], [], [], [], []
    for g, (lang, frames, variants) in enumerate(groups):
        audio[g, :len(frames)] = frames
        lengths.append(len(frames))
        yue.append(lang == "yue")
        choices.extend(variants)
        sizes.append(len(variants))
        group.extend([g]*len(variants))
        row.extend(range(len(variants)))
    # Include a boundary after the last token for deletions and entirely blank candidates.
    x = np.zeros((len(choices), max(len(c["tokens"]) for c in choices)+1), np.int64)
    limits, info = [], []
    for i, c in enumerate(choices):
        seq = c["tokens"]
        x[i, :len(seq)+1] = [BOS_ID, *seq]
        limits.append([c["lo"], c["hi"], len(seq)])
        info.append([c["score"], c.get("teacher", 0.), c["cost"] or 0])

    def array(v):
        return torch.as_tensor(v, device=device)
    return dict(x=array(x), audio=array(audio).float(), lengths=array(lengths), yue=array(yue),
                limits=array(limits), group=array(group), row=array(row), info=array(info).float(),
                shape=(len(groups), max(sizes)))


@torch.no_grad()
def evidence(model, data, weight, bonus):
    x = data["x"]
    start, end, size = data["limits"].unbind(1)
    positions = torch.arange(x.size(1), device=x.device)[None]
    mask = positions < size[:, None]
    h = model.net(inputs_embeds=model.embed(x), return_logits=False)["hidden"]
    labels = F.pad(x[:, 1:], (0, 1))
    scores = torch.zeros_like(x, dtype=torch.float32)
    # Only score real tokens. EOS is a feature, never an extra length preference.
    values = model.logits(h[mask])
    scores[mask] = -F.cross_entropy(values, labels[mask], reduction="none")
    base = data["info"][:, 0] + weight*(scores.sum(1) + bonus*size)
    word = (positions >= start[:, None]) & (positions < end[:, None])
    # The LM can signal that a proposed word makes its immediate continuation unlikely.
    active = (positions >= start[:, None]) & (positions <= torch.minimum(size, end+1)[:, None])
    labels = labels.masked_fill(positions == size[:, None], EOS_ID)
    rel = (positions-start[:, None]+.5) / (end-start).clamp_min(1)[:, None]
    features = torch.stack((scores/8., word.float(), (positions == end[:, None]).float(),
                            (positions == size[:, None]).float(), rel.clamp(0., 1.)), dim=-1)
    return dict(base=base, states=h.float(), words=model.embed(labels).float(), features=features,
                active=active, inside=word, symbols=labels)


class SegmentRanker(nn.Module):
    def __init__(self, dim, width=96, *, routing=True):
        super().__init__()
        self.spec = dict(dim=dim, width=width, routing=routing)
        self.state = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.token = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.signal = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, width))
        self.position = nn.Linear(5, width)
        self.query = nn.Linear(width, width)
        self.keys = nn.Linear(width, width)
        self.values = nn.Linear(width, width)
        self.merge = nn.Sequential(nn.Linear(5*width, width), nn.LayerNorm(width), nn.SiLU())
        self.gate = nn.Linear(width, 3)
        self.experts = nn.Sequential(nn.Linear(width, 3*width), nn.SiLU())
        self.out = nn.Parameter(torch.zeros(3, width))

    def forward(self, data, observed, *, uniform=False):
        signal = self.signal(data["audio"])
        lang = data["group"]
        h, target = self.state(observed["states"]), self.token(observed["words"])
        z = self.position(observed["features"])
        query = self.query(h+target+z)
        energy = query @ self.keys(signal)[lang].transpose(1, 2) / query.size(-1)**.5
        # Favour the corresponding part of the audio, but allow neighbouring words to move.
        time = torch.arange(signal.size(1), device=signal.device)[None, None, :]
        n = data["lengths"][lang, None, None]
        distance = (time+.5)/n - observed["features"][:, :, -1:]
        energy = (energy-12.*distance.square()).masked_fill(time >= n, -torch.inf)
        sound = energy.softmax(-1) @ self.values(signal)[lang]
        joint = self.merge(torch.cat((h, target, sound, target*sound, z), dim=-1))
        logits = self.gate(joint)
        if uniform or not self.spec["routing"]:
            gate = torch.full_like(logits, 1./3)
        else:
            gate = logits.softmax(-1)
        residual = (self.experts(joint).unflatten(-1, (3, -1))*self.out).sum(-1)
        correction = ((gate*residual).sum(-1)*observed["active"]).sum(-1)
        return correction, logits, gate


def objective(scores, data, kd):
    """Teacher certainty matters only when it favours a minimum-edit transcript."""
    idx = data["group"], data["row"]

    def padded(v):
        matrix = v.new_full(data["shape"], -1.e6)
        matrix[idx] = v
        return matrix

    good = data["info"][:, 2].eq(0)
    all_scores = padded(scores)
    gold = padded(scores.masked_fill(~good, -1.e6))
    hard = all_scores.logsumexp(1) - gold.logsumexp(1)
    teacher = data["info"][:, 1]
    top = padded(teacher).amax(1)
    best = padded(teacher.masked_fill(~good, -1.e6)).amax(1)
    trust = (best-top).exp()
    p = F.softmax(padded(teacher + data["info"][:, 0])/2., dim=1)
    soft = F.kl_div(F.log_softmax(all_scores/2., dim=1), p, reduction="none").sum(1)*4.
    return (hard+kd*trust*soft).mean(), hard.mean(), trust.mean()


def language_loss(logits, observed, data, lookup):
    group = data["group"]
    labels = lookup[observed["symbols"]]
    labels = torch.where(data["yue"][group, None] & labels.eq(0), 2, labels)
    # Transcription errors are competitors, never language labels.
    valid = observed["inside"] & data["info"][:, 2:3].eq(0) & labels.ge(0)
    losses = F.cross_entropy(logits.transpose(1, 2), labels.clamp_min(0), reduction="none")
    return (losses*valid).sum()/valid.sum().clamp_min(1)
