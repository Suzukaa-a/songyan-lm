"""Compare local acoustic alternatives with a shared causal text prefix."""

import torch
from torch import nn
from torch.nn import functional as F

from .acoustic_alignment import pronunciation_posterior
from .tokenizer import BOS_ID


def events(raw, sizes):
    # Match the order of CTC collapse: remove consecutive repeats, then blanks.
    ids = raw.argmax(-1)
    time = torch.arange(ids.size(1), device=ids.device)[None]
    valid = time < torch.as_tensor(sizes, device=ids.device)[:, None]
    first = ids != F.pad(ids[:, :-1], (1, 0))
    row, t = (valid & first & (ids != 0)).nonzero(as_tuple=True)
    prefix = (valid & first & (ids != 0)).int().cumsum(1)
    return row, t, prefix[row, t]-1, ids[row, t]


@torch.no_grad()
def candidates(speech, keyboard, hidden, middle, raw, sizes, *, width=8, gap=6.):
    row, t, prefix, best = events(raw, sizes)
    x = torch.zeros((len(sizes), int(prefix.max().item()+2) if prefix.numel() else 1),
                    device=raw.device, dtype=torch.long)
    x[:, 0] = BOS_ID
    x[row, prefix+1] = speech.ids[best]
    # The state at prefix j predicts word j, before consuming the acoustic proposal for it.
    state = keyboard.net(x, return_logits=False)["hidden"]
    values, ids = raw[row, t, 1:].topk(width, -1)
    possible = values[:, 0]-values[:, 1] < gap
    row, t, prefix = row[possible], t[possible], prefix[possible]
    ids, scores = ids[possible]+1, values[possible]
    context = state[row, prefix].float()
    embed = keyboard.embed(speech.ids[ids]).float()
    prior = (context[:, None, :]*embed).sum(-1)
    return dict(row=row, time=t, ids=ids, scores=scores-scores[:, :1], prior=prior-prior[:, :1],
                context=context, audio=hidden[row,t].float(), middle=middle[row,t].float(),
                words=embed, readout=speech.weight[ids].float())


def aligned_supervision(speech, raw, lengths, seq, data, languages):
    values = speech.equivalent.merge(raw)
    post, gather, positions = pronunciation_posterior(values, lengths, seq)
    row, t = data["row"], data["time"]
    classes = speech.equivalent
    ids = data["groups"]
    matched = (ids[:, :, None] == gather[row, None, :])
    matched[:, :, 0] = False
    prob = post[row, t]
    weights = (matched*prob[:, None, :]).sum(-1)
    group = speech.languages[ids]
    yue = torch.tensor([lang in ("jp", "yue") for lang in languages], device=group.device)
    group = torch.where(yue[row, None] & (group == 0), 2, group)
    # Optional punctuation has no transcript label after collapsing equivalent CTC rows.
    true = (weights.max(-1).values > .1) & (ids[:, 0] > 0)
    best = weights.argmax(-1)
    correct = ids.gather(1, best[:,None])
    reference_position = prob[:, 1:].argmax(-1)+1
    return dict(valid=true, gold=correct, confidence=weights.max(-1).values,
                lang=group.gather(1, best[:,None]).squeeze(-1), reference_position=reference_position,
                positions=positions)


@torch.no_grad()
def tutor(teacher, data, truth, waves, texts, sequences):
    mapped = teacher.targets_for_frames(waves, texts, sequences, truth["positions"])
    if mapped is None:
        return None
    (b, j), probabilities, gold = mapped
    location = torch.full((len(waves), 1+max(map(len,sequences))), -1, device=j.device, dtype=torch.long)
    location[b,j] = torch.arange(j.numel(), device=j.device)
    ix = location[data["row"], truth["reference_position"]]
    ids = teacher.classes[data["ids"]]
    # Do not distribute a single teacher class twice for upper/lower case aliases.
    repeated = (ids[:, :, None] == ids[:, None, :]).tril(-1).any(2)
    soft = probabilities[ix[:, None], ids].masked_fill((ids==0) | repeated, 0.)
    mass = soft.sum(-1)
    conf = probabilities.gather(1, gold[:, None]).flatten()/probabilities.amax(1).clamp_min(1.e-20)
    trust = mass * conf[ix].pow(teacher.temperature)
    trust = torch.where((ix >= 0) & (gold[ix] > 0), trust, 0.)
    return soft / mass.clamp_min(1.e-20)[:,None], trust, ids, repeated, teacher.temperature


class SpikeRanker(nn.Module):
    def __init__(self, dim, width=128, *, context=True, routing=True):
        super().__init__()
        self.spec = dict(dim=dim, width=width, context=context, routing=routing)
        def project(n):
            return nn.Sequential(nn.LayerNorm(n), nn.Linear(n, width))
        self.prefix = project(dim)
        self.audio = project(512)
        self.middle = project(512)
        self.words = project(dim)
        self.readout = project(512)
        self.fuse = nn.Sequential(nn.Linear(3*width, width), nn.LayerNorm(width), nn.SiLU())
        self.route = nn.Linear(width, 3)
        self.local = nn.Sequential(nn.Linear(4*width+2, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, data, *, flat=False, mute=False):
        use = self.spec["context"] and not mute
        h, a, m = self.prefix(data["context"]), self.audio(data["audio"]), self.middle(data["middle"])
        if not use:
            h = torch.zeros_like(h)
        z = self.fuse(torch.cat([h,a,m],-1))
        scores = data["scores"]
        prior = data["prior"].clamp(-12.,12.) if use else torch.zeros_like(scores)
        tokens = self.words(data["words"])
        acoustic = self.readout(data["readout"])
        inputs = torch.cat((tokens, acoustic, tokens*h[:, None], acoustic*z[:, None],
                            scores[:, :, None]/6., prior[:, :, None]/6.), -1)
        experts = self.local(inputs)
        language = self.route(z)
        gate = language.softmax(-1)
        if flat or not self.spec["routing"]:
            gate = torch.full_like(gate, 1./3)
        shift = (gate[:, None]*experts).sum(-1)
        return 3.*torch.tanh(shift/3.), language


def objective(adjusted, data, truth, kd):
    valid = truth["valid"]
    weight = truth["confidence"]*valid
    target = data["groups"] == truth["gold"]
    transcript = adjusted.logsumexp(-1)-adjusted.masked_fill(~target, -1.e6).logsumexp(-1)
    denom = weight.sum().clamp_min(1.)
    hard = (transcript*weight).sum()/denom
    if kd is None:
        return hard, hard.new_zeros(())
    probs, trust, ids, repeated, temp = kd
    # Compare the teacher and student after merging equivalent candidate rows.
    student = (adjusted/temp).softmax(-1)
    merged = ((ids[:, :, None]==ids[:, None, :])*student[:, None, :]).sum(-1)
    merged = merged.masked_fill((ids==0) | repeated, 0.)
    cond = merged / merged.sum(-1, keepdim=True).clamp_min(1.e-20)
    soft = F.kl_div(cond.clamp_min(1.e-20).log(), probs, reduction="none").sum(1) * temp**2
    return hard, (soft*trust*weight).sum()/denom

def contextual_path(raw, data, residual):
    # Change an entire CTC run together. Editing only its first frame would
    # insert a second word when the original winner persists for two frames.
    original = raw.argmax(-1)
    chosen = data["ids"].gather(1, (data["scores"]+residual).argmax(1, keepdim=True)).flatten()
    index = torch.arange(original.size(1), device=original.device)[None]
    first = (original != F.pad(original[:, :-1], (1,0)))
    start = torch.where(first, index, 0).cummax(1).values
    result = original.clone()
    result[data["row"],data["time"]] = chosen
    return result.gather(1,start)
