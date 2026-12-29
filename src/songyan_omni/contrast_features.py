"""Score competing CTC spellings by the parts that actually differ."""

import torch
from torch.nn import functional as F

from .tokenizer import EOS_ID


def differing_bounds(tokens, lengths, first):
    """Exclude unchanged context, allowing different lengths and a zero-length deletion."""
    i = torch.arange(tokens.size(1), device=tokens.device)[None]
    n = lengths[:, None]
    shared = (i < torch.minimum(n, n[first]))
    equal = (tokens == tokens[first]) & shared
    left = equal.int().cumprod(1).sum(1)
    back = tokens.gather(1, (n-1-i).clamp_min(0))
    same = (back == back[first]) & shared
    suffix = same.int().cumprod(1).sum(1)
    right = lengths - torch.minimum(suffix, torch.minimum(lengths, lengths[first])-left)
    return left, right


def compare(tokens, lp, head, end, data, script, spelling, evidence):
    lengths = data["limits"][:, 2]
    row = data["row"]
    first = torch.arange(len(row), device=row.device) - row
    left, right = differing_bounds(tokens, lengths, first)
    # Compare both sides of a deletion at the same suffix boundary.
    begin = torch.cat((left, left))
    finish = torch.cat((right, lengths[first] - (lengths-right)))
    pair = torch.cat((torch.arange(len(first), device=row.device), first))
    i = torch.arange(tokens.size(1), device=tokens.device)[None]
    valid = i < lengths[pair, None]
    inside = (i >= begin[:, None]) & (i < finish[:, None])
    after = (i >= finish[:, None]) & valid
    x = tokens[pair]
    l = lp[pair]
    h = head[pair]
    # Identical strings must cancel even when there is no differing token.
    def take(t, pos):
        return t.gather(1, pos.clamp(0, t.size(1)-1)[:, None]).flatten()

    def script_at(pos):
        return torch.where((pos >= 0) & (pos < lengths[pair]), take(script[x], pos), -2)

    size = finish - begin
    after1 = after & (i < finish[:, None]+1)
    after4 = after & (i < finish[:, None]+4)
    word = script[x]
    first_symbol = torch.where(size > 0, script_at(begin), -2)
    lo, hi, m = data["limits"][pair].unbind(-1)
    z = (i >= lo[:, None]) & (i < hi[:, None])
    values = [
        size, (l*inside).sum(1), (l*inside).amin(1), (l*inside).sum(1)/size.clamp_min(1),
        (h*inside).sum(1), ((h-l)*inside).amax(1), ((h-l)*inside).sum(1),
        (l*inside*(i == begin[:, None])).sum(1), (l*inside*(i == finish[:, None]-1)).sum(1),
        (l*after1).sum(1), (l*after4).sum(1), (l*after).sum(1), (l*after).amin(1),
        ((h-l)*after4).sum(1), (l*z).sum(1), (l*z).amin(1), (l*valid).sum(1), end[pair],
        first_symbol, (inside & (word == 0)).sum(1), (inside & (word == 1)).sum(1),
        (inside & (word == -1)).sum(1), (inside * spelling[x, 0]).sum(1),
        (inside * spelling[x, 1]).sum(1), (inside * spelling[x, 2]).sum(1),
        (inside * spelling[x, 3]).sum(1),
    ]
    new, old = torch.stack(values, -1).float().chunk(2)
    context = torch.stack((left, lengths-right, script_at(begin-1)[:len(row)],
                           script_at(finish)[:len(row)], lengths, data["lengths"][data["group"]],
                           data["info"][:, 0], row), -1)
    return torch.cat((context, new, old, new-old, evidence[data["group"]]), 1)


@torch.inference_mode()
def features(model, data, script, spelling, readout, language):
    x = data["x"]
    lengths = data["limits"][:, 2]
    pos = torch.arange(x.size(1), device=x.device)[None]
    active = pos <= lengths[:, None]
    h = model.net(inputs_embeds=model.embed(x), return_logits=False)["hidden"]
    labels = F.pad(x[:, 1:], (0, 1))
    labels = labels.masked_fill(pos == lengths[:, None], EOS_ID)
    scores = model.logits(h[active])
    lp = torch.zeros_like(x, dtype=torch.float32)
    lp[active] = -F.cross_entropy(scores, labels[active], reduction="none")
    top = torch.zeros_like(lp)
    top[active] = lp[active] + scores.amax(1) - scores.gather(1, labels[active][:, None]).flatten()
    end = lp.gather(1, lengths[:, None]).flatten()
    del scores
    # Acoustic summaries are available before ranking and shared by all candidates in a pause.
    a = data["audio"]
    use = torch.arange(a.size(1), device=x.device)[None] < data["lengths"][:, None]
    values, ids = readout(a).topk(2, dim=-1)
    gap = values[:, :, 0]-values[:, :, 1]
    kind = language[ids[:, :, 0]]
    evidence = torch.stack([
        (use & (kind == 0)).sum(1), (use & (kind == 1)).sum(1),
        (use & (ids[:, :, 0] == 0)).sum(1), (use & (gap < .5)).sum(1),
        (use & (gap < 2.)).sum(1), (use * gap).sum(1)/use.sum(1).clamp_min(1),
    ], 1)
    return compare(labels, lp, top, end, data, script, spelling, evidence)


def orthography(tok, device):
    rows = []
    for b in tok.id_to_bytes:
        text = b.decode("utf8", errors="ignore")
        rows.append((len(text), int(text.startswith(" ")), int(text.isupper()), int(text.isdigit())))
    return torch.tensor(rows, device=device)
