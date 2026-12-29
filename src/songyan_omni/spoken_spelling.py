"""Map speech and keyboard candidates onto a shared contextual spelling decision."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .attention_adaptation import AttentionAdapters


@dataclass
class SpellingFrame:
    tokens: np.ndarray
    positions: np.ndarray
    options: np.ndarray
    costs: np.ndarray
    agreement: np.ndarray
    targets: np.ndarray | None = None


def collate(examples, device):
    width = max(len(r.tokens) for r in examples)
    tokens = np.zeros((len(examples), width), dtype=np.int32)
    for n, row in enumerate(examples):
        tokens[n, :len(row.tokens)] = row.tokens
    sizes = [len(r.positions) for r in examples]
    def join(key):
        return torch.as_tensor(np.concatenate([getattr(x, key) for x in examples]), device=device)
    return (torch.as_tensor(tokens, device=device),
            torch.as_tensor(np.repeat(np.arange(len(examples)), sizes), device=device),
            join("positions").long(), join("options").long(), join("costs"), join("agreement").long())


def combine(text_logits, acoustic_cost, similarity, candidates, gains, bias):
    # Column zero is the existing spelling. Its change score is always zero.
    relative = text_logits.float() - text_logits[:, :1].float()
    energy = gains[0].exp()*relative - gains[1].exp()*acoustic_cost
    energy = energy + bias[similarity] - bias[similarity[:, :1]]
    return energy.masked_fill(candidates==0, -torch.inf)


class SpellingUpdates(nn.Module):
    """The pretrained encoder never observes labels, gold alternatives or future audio."""

    def __init__(self, net, rank, mask_id):
        super().__init__()
        paths = {name for name, layer in net.named_modules()
                 if isinstance(layer, nn.Linear) and name.endswith((".attention.self.query", ".attention.self.value"))}
        self.adapter = AttentionAdapters(net, rank, False, paths=paths)
        self.mask_id = mask_id
        self.weights = nn.Parameter(torch.tensor([-.7, -.1]))
        self.prior = nn.Parameter(torch.tensor([-2.8, -1.1, -.5, 0.]))
        self.visibility = nn.Parameter(torch.tensor([.8, 4.0]))

    def forward(self, net, batch):
        x, rows, pos, options, costs, same = batch
        embeddings = net.bert.embeddings.word_embeddings(x)
        original = embeddings[rows,pos].float()
        mask = net.bert.embeddings.word_embeddings.weight[self.mask_id].float()
        # A large gap to the runner-up preserves the original character for its
        # neighbours. Near ties fall back to context with little lexical leakage.
        visible = torch.sigmoid((costs[:,1]-self.visibility[1])*self.visibility[0])
        merged = torch.lerp(mask, original, visible[:,None])
        embeddings = embeddings.index_put((rows,pos),merged.to(embeddings.dtype))
        hidden = net.bert(inputs_embeds=embeddings, attention_mask=x.ne(0)).last_hidden_state
        head = net.cls.predictions
        features = head.transform(hidden[rows,pos])
        # Candidate scores alone determine the posterior. Avoid allocating N x V.
        readout = F.embedding(options, head.decoder.weight)
        scores = (features[:,None]*readout).sum(-1)+head.decoder.bias[options]
        return combine(scores, costs, same, options, self.weights, self.prior)
