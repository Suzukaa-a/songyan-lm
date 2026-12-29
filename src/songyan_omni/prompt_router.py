"""Choose an acoustic language prompt before entering the frozen encoder."""

import re

import torch
from torch import nn
from torch.nn import functional as F


def route_label(text, language):
    """Use auto for mixed speech and silence. A clip never implies a monolingual token mask."""
    if not text or (re.search("[a-zA-Z]", text) and re.search("[\u3400-\u9fff]", text)):
        return 0
    return {"cmn": 1, "regional_cmn": 1, "en": 2, "yue": 3}.get(language, 0)


class PromptRouter(nn.Module):
    def __init__(self, dim=560, hidden=128):
        super().__init__()
        self.project = nn.Linear(dim, hidden)
        self.context = nn.Linear(3*hidden, hidden)
        self.predict = nn.Linear(2*hidden, 4)
        nn.init.zeros_(self.predict.weight)
        with torch.no_grad():
            self.predict.bias.copy_(torch.tensor([3., 0., 0., 0.]))

    def forward(self, features, lengths):
        mask = torch.arange(features.size(1), device=features.device)[None] < lengths[:, None]
        x = F.silu(self.project(features)) * mask.unsqueeze(-1)
        padded = F.pad(x, (0, 0, 1, 1))
        z = torch.cat((padded[:, :-2], x, padded[:, 2:]), -1)
        h = F.silu(self.context(z)) * mask.unsqueeze(-1)
        mean = h.sum(1) / lengths[:, None]
        variance = h.square().sum(1) / lengths[:, None] - mean.square()
        return self.predict(torch.cat((mean, (variance.clamp_min(0.) + 1.e-5).sqrt()), -1))
