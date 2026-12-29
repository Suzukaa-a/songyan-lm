"""Route speech through the upper acoustic projections using shared features."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import re

import torch
from torch import nn
from torch.nn import functional as F


def speech_mode(text):
    """0: general speech, 1: bilingual, 2: English. Empty audio stays on the general path."""
    if not re.search("[A-Za-z]", text):
        return 0
    return 1 if re.search(r"[\u3400-\u9fff]", text) else 2


def switch_density(text):
    """Estimate English syllable share without treating written numbers as English."""
    letters = len(re.findall("[A-Za-z]", text))
    han = len(re.findall(r"[\u3400-\u9fff]", text))
    if not letters:
        return 2
    if not han:
        return 3
    # Three letters per syllable is a coarse duration proxy for a routing label.
    # One letter or a brief acronym alone should not activate a technical expert.
    return 0 if letters >= 5 and 4*letters >= 3*han else 1


class SpeechMode(nn.Module):
    """Capture short embedded words as well as evidence from the whole utterance."""

    def __init__(self, width=80):
        super().__init__()
        self.spec = dict(width=width)
        self.front = nn.Linear(512, width)
        self.readout = nn.Sequential(nn.Linear(2*width, 48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, states, sizes):
        h = F.silu(self.front(F.layer_norm(states, (512,))))
        n = torch.as_tensor(sizes, device=h.device)
        valid = torch.arange(h.size(1), device=h.device)[None] < n[:, None]
        mean = (h*valid[..., None]).sum(1)/n[:, None]
        peak = h.masked_fill(~valid[..., None], -torch.inf).amax(1)
        return self.readout(torch.cat((mean, peak), -1))


# One encoder frame covers six 10 ms filter-bank hops. The four query rows are excluded.
SUSTAINED_FRAMES = (22000 + 59) // 60


class EarlySpeechMode(nn.Module):
    """Use the acoustic summary and the first query to choose a speech expert once."""

    def __init__(self, weights, depth, *, sustained=False):
        super().__init__()
        self.depth = depth
        self.sustained = sustained
        self.register_buffer("probe", weights)

    @staticmethod
    def observe(states, mask):
        # Build a summary of speech only. Prompt slots and padded frames don't count.
        keep = mask[:, :, 4:].float()
        mean = (keep @ states[:, 4:].float()).squeeze(1) / keep.sum(2).clamp_min(1)
        return torch.cat([states[:, 0].float(), mean], dim=1)

    def forward(self, states, mask):
        x = self.observe(states, mask)
        return x @ self.probe[:-1] + self.probe[-1]

    @classmethod
    def restore(cls, saved):
        if "probe" in saved:
            return cls(saved["probe"], saved["depth"])
        gate = TemporalSpeechMode(**saved["spec"])
        gate.load_state_dict(saved["model"])
        return gate

    def decide(self, states, mask):
        scores = self(states, mask)
        mixed, mandarin, english, cantonese = scores.unbind(-1)
        general = torch.maximum(mandarin, cantonese)
        if not self.sustained:
            return torch.stack((general, mixed, english), dim=-1)
        # Keep the original conversation decision, including its tie break.
        voiced = mask[:, 0, 4:].sum(-1)
        long = voiced >= SUSTAINED_FRAMES
        mono = torch.maximum(english, mandarin)
        bypass = torch.where(long, cantonese, torch.maximum(general, english))
        choose = (mixed > general) & (mixed >= english)
        return torch.stack((bypass.masked_fill(choose, -torch.inf), mixed.masked_fill(~choose, -torch.inf),
                            mono.masked_fill(~long | choose, -torch.inf)), dim=-1)


class TemporalSpeechMode(EarlySpeechMode):
    """Pool local speech patterns separately from the global language query."""

    def __init__(self, depth=10, hidden=128, dim=512):
        super().__init__(None, depth)
        self.spec = dict(depth=depth, hidden=hidden, dim=dim)
        self.norm = nn.LayerNorm(dim)
        self.frame = nn.Linear(dim, hidden)
        self.context = nn.Conv1d(hidden, hidden, 5, padding=2, groups=hidden)
        self.head = nn.Sequential(nn.Linear(3*hidden, hidden), nn.SiLU(), nn.Linear(hidden, 4))

    def contextual_features(self, states, mask):
        valid = mask[:, 0, 4:, None].bool()
        features = F.silu(self.frame(self.norm(states.float())))
        x = features[:, 4:].masked_fill(~valid, 0.)
        x = F.silu(x + self.context(x.transpose(1, 2)).transpose(1, 2)) * valid
        return features[:, 0], x, valid

    def forward(self, states, mask):
        query, x, valid = self.contextual_features(states, mask)
        count = valid.sum(1).clamp_min(1)
        mean = x.sum(1)/count
        std = ((x.square().sum(1)/count - mean.square()).clamp_min(0.) + 1.e-5).sqrt()
        return self.head(torch.cat((query, mean, std), dim=-1))

    def local_scores(self, states, mask, radius):
        """Apply the same classifier to each neighbourhood, excluding padding and query rows."""
        query, x, valid = self.contextual_features(states, mask)

        def total(z):
            return F.avg_pool1d(z.transpose(1, 2), 2*radius+1, stride=1, padding=radius).transpose(1, 2)

        count = total(valid.float()).clamp_min(1./(2*radius+1))
        mean = total(x)/count
        std = ((total(x.square())/count-mean.square()).clamp_min(0.)+1.e-5).sqrt()
        return self.head(torch.cat((query[:, None].expand_as(mean), mean, std), dim=-1))

    def gains(self, states, mask):
        scores = self.local_scores(states, mask, 40)
        valid = mask[:, 0, 4:].bool()
        x = scores.softmax(-1)[..., 0]*valid
        query = x.sum(1, keepdim=True)/valid.sum(1, keepdim=True).clamp_min(1)
        return torch.cat((query.expand(-1, 4), x), 1), scores


class UpperExpert(nn.Module):
    """A single low-rank update per acoustic projection after the routing point."""

    def __init__(self, encoder, rank=8, *, after=None):
        super().__init__()
        from .attention_adaptation import LowRank

        self.spec = dict(rank=rank)
        self.keys = []
        self.changes = nn.ModuleList()
        if after is None:
            prefixes = ("tp_encoders.",)
        else:
            blocks = [f"{group}.{i}." for group in ("encoders0", "encoders", "tp_encoders")
                      for i in range(len(getattr(encoder, group)))]
            if not 1 <= after < len(blocks):
                raise ValueError("The routing point must precede the expert layers")
            self.spec["after"] = after
            prefixes = tuple(blocks[after:])
        for name, layer in encoder.named_modules():
            if name.startswith(prefixes) and isinstance(layer, nn.Linear):
                self.keys.append(name)
                self.changes.append(LowRank(layer, rank, False))

    @classmethod
    def from_shared(cls, encoder, after, checkpoint):
        """Keep only the updates above the common acoustic stem."""
        result = cls(encoder, checkpoint["spec"]["rank"], after=after)
        source = {k: i for i, k in enumerate(checkpoint["spec"]["paths"])}
        factors = checkpoint["model"]
        for name, change in zip(result.keys, result.changes, strict=True):
            idx = source[name+".weight"]
            change.load_state_dict({k: factors[f"updates.{idx}.{k}"] for k in ("a", "b")})
        return result

    def install(self, encoder, weights=None):
        group = ExitStack()
        try:
            for name, update in zip(self.keys, self.changes, strict=True):
                def forward(_, inputs, output, params=update):
                    shift = params(inputs[0]).to(output.dtype)
                    if weights is not None:
                        gains = weights() if callable(weights) else weights
                        shift = shift * gains.reshape(shift.size(0), -1, 1).to(shift.dtype)
                    return output+shift
                handle = encoder.get_submodule(name).register_forward_hook(forward)
                group.callback(handle.remove)
        except BaseException:
            group.close()
            raise
        return group


@contextmanager
def varying_expert(encoder, expert, gate):
    from .acoustic_prompt import block

    values = {}

    def choose(_, inputs, out):
        values["gain"], values["scores"] = gate.gains(out[0].detach(), out[1])

    with ExitStack() as stack:
        stack.callback(block(encoder, gate.depth).register_forward_hook(choose).remove)
        stack.enter_context(expert.install(encoder, lambda: values["gain"]))
        yield values


def per_utterance_kl(before, after, lengths):
    """Keep the pretrained model's silence and timing on less relevant speech."""
    p, q = before.float().log_softmax(-1), after.float().log_softmax(-1)
    divergence = F.kl_div(q, p, reduction="none", log_target=True).sum(-1)
    times = torch.arange(before.shape[1], device=before.device)
    active = times[None] < torch.as_tensor(lengths, device=before.device)[:, None]
    tokens = ((1-p[..., 0].exp())*active).sum(-1).clamp_min(3.)
    return ((divergence*active).sum(-1)/tokens).clamp_min(0.)

