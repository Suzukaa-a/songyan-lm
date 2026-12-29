"""Low-rank adaptation of the shared attention and the detachable audio readers."""

import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    """Use independent normal posteriors over the two factors, or ordinary LoRA."""

    def __init__(self, layer, rank, bayesian):
        super().__init__()
        self.prior_std = .01
        self.batch_factors = None
        self.a = nn.Parameter(torch.empty(rank, layer.in_features))
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank))
        nn.init.normal_(self.a, std=self.prior_std)
        self.bayesian = bayesian
        if bayesian:
            # Log standard deviations relative to the prior. Start with q's variance equal to p's.
            self.log_a = nn.Parameter(torch.zeros_like(self.a))
            self.log_b = nn.Parameter(torch.zeros_like(self.b))

    def forward(self, x):
        if self.batch_factors is not None:
            a, b = self.batch_factors
            return torch.bmm(torch.bmm(x, a.transpose(1, 2)), b.transpose(1, 2))
        a, b = self.a, self.b
        if self.training and self.bayesian:
            # One sampled update per batch, shared by all positions in both linear maps.
            a = a + torch.randn_like(a) * self.log_a.exp() * self.prior_std
            b = b + torch.randn_like(b) * self.log_b.exp() * self.prior_std
        return F.linear(F.linear(x, a), b)

    def divergence(self):
        def kl(mean, log_scale):
            return .5 * ((mean/self.prior_std).square() + (2*log_scale).expm1() - 2*log_scale).sum()
        return kl(self.a, self.log_a) + kl(self.b, self.log_b)

    def add(self, module, args, output):
        return output + self(args[0]).to(output.dtype)


class AttentionAdapters(nn.Module):
    """Leave base parameters and checkpoint keys unchanged; fold in the posterior means on save."""

    def __init__(self, model, rank, bayesian, *, paths=None, attach=True):
        super().__init__()
        model.requires_grad_(False)
        self.paths = []
        self.updates = nn.ModuleList()
        self.n = 0
        for name, layer in model.named_modules():
            if paths is not None:
                if name not in paths:
                    continue
            elif not ((name.startswith("net.layers.") and name.endswith((".attn.q_proj", ".attn.v_proj")))
                      or (name.startswith("net.audio_frontend.readers.") and name.endswith((".q", ".kv")))):
                continue
            update = LowRank(layer, rank, bayesian)
            self.updates.append(update)
            self.paths.append(name + ".weight")
            if attach:
                layer.register_forward_hook(update.add)
            self.n += update.a.numel() + update.b.numel()
        if not self.paths:
            raise ValueError("The model has no compatible attention projections")

    def divergence(self):
        # Normalize by the number of scalar factor weights so that changing rank
        # or including audio does not change the effective regularization scale.
        return torch.stack([u.divergence() for u in self.updates]).sum() / self.n

    @torch.no_grad()
    def merged(self, model):
        state = model.state_dict()
        for name, update in zip(self.paths, self.updates, strict=True):
            state[name] = torch.addmm(state[name].float(), update.b.float(), update.a.float())
        return state


def acoustic_layers(encoder, depths):
    """One-based block numbers across the input, main and text-prediction stacks."""
    names = [f"{group}.{i}" for group in ("encoders0", "encoders", "tp_encoders")
             for i in range(len(getattr(encoder, group)))]
    return {f"{names[i-1]}.self_attn.{part}" for i in depths for part in ("linear_q_k_v", "linear_out")}


@torch.no_grad()
def fold_acoustic(state, payload, *, prefix="", scale=1.):
    """Add posterior means to a loaded state dict before quantization or full-precision evaluation."""
    weights = payload["adapter"]
    for i, key in enumerate(payload["paths"]):
        original = state[prefix+key]
        left = weights[f"updates.{i}.b"].to(original.device).float()
        right = weights[f"updates.{i}.a"].to(original.device).float()
        original.addmm_(left, right, alpha=scale)
