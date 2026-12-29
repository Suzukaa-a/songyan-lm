"""Training-only transfer between a 60 ms multilingual encoder and an 80 ms speech decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def at_decoder_rate(frames, sizes, width):
    """Both encoders center their first frame on the start of the mel sequence."""
    row = torch.arange(len(sizes), device=frames.device)[:, None]
    phase = torch.arange(width, device=frames.device)[None, :] * 4
    last = torch.as_tensor(sizes, device=frames.device)[:, None]-1
    left = torch.minimum(phase//3, last)
    right = torch.minimum(left+1, last)
    alpha = (phase % 3).unsqueeze(-1).to(frames.dtype) / 3
    return torch.lerp(frames[row, left], frames[row, right], alpha)


class ContextBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.pre = nn.LayerNorm(dim)
        self.local = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3*dim, bias=False))
        self.out = nn.Linear(dim, dim, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3*dim), nn.SiLU(), nn.Linear(3*dim, dim))

    def forward(self, x, mask):
        neighbors = (self.pre(x) * mask[:, :, None]).transpose(1, 2)
        x = x + self.local(neighbors).transpose(1, 2)
        n, t, d = x.shape
        q, k, v = self.query(x).view(n,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None])
        x = x + self.out(context.transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class SpeechBridge(nn.Module):
    """Use both early pronunciation evidence and the pretrained encoder's final spelling features."""
    def __init__(self, width=256, layers=3, teacher_dim=768, *, retain=0):
        super().__init__()
        self.spec = dict(width=width, layers=layers, teacher_dim=teacher_dim)
        self.projections = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(512), nn.Linear(512, width, bias=False)) for _ in range(4))
        self.body = nn.ModuleList(ContextBlock(width, 4) for _ in range(layers))
        self.refine = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, teacher_dim, bias=False))
        self.norm = nn.RMSNorm(teacher_dim, eps=1e-6)
        self.retain = retain
        if retain:
            self.spec["retain"] = retain
            self.register_buffer("center", torch.zeros(teacher_dim))
            self.register_buffer("scale", torch.ones(teacher_dim))
        else:
            nn.init.constant_(self.norm.weight, .1)

    @torch.no_grad()
    def fit_channels(self, batches):
        """Preserve the residual-stream scale of the pretrained layers, excluding padded audio."""
        sums = torch.zeros_like(self.center, dtype=torch.float64)
        power = torch.zeros_like(sums)
        count = 0
        for states, mask in batches:
            real = states[mask].double()
            sums += real.sum(0)
            power += real.square().sum(0)
            count += real.size(0)
        mean = sums / count
        self.center.copy_(mean)
        self.scale.copy_((power / count - mean.square()).clamp_min(1.e-8).sqrt())

    def restore_channels(self, normalized, mask):
        return (self.center + normalized * self.scale) * mask[:, :, None]

    def match_channels(self, prediction, reference, mask):
        target = (reference.float() - self.center) / self.scale
        return ((prediction - target).square().mean(-1) * mask).sum() / mask.sum()

    def forward(self, states, lengths, target_mask):
        x = sum(layer(h) for layer,h in zip(self.projections, states, strict=True)) * .5
        x = at_decoder_rate(x, lengths, target_mask.shape[1])
        for block in self.body:
            x = block(x, target_mask)
        return self.norm(self.refine(x).float()) * target_mask[:, :, None]


def frame_transfer(prediction, reference, mask):
    """Normalize the feature error per clip to avoid overweighting a padded or long utterance."""
    denom = reference.float().square().mean(-1)
    diff = (prediction.float()-reference.float()).square().mean(-1)
    return ((diff*mask).sum(-1) / (denom*mask).sum(-1).clamp_min(1.e-5)).mean()



def attention_readout(guide, encoded, data):
    """Record the normalized query and key vectors while preserving the fused attention path."""
    from contextlib import ExitStack

    layers = []
    with ExitStack() as stack:
        for layer in guide.net.model.decoder.layers:
            attention = layer.encoder_attn
            trace = {}
            for name in ("q_norm", "k_norm", "o_proj"):
                def capture(_, inputs, output, *, key=name, layer_state=trace):
                    layer_state[key] = inputs[0] if key == "o_proj" else output
                stack.enter_context(getattr(attention, name).register_forward_hook(capture))
            layers.append(trace)
        logits = guide.read(encoded, data)
    return logits, layers


def source_log_probs(trace, valid_audio):
    """The speech decoder normalizes Q/K per head and uses no cross-attention rotary transform."""
    q, k = (trace[key].transpose(1, 2) for key in ("q_norm", "k_norm"))
    raw = torch.matmul(q, k.transpose(-1, -2)).float() * (q.shape[-1] ** -.5)
    return raw.masked_fill(~valid_audio[:, None, None, :], -1.e9).log_softmax(-1)


def readout_alignment(target, prediction, valid_audio, valid_text):
    """Match where each decoder head reads and the information retrieved there."""
    divergence, distance, contexts = [], [], []
    count = valid_text.sum(-1).clamp_min(1)

    def average(value):
        return ((value * valid_text).sum(-1) / count).mean()

    for expected, actual in zip(target, prediction, strict=True):
        a = source_log_probs(expected, valid_audio)
        b = source_log_probs(actual, valid_audio)
        p = a.exp()
        divergence.append(average((p * (a - b)).sum(-1).mean(1)))
        # On a one-dimensional time axis, L1 between CDFs is Wasserstein distance.
        # Measure seconds without differentiating through the monitoring statistic.
        with torch.no_grad():
            duration = (p.cumsum(-1) - b.exp().cumsum(-1)).abs().sum(-1) * .08
            distance.append(average(duration.mean(1)))
        reference = expected["o_proj"].float()
        error = (actual["o_proj"].float() - reference).square().mean(-1)
        power = reference.square().mean(-1).clamp_min(1.e-8)
        contexts.append(average(error / power))
    return tuple(torch.stack(items).mean() for items in (divergence, contexts, distance))


def generated_positions(ids, prompt, eos):
    """Keep predictions from the first word up to and including the first stop."""
    tokens = ids[:, prompt:]
    stop = torch.isin(tokens, torch.as_tensor(eos, device=ids.device))
    positions = torch.zeros_like(ids[:, 1:], dtype=torch.bool)
    positions[:, prompt-1:] = (stop.int().cumsum(-1)-stop.int()) == 0
    return positions


def feedback_loss(student, teacher, *, temperature=1.1):
    """Only the independent recognizer supplies targets after a free-running prefix."""
    p = (teacher.detach().float()/temperature).log_softmax(-1)
    q = (student.float()/temperature).log_softmax(-1)
    return F.kl_div(q, p, log_target=True, reduction="batchmean") * temperature**2
