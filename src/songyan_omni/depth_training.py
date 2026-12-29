"""Train shared speech projections and merge them before mobile quantization."""

from contextlib import contextmanager

import torch
from torch import nn

from .attention_adaptation import AttentionAdapters, fold_acoustic


def shared_projections(encoder, rank, *, after=0):
    """Keep the early acoustic states identical for inference and for supervised updates."""
    blocks = [f"{group}.{idx}" for group in ("encoders0", "encoders", "tp_encoders")
              for idx in range(len(getattr(encoder, group)))]
    if not 0 <= after < len(blocks):
        raise ValueError("The common speech stem must precede the adapted layers")
    keep = set(blocks[after:])
    paths = {key for key, module in encoder.named_modules()
             if isinstance(module, nn.Linear) and ".".join(key.split(".")[:2]) in keep}
    model = AttentionAdapters(encoder, rank, False, paths=paths)
    model.spec = dict(rank=rank, paths=model.paths, width=encoder.tp_norm.normalized_shape[0],
                      layers=len(blocks))
    if after:
        model.spec["after"] = after
    return model


@contextmanager
def recording_gradients(model, batch):
    """Defer the reduction over recordings until after clipping the joint adapter norm."""
    weights = []
    copies = []
    try:
        for update in model.updates:
            params = (update.a, update.b)
            # Expanded leaves share the weights but keep separate adjoints for the batch.
            views = tuple(p.detach().expand(batch, -1, -1).requires_grad_(p.requires_grad) for p in params)
            update.batch_factors = views
            for p, view in zip(params, views, strict=True):
                if p.requires_grad:
                    weights.append(p)
                    copies.append(view)

        def backward(loss, cap):
            parts = torch.autograd.grad(loss, copies)
            by_clip = torch.cat([part.flatten(1) for part in parts], dim=1)
            # The objective already averages the examples. Measure in per-clip units.
            lengths = by_clip.norm(dim=1) * batch
            scale = cap / lengths.clamp_min(cap)
            combined = scale @ by_clip
            for weight, value in zip(weights, combined.split([p.numel() for p in weights]), strict=True):
                weight.grad = value.view_as(weight)
            return lengths

        yield backward
    finally:
        for update in model.updates:
            update.batch_factors = None


def routed_projections(encoder, expert):
    """Expose the mounted expert in the same projection format used by the mobile exporter."""
    model = nn.Module()
    model.updates = expert.changes.requires_grad_(True)
    model.paths = [name+".weight" for name in expert.keys]
    model.n = sum(p.numel() for p in model.parameters())
    layers = sum(len(getattr(encoder, key)) for key in ("encoders0", "encoders", "tp_encoders"))
    model.spec = dict(expert.spec, paths=model.paths, width=encoder.tp_norm.normalized_shape[0], layers=layers)
    return model


def merge_shared(encoder, state, scale=1.):
    # Fold first, before the optional utterance-level routing hooks are installed.
    fold_acoustic(encoder.state_dict(), {"paths":state["spec"]["paths"], "adapter":state["model"]}, scale=scale)


def mask_speech(features, lengths, probability, *, bins=80):
    """Mask contiguous bands across every stacked frame before the four query vectors."""
    count, time, dim = features.shape
    device = features.device
    select = torch.rand(count, device=device) < probability
    freq = torch.arange(bins, device=device)
    frames = torch.arange(time, device=device)
    lengths = torch.as_tensor(lengths, device=device)
    bands = torch.zeros(count, bins, dtype=torch.bool, device=device)
    drops = torch.zeros(count, time, dtype=torch.bool, device=device)
    for _ in range(2):
        width = torch.randint(0, 9, (count,), device=device)
        start = (torch.rand(count, device=device)*(bins-width+1)).long()
        bands |= (freq >= start[:, None]) & (freq < (start+width)[:, None])
        span = (torch.rand(count, device=device)*(lengths//20+1).clamp_max(8)).long()
        pos = (torch.rand(count, device=device)*(lengths-span+1)).long()
        drops |= (frames >= pos[:, None]) & (frames < (pos+span)[:, None])
    valid = select[:, None] & (frames < lengths[:, None])
    mask = valid[..., None] & (drops[..., None] | bands[:, None, :])
    return features.view(count, time, dim//bins, bins).masked_fill(mask.unsqueeze(2), 0.).view_as(features)


def perturb_features(module, probability, *, clean_tail=0):
    def transform(_frontend, _inputs, output):
        h, sizes = output
        tail = clean_tail() if callable(clean_tail) else clean_tail
        if tail:
            masked = mask_speech(h[:-tail], sizes[:-tail], probability)
            return torch.cat((masked, h[-tail:])), sizes
        return mask_speech(h, sizes, probability), sizes
    return module.register_forward_hook(transform)



class SwitchPronunciation(nn.Module):
    """Intermediate CTC over keyboard input units plus the two directions of a switch."""

    def __init__(self, phones, width):
        super().__init__()
        self.phones = phones
        self.symbols = len(phones.rows) + 2
        self.normalize = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 2*self.symbols)
        with torch.no_grad():
            self.readout.bias.view(2, -1)[:, 0].fill_(2.)

    def targets(self, text, language):
        previous = None
        units = []
        for code in self.phones.encode(text, language):
            kind = self.phones.languages[code]
            # Ignore digits and unknowns when detecting a switch. Both Chinese
            # pronunciation systems can share the same direction marker.
            if kind >= 0:
                english = kind == 1
                if previous is not None and previous != english:
                    units.append(len(self.phones.rows) + int(english))
                previous = english
            units.append(code)
        return units

    def forward(self, hidden, lengths, texts, languages, strength=1.):
        # Let the random projection learn a frame classifier before it changes the encoder.
        h = hidden.float()
        if strength < 1.:
            h = h.detach().lerp(h, strength)
        # Two predictions per acoustic frame accommodate fast English spelling.
        logits = self.readout(self.normalize(h)).reshape(len(texts), -1, self.symbols)
        labels = [self.targets(t, lang) for t, lang in zip(texts, languages, strict=True)]
        loss, skipped = self.phones.loss_from_targets(logits, lengths, labels)
        switches = sum(code >= len(self.phones.rows) for row in labels for code in row)
        return loss, skipped, switches


def train_reading(encoder, updates, tokenizer, lexicons, *, depth=46):
    from .acoustic_prompt import block
    from .pronunciation import Pronunciation

    phones = Pronunciation(tokenizer, lexicons)
    with torch.random.fork_rng(devices=[]):
        reader = SwitchPronunciation(phones, updates.spec["width"])
    updates.reading = reader.to(next(updates.parameters()).device)
    updates.spec["reading"] = dict(depth=depth, symbols=reader.symbols)
    # The adapter checkpoint also holds this training-only classifier. Mobile
    # export folds just the existing encoder matrices listed in updates.paths.
    states = []

    def capture(_module, _inputs, result):
        states.append(result[0][:, 4:])

    return states, block(encoder, depth).register_forward_hook(capture)

