"""Calibrate encoder projections with batched GPTQ (Frantar et al., arXiv:2210.17323)."""
from collections import defaultdict

import torch


def second_moments(speech, root, batches=24, *, eligible=None):
    from .unified_batches import SpeechStream

    stream = SpeechStream(root, 16, workers=3, seed=19172, silence=0., concat=.1, hotwords=0.,
                          limit_seconds=16., dense_csw=.2, eligible=eligible,
                          speech_shares=dict(cmn=24,csw=32,regional_cmn=10,yue=14,en=20))
    moments, hooks = {}, []

    def mark(lengths_model, inputs):
        nonlocal valid
        x, lengths = inputs[:2]
        valid = (torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1)

    def observe(module, inputs):
        x = inputs[0].float()
        x = (x.view(*valid.shape[:2], -1) * valid).flatten(0, 1)
        moments[module].addmm_(x.T, x)

    valid = None
    hooks.append(speech.encoder.register_forward_pre_hook(mark))
    for op in speech.encoder.modules():
        if isinstance(op, torch.nn.Linear):
            moments[op] = torch.zeros(op.in_features, op.in_features, device=op.weight.device)
            hooks.append(op.register_forward_pre_hook(observe))
    try:
        for _ in range(batches):
            speech.encode(stream.batch()[0])
        print("Calibration training counts", dict(stream.counts), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        stream.close()
    return moments


def _round_columns(weights, h, bound, scales, group, block):
    """Propagate quantization errors to the remaining columns within and across blocks."""
    h = h / h.diagonal(dim1=1,dim2=2).mean(-1).clamp_min(1e-8)[:,None,None]
    h.diagonal(dim1=1,dim2=2).add_(.01)
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    w = weights.clone()
    for start in range(0, w.size(-1), block):
        end = min(start+block, w.size(-1))
        errors = torch.empty_like(w[:, :, start:end])
        for i in range(start, end):
            v = w[:, :, i:i+1]
            scale = scales[:, :, i//group:i//group+1]
            q = (v/scale).round().clamp(-bound, bound)*scale
            err = (v-q)/upper[:, i:i+1, i:i+1]
            errors[:, :, i-start:i-start+1] = err
            w[:, :, i+1:end].addcmul_(err, upper[:, i:i+1, i+1:end], value=-1.)
            v.copy_(q)
        if end < w.size(-1):
            w[:, :, end:].baddbmm_(errors, upper[:, start:end, end:], alpha=-1.)
    return w


def calibrated_rows(weights, h, bits, block=64):
    """Round each row with one scale. Share column operations across equal-size layers."""
    bound = (1 << (bits-1))-1
    scale = weights.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)/bound
    return _round_columns(weights, h, bound, scale, weights.size(-1), block)


def calibrated_group32(weights, h):
    """Return signed 4-bit codes and the exact FP16 scales consumed by the mobile dot product."""
    if weights.size(-1) % 32:
        raise ValueError("Expected a multiple of 32 input channels")
    peak = weights.unflatten(-1, (-1, 32)).abs().amax(-1)
    scales = torch.where(peak > 1.e-6, peak/7, 1.).half()
    rounded = _round_columns(weights, h, 7, scales.float(), 32, 64)
    rows = rounded.unflatten(-1, (-1, 32))
    codes = (rows/scales.float().unsqueeze(-1)).round().to(torch.int8)
    return codes.flatten(-2), scales


@torch.no_grad()
def refit_group32(weights, gram, codes, scales, steps=12):
    """Minimize output error on the calibration features at fixed W4 codes.

    Each output row has an independent least-squares problem. Conjugate
    gradients retain cross-group correlations without storing a dense
    Hessian for every row. Inactive groups retain their initial scales.
    """
    h = gram.float() / gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1.e-8)[...,None,None]
    h.diagonal(dim1=-2,dim2=-1).add_(.01)
    q = codes.float().unflatten(-1,(-1,32))

    def expand(s):
        return (q*s.unsqueeze(-1)).flatten(-2)

    def reduce(w):
        return (q*w.unflatten(-1,(-1,32))).sum(-1)

    def dot(x,y):
        return (x*y).sum(-1,keepdim=True)

    def error(s):
        delta = weights.float()-expand(s)
        return dot(delta@h,delta)

    diag = h.diagonal(dim1=-2,dim2=-1).unsqueeze(-2)
    pre = reduce(codes.float()*diag).clamp_min_(1.e-9)
    base = scales.float()
    s = base
    r = reduce((weights.float()-expand(s))@h)
    p = r/pre
    rho = dot(r,p)
    for _ in range(steps):
        hp = reduce(expand(p)@h)
        alpha = rho/dot(p,hp).clamp_min(1.e-24)
        s = s+alpha*p
        r = r-alpha*hp
        z = r/pre
        previous, rho = rho, dot(r,z)
        p = z+(rho/previous.clamp_min(1.e-24))*p
    updated = s.clamp_min(torch.finfo(torch.float16).tiny).half()
    return torch.where(error(updated.float())<error(base),updated,scales)


def pack_group32(codes):
    groups = codes.unflatten(-1, (-1, 32))+8
    return (groups[..., :16] | (groups[..., 16:] << 4)).to(torch.uint8).flatten(-2)


def calibrate_encoder(speech, root, bits):
    moments = second_moments(speech, root)
    groups = defaultdict(list)
    for layer in moments:
        groups[layer.weight.shape].append(layer)
    for shape, layers in groups.items():
        weights = torch.stack([layer.weight.float() for layer in layers])
        h = torch.stack([moments.pop(layer) for layer in layers])
        result = calibrated_rows(weights, h, bits)
        for layer, tensor in zip(layers, result, strict=True):
            layer.weight.copy_(tensor)
        print("Calibrated", len(layers), tuple(shape), flush=True)

