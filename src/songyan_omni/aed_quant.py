"""Packed W4G32 weights for a frozen convolutional AED speech specialist.

Measure accuracy using actual unpacked codes and rounded FP16 group scales.
Activation rounding is optional. Attention arithmetic stays at reference precision.
"""

from collections import Counter

import torch

from .acoustic_quant import _round_columns, pack_group32, refit_group32


def enable_aed_activation8(model, *, fused=False):
    """Match the mobile input scale for each linear or pointwise projection."""
    if fused:
        from .aed_cuda import row8
    else:
        from .mobile_qat import row8

    def linear(layer, args):
        return (row8(args[0]), *args[1:])

    def convolution(layer, args):
        x = args[0].transpose(1, 2)
        return (row8(x).transpose(1, 2), *args[1:])

    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.register_forward_pre_hook(linear)
        elif isinstance(layer, torch.nn.Conv1d) and layer.kernel_size == (1,):
            layer.register_forward_pre_hook(convolution)


def encode_rows8(rows):
    scale = (rows.float().abs().amax(-1, keepdim=True)/127).clamp_min(2.**-24).half()
    return (rows.float()/scale.float()).round().clamp_(-127,127).to(torch.int8), scale


def encode_groups(rows: torch.Tensor):
    """Fit a scale per 32 input channels, keeping the mobile signed code range."""
    x = rows.float().reshape(rows.size(0), -1, 32)
    scale = (x.abs().amax(-1, keepdim=True)/7).clamp_min(2.**-24)
    best_error = torch.full_like(scale, torch.inf)
    chosen = scale
    # Include plain round-to-nearest. An outlier need not dictate the scale
    # of all the smaller weights, especially on the pointwise convolutions.
    for start in (1., .90, .80):
        trial = scale * start
        for _ in range(3):
            trial = trial.clamp_min(2.**-24).half().float()
            codes = (x/trial).round().clamp_(-7, 7)
            error = (x - codes*trial).square().sum(-1, keepdim=True)
            chosen = torch.where(error < best_error, trial, chosen)
            best_error = torch.minimum(best_error, error)
            trial = (codes*x).sum(-1, keepdim=True) / codes.square().sum(-1, keepdim=True).clamp_min(1)
    codes = (x/chosen).round().clamp_(-7, 7).to(torch.int8)
    return pack_group32(codes.flatten(1)), chosen.squeeze(-1).half()


def unpack_codes(data, scales):
    groups = data.reshape(*scales.shape, 16)
    return torch.cat([groups & 15, groups >> 4], dim=-1).to(torch.int8)-8


def decode_groups(data, scales):
    return (unpack_codes(data, scales)*scales.float().unsqueeze(-1)).flatten(-2)


@torch.no_grad()
def fit_projection(rows, gram, *, feedback=True, steps=8):
    """Fit W4G32 against input second moments, retaining the best choice per row."""
    rows = rows.float()
    packed, scales = encode_groups(rows)
    signed = unpack_codes(packed, scales).flatten(1)

    def cost(codes, s):
        delta = rows - (codes.unflatten(-1, (-1, 32)) * s.float().unsqueeze(-1)).flatten(1)
        return ((delta @ gram) * delta).sum(-1, keepdim=True)

    def better(candidate, fitted):
        nonlocal signed, scales, best
        loss = cost(candidate, fitted)
        use = loss < best
        signed = torch.where(use, candidate, signed)
        scales = torch.where(use, fitted, scales)
        best = torch.where(use, loss, best)

    original = best = cost(signed, scales)
    initial = scales
    better(signed, refit_group32(rows, gram, signed, scales, steps=steps))
    if feedback:
        corrected = _round_columns(rows[None], gram[None], 7, initial.float()[None], 32, 64)[0]
        q = (corrected.unflatten(-1, (-1, 32)) / initial.float().unsqueeze(-1)).round().to(torch.int8).flatten(1)
        better(q, refit_group32(rows, gram, q, initial, steps=steps))
    return pack_group32(signed), scales, torch.stack([original.sum(), best.sum()])


def adjusted_scales(scales, gain):
    # The phone reads FP16 group scales. Round in the forward pass, including
    # when the encoder itself is running in BF16.
    return (scales.float() * (gain[:, None] if gain.ndim == 1 else gain)).half()


TOKEN_WEIGHT = "decoder.tgt_word_emb.weight"


@torch.no_grad()
def _projection_codes(weight):
    packed, scales = zip(*(encode_groups(block) for block in weight.split(1024)), strict=True)
    return torch.cat(packed).cpu(), torch.cat(scales).cpu()


def token_projection_codes(model):
    weight = model.get_parameter(TOKEN_WEIGHT)
    if weight.data_ptr() != model.decoder.tgt_word_prj.weight.data_ptr():
        raise ValueError("The mobile decoder needs tied input and output tokens")
    return _projection_codes(weight)


def decoder_layer_codes(model, *, cross_only):
    """Pack the original decoder blocks once, excluding the tied vocabulary."""
    matrices = {}
    for name, weight in model.decoder.layer_stack.named_parameters():
        if weight.ndim == 2 and (not cross_only or ".cross_attn." in name):
            matrices["decoder.layer_stack."+name] = _projection_codes(weight)
    if not matrices:
        raise ValueError("No matching decoder projections found")
    return matrices


def cross_attention_codes(model):
    return decoder_layer_codes(model, cross_only=True)


@torch.no_grad()
def load_projection_codes(path, gains=None, *, cross=None, token=None):
    if path is None:
        return {}
    fitted = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["projections"]
    if cross:
        # Re-encoding a rounded tensor can change both its codes and its scale.
        # Keep the original pair for every trainable decoder matrix.
        fitted.update(cross)
    if token is not None:
        fitted[TOKEN_WEIGHT] = token
    for name, gain in (gains or {}).items():
        allowed = name.startswith("encoder.") or (cross and name in cross) or (token is not None and name == TOKEN_WEIGHT)
        if name not in fitted or not allowed:
            raise ValueError(f"Scale update does not match the calibrated projection: {name}")
        codes, scales = fitted[name]
        if gain.shape not in (scales.shape[:1], scales.shape):
            raise ValueError(f"Scale update has the wrong dimensions for {name}")
        fitted[name] = codes, adjusted_scales(scales, gain)
    return fitted


def retain_decoder_layers(decoder, indices):
    layers = decoder.layer_stack
    if (not indices or indices != sorted(set(indices)) or
            indices[0] < 0 or indices[-1] >= len(layers)):
        raise ValueError("Expected ordered indices from the full speech decoder")
    decoder.layer_stack = torch.nn.ModuleList(layers[i] for i in indices)
    decoder.n_layers = len(indices)


def temporal_kernel(name, tensor):
    # The mobile encoder stores 33 time taps per channel outside its W4 projections.
    return (name.startswith("encoder.layer_stack.") and name.endswith(".conv.depthwise_conv.weight")
            and tensor.ndim == 3 and tensor.shape[1:] == (1, 33))


@torch.no_grad()
def restore_aed_vectors(model, path, calibration):
    if path is None:
        return
    state = torch.load(path, map_location="cpu", weights_only=True)
    actual = calibration.name if calibration else None
    if state["spec"]["calibration"] != actual or state["spec"]["bits"] != 4:
        raise ValueError("Speech recovery needs its original four-bit pack")
    selection = state["spec"].get("decoder_layers")
    if selection is not None:
        retain_decoder_layers(model.decoder, selection)
    for name, value in (state.get("frozen_encoder", {}) | state["vectors"]).items():
        p = model.get_parameter(name)
        if (not name.startswith(("encoder.", "decoder.")) or p.shape != value.shape
                or (p.ndim != 1 and not temporal_kernel(name, p))):
            raise ValueError(f"Unexpected acoustic vector: {name}")
        p.copy_(value)
    if state.get("gains"):
        fitted = load_projection_codes(calibration, state["gains"], cross=state.get("cross_projections"),
                                       token=state.get("token_projection"))
        for name in state["gains"]:
            codes, scales = fitted[name]
            p = model.get_parameter(name)
            p.copy_(decode_groups(codes.to(p.device), scales.to(p.device)).view_as(p))
    if "attention_rank" in state["spec"]:
        from .aed_adaptation import restore_mobile_adapter
        restore_mobile_adapter(model, state)
    print("Restored speech vectors", state["step"], len(state["vectors"]), flush=True)
    return state


@torch.no_grad()
def quantize_aed(model, bits=4, *, encoder_bits=None, calibration=None):
    """Replace eligible weights once, including any shared embeddings."""
    sizes, counts, volume = Counter(), Counter(), Counter()
    seen = set()
    fitted = load_projection_codes(calibration)
    for name, p in model.named_parameters():
        key = (p.data_ptr(), p.numel())
        if key in seen:
            continue
        seen.add(key)
        branch = name.partition(".")[0]
        counts[branch] += p.numel()
        precision = encoder_bits if branch == "encoder" and encoder_bits is not None else bits
        if p.ndim < 2 or p.numel()//p.shape[0] % 32 or precision == 16:
            sizes[branch] += p.numel()*2
            continue
        volume[branch] += p.numel()
        rows = p.view(p.size(0), -1)
        if name in fitted:
            if precision != 4:
                raise ValueError(f"Expected W4 calibration for {name}")
            data, scale = fitted.pop(name)
            rows.copy_(decode_groups(data.to(p.device), scale.to(p.device)))
            sizes[branch] += data.numel()+2*scale.numel()
            continue
        for block in rows.split(1024):
            if precision == 4:
                data, scale = encode_groups(block)
                block.copy_(decode_groups(data, scale))
            elif precision == 8:
                data, scale = encode_rows8(block)
                block.copy_(data.float()*scale.float())
            else:
                raise ValueError("Expected 4, 8 or 16 bits")
            sizes[branch] += data.numel()+2*scale.numel()
    if fitted:
        raise ValueError(f"Unmatched projection {next(iter(fitted))}")
    print("AED weights", bits, "encoder", encoder_bits or bits, "scalars", dict(counts), "quantized", dict(volume),
          "packed tensor bytes", dict(sizes), "total", sum(sizes.values()), flush=True)
    return dict(sizes)
