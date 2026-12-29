"""Low-rank residuals for speech attention projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ProjectionResidual(nn.Module):
    def __init__(self, linear, rank):
        super().__init__()
        self.down = nn.Parameter(torch.empty(rank,linear.in_features,device=linear.weight.device))
        self.up = nn.Parameter(torch.zeros(linear.out_features,rank,device=linear.weight.device))
        nn.init.kaiming_uniform_(self.down,a=math.sqrt(5))

    def apply_update(self, layer, inputs, output):
        # The base projection stays packed. Use the very same rounded activation
        # as its input and keep gradients in float on the low-rank path.
        mid = F.linear(inputs[0].float(),self.down)
        return output + F.linear(mid,self.up).to(output.dtype)


def mobile_projections(model, layout="attention"):
    # Cross-attention keys and values are computed once per utterance. Keep
    # the added work out of the incremental token loop.
    depth = len(model.encoder.layer_stack)
    tail = len(model.decoder.layer_stack)
    if layout == "audio_context":
        if (depth, tail) != (16, 16):
            raise ValueError("Audio context updates require the full speech encoder and decoder")
        # The language decision precedes these blocks. Every update runs
        # once on audio frames, including the decoder's audio K/V cache.
        return [f"encoder.layer_stack.{i}.mhsa.{p}" for i in range(12, 16)
                for p in ("w_qs", "w_vs", "fc")] + [
            f"encoder.layer_stack.{i}.ffn{p}.net.4" for i in range(12, 16) for p in (1, 2)
        ] + [f"decoder.layer_stack.{i}.cross_attn.w_{p}s" for i in range(16) for p in "kv"]
    if layout == "acoustic":
        if (depth, tail) != (16, 16):
            raise ValueError("Acoustic residuals require the full speech encoder and decoder")
        # The switch decision is available after block 12. The final
        # feed-forward outputs take the place of five square projections.
        return [f"encoder.layer_stack.{i}.mhsa.{p}" for i in (12, 13) for p in ("w_vs", "fc")] + [
            "encoder.layer_stack.15.ffn1.net.4",
            "encoder.layer_stack.15.ffn2.net.4",
            "decoder.layer_stack.8.cross_attn.w_vs",
            "decoder.layer_stack.10.cross_attn.w_ks",
            "decoder.layer_stack.10.cross_attn.w_vs",
        ]
    if layout != "attention":
        raise ValueError("Unknown speech residual layout")
    if depth < 4 or tail < 2:
        raise ValueError("Speech adaptation needs four encoder and two decoder blocks")
    return [f"encoder.layer_stack.{i}.mhsa.w_{p}s" for i in range(depth-4, depth) for p in "qv"] + [
        f"decoder.layer_stack.{i}.cross_attn.w_{p}s" for i in range(tail-2, tail) for p in "kv"]


def rounded_factor(weight):
    from .aed_quant import encode_rows8

    with torch.no_grad():
        values, scale = encode_rows8(weight)
        rounded = values * scale.float()
    return rounded + (weight - weight.detach())


class MobileResidual(ProjectionResidual):
    """Use the same rounded input and two signed byte matrices as the phone."""

    def apply_update(self, layer, inputs, output):
        mid = F.linear(inputs[0].float(), rounded_factor(self.down))
        return output + F.linear(mid, rounded_factor(self.up)).to(output.dtype)


class MobileSpeechAdapter(nn.Module):
    def __init__(self, model, rank=8, *, layout="attention"):
        super().__init__()
        self.paths = mobile_projections(model, layout)
        self.updates = nn.ModuleList()
        self.handles = []
        for name in self.paths:
            layer = model.get_submodule(name)
            update = MobileResidual(layer, rank)
            self.updates.append(update)
            self.handles.append(layer.register_forward_hook(update.apply_update))

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def initialize(self, model, backward):
        """Fit input directions to training gradients without modifying W4 codes."""
        from contextlib import ExitStack

        totals = [u.down.new_zeros(u.up.shape[0], u.down.shape[1]) for u in self.updates]

        def observe(total):
            def capture(layer, inputs, output):
                x = inputs[0].detach().reshape(-1, total.shape[1])

                def add(grad):
                    total.addmm_(grad.reshape(-1, total.shape[0]).float().T, x.float())

                output.register_hook(add)
            return capture

        with ExitStack() as stack:
            for name, total in zip(self.paths, totals, strict=True):
                layer = model.get_submodule(name)
                stack.callback(layer.register_forward_hook(observe(total)).remove)
            backward()
        with torch.no_grad():
            retained = []
            for update, grad in zip(self.updates, totals, strict=True):
                rank = update.down.shape[0]
                _, s, v = torch.svd_lowrank(grad, q=min(rank+12, *grad.shape), niter=4)
                update.down.copy_(v[:, :rank].T)
                # Exactly preserve the source output at the first update.
                update.up.zero_()
                retained.append(s[:rank].square().sum() / grad.square().sum())
            energy = torch.stack(retained)
            if not bool(torch.isfinite(energy).all()):
                raise ValueError("Missing or nonfinite speech projection gradients")
            return energy


def restore_mobile_adapter(model, state):
    spec = state["spec"]
    adapter = MobileSpeechAdapter(model, spec["attention_rank"], layout=spec.get("residual_layout", "attention"))
    adapter.load_state_dict(state["attention"])
    return adapter.eval().requires_grad_(False)


class SpeechAdapter(nn.Module):
    """Attach once, after weight rounding, without replacing any model weights."""
    projections = ("self_attn.w_qs","self_attn.w_vs","cross_attn.w_qs","cross_attn.w_vs","mlp.w_2")

    def __init__(self, decoder, last_layers, rank):
        super().__init__()
        layers = decoder.layer_stack
        if not 1 <= last_layers <= len(layers) or not 1 <= rank <= 64:
            raise ValueError("Invalid speech adapter dimensions")
        self.updates = nn.ModuleList()
        self.handles = []
        for block in layers[-last_layers:]:
            for name in self.projections:
                linear = block.get_submodule(name)
                step = ProjectionResidual(linear,rank)
                self.updates.append(step)
                self.handles.append(linear.register_forward_hook(step.apply_update))

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def load_speech_adapter(model, path, encoder, calibration):
    state = torch.load(path,map_location="cpu",weights_only=True)
    spec = state["spec"]
    if (spec["encoder"] != "/".join(encoder.parts[-2:]) or
            spec["calibration"] != calibration.name or spec["projections"] != list(SpeechAdapter.projections)):
        raise ValueError("Use this speech update with the matching decoder, acoustic vectors and calibration")
    result = SpeechAdapter(model.decoder,spec["last_layers"],spec["rank"])
    result.load_state_dict(state["adapter"])
    result.eval().requires_grad_(False)
    print("Restored speech adapter",state["step"],spec["last_layers"],spec["rank"],flush=True)
    return result

