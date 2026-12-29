import io

import pytest
import torch
from torch import nn

from export_mobile_aed import SpeechWriter, reply_prior, write_english_projection
from songyan_omni.aed_adaptation import MobileSpeechAdapter, mobile_projections, restore_mobile_adapter
from train_mobile_aed_qat import (
    attach, fold_frozen_encoder, initialize_gains, switch_tail_parameters, train_scales, train_token_scales,
)
from songyan_omni.aed_quant import (
    cross_attention_codes, decode_groups, decoder_layer_codes, encode_groups, encode_rows8, fit_projection, load_projection_codes,
    quantize_aed, restore_aed_vectors, token_projection_codes, TOKEN_WEIGHT,
)


def test_short_english_prior_preserves_digits_and_word_boundaries():
    pieces = ["<pad>", "<unk>", "<sil>", "<s>", "</s>", "▁OK", "9", "?", "嗯", "▁我"]
    prior = reply_prior(pieces)
    assert torch.all(prior[:8] == 0)
    assert torch.all(prior[8:] < 0)


@pytest.mark.parametrize("rank", [8, 16])
def test_english_update_roundtrips_both_projections_at_mobile_precision(rank):
    # Different row scales and two tiles expose transposed lanes or omitted gains.
    down = torch.zeros(rank, 128)
    up = torch.zeros(32, rank)
    j = torch.arange(rank)
    down[j, 127-j] = (j+1).float() / 7
    down[j, j] = -down[j, 127-j]
    j = torch.arange(16)
    up[2*j, j % rank] = -(j+1).float() / 23
    up[2*j+1, (15-j) % rank] = (j+1).float() / 29
    out = io.BytesIO()
    write_english_projection(SpeechWriter(out, {}, 4), down, up)
    out.seek(128)
    a = torch.frombuffer(bytearray(out.read(rank * 128)), dtype=torch.int8).view(rank, 128)
    a = a * torch.frombuffer(bytearray(out.read(64)), dtype=torch.float32)[:rank, None]
    blocks = []
    for _ in range(2):
        scale = torch.frombuffer(bytearray(out.read(64)), dtype=torch.float32)
        codes = torch.frombuffer(bytearray(out.read(rank * 16)), dtype=torch.int8).view(rank, 16)
        blocks.append(codes.T * scale[:, None])
    x = torch.arange(128, dtype=torch.float32)
    torch.testing.assert_close(torch.cat(blocks) @ (a @ x), 2 * up @ (down @ x))


@pytest.mark.parametrize("layout", ["attention", "acoustic", "audio_context"])
def test_attention_gradient_seed_preserves_source_and_roundtrips_a_real_update(layout):
    model = nn.Module()
    for branch, name, pair in (("encoder", "mhsa", "qv"), ("decoder", "cross_attn", "kv")):
        part = nn.Module()
        part.layer_stack = nn.ModuleList([nn.Module() for _ in range(16)])
        setattr(model, branch, part)
        for layer in part.layer_stack:
            attention = nn.Module()
            setattr(layer, name, attention)
            for projection in pair:
                setattr(attention, f"w_{projection}s", nn.Linear(32, 32))
            attention.fc = nn.Linear(32, 32)
    for layer in model.encoder.layer_stack[-4:]:
        for name in ("ffn1", "ffn2"):
            ffn = nn.Module()
            ffn.net = nn.Sequential(*(nn.Identity() for _ in range(4)), nn.Linear(128, 32))
            setattr(layer, name, ffn)
    model.requires_grad_(False)
    x = torch.randn(6, 128)
    layers = [model.get_submodule(key) for key in mobile_projections(model, layout)]

    def project():
        return torch.stack([layer(x[:, :layer.in_features]) for layer in layers])

    source = project()
    adapter = MobileSpeechAdapter(model, layout=layout)
    energy = adapter.initialize(model, lambda: project().square().sum().backward())
    torch.testing.assert_close(energy, torch.ones_like(energy), atol=1.e-4, rtol=1.e-4)
    torch.testing.assert_close(project(), source)
    opt = torch.optim.AdamW(adapter.parameters(), lr=.01)
    opt.zero_grad()
    project().square().sum().backward()
    opt.step()
    trained = project().detach()
    assert trained.norm() < source.norm()
    adapter.remove()
    torch.testing.assert_close(project(), source)
    state = dict(attention=adapter.state_dict(), spec={"attention_rank": 8})
    if layout != "attention":
        state["spec"]["residual_layout"] = layout
    restore_mobile_adapter(model, state)
    torch.testing.assert_close(project(), trained)


def test_four_bit_mobile_nibbles_are_signed_and_each_group_has_its_own_scale():
    x = torch.zeros(2, 64)
    x[1, [0, 16, 32, 48]] = torch.tensor([-7., 4., .25, -.4375])
    data, scales = encode_groups(x)
    assert torch.isfinite(scales).all()
    assert data[1, 0].item() == 0xc1 and data[1, 16].item() == 0x1c
    torch.testing.assert_close(decode_groups(data, scales), x)


def test_temporal_filter_update_replays_after_reload_and_mobile_export(tmp_path):
    from types import SimpleNamespace

    def acoustic():
        model = nn.Module()
        model.encoder = nn.Module()
        model.encoder.layer_stack = nn.ModuleList([nn.Module()])
        block = model.encoder.layer_stack[0]
        block.conv = nn.Module()
        block.conv.depthwise_conv = nn.Conv1d(3, 3, 33, groups=3, bias=False)
        return model.requires_grad_(False), block.conv.depthwise_conv

    model, layer = acoustic()
    train = attach(SimpleNamespace(model=model), False, temporal=True)
    x = torch.linspace(-1., 1., 3*80).view(1, 3, 80)
    before = layer(x).detach()
    optimizer = torch.optim.SGD(train.values(), lr=.01)
    layer(x).square().mean().backward()
    optimizer.step()
    expected = layer(x).detach()
    assert not torch.allclose(before, expected)
    saved = tmp_path/"filters.pt"
    torch.save({"step": 1, "vectors": train, "spec": {"bits": 4, "calibration": None,
                                                      "temporal_kernels": True}}, saved)
    restored, recovered = acoustic()
    restore_aed_vectors(restored, saved, None)
    torch.testing.assert_close(recovered(x), expected)
    out = io.BytesIO()
    SpeechWriter(out, {}, 4).small(recovered.weight)
    mobile = torch.frombuffer(out.getbuffer(), dtype=torch.float32, offset=128,
                              count=recovered.weight.numel()).reshape_as(recovered.weight)
    torch.testing.assert_close(torch.nn.functional.conv1d(x, mobile, groups=3), expected)


def test_mobile_projection_replays_learned_channel_scales_after_reload(tmp_path):
    model = nn.Module()
    model.encoder = nn.Linear(64, 4, bias=False).requires_grad_(False)
    values = torch.arange(256).reshape(4, 64).float().sub(127).div(512)
    pack = tmp_path/"cal.pt"
    torch.save({"projections": {"encoder.weight": encode_groups(values)}}, pack)
    gains = train_scales(model, pack)
    audio = torch.eye(64)
    before = model.encoder(audio).detach()
    target = before * torch.tensor([.8, 1.1, .95, 1.25])
    opt = torch.optim.SGD(gains.values(), lr=.2)
    (model.encoder(audio)-target).square().sum().backward()
    opt.step()
    after = model.encoder(audio).detach()
    assert (after-target).norm() < (before-target).norm()
    saved = tmp_path/"recovered.pt"
    torch.save({"step": 1, "vectors": {}, "gains": gains,
                "spec": {"bits": 4, "calibration": pack.name}}, saved)
    loaded = nn.Module()
    loaded.encoder = nn.Linear(64, 4, bias=False)
    checkpoint = restore_aed_vectors(loaded, saved, pack)
    torch.testing.assert_close(loaded.encoder(audio), after)

    fitted = load_projection_codes(pack, checkpoint["gains"])
    out = io.BytesIO()
    SpeechWriter(out, {loaded.encoder.weight.data_ptr(): fitted["encoder.weight"]}, 4).projection(loaded.encoder)
    raw = out.getbuffer()
    codes = torch.frombuffer(raw, dtype=torch.uint8, offset=128, count=128).reshape(4, 32)
    scales = torch.frombuffer(raw, dtype=torch.float16, offset=256, count=8).reshape(4, 2)
    torch.testing.assert_close(audio @ decode_groups(codes, scales).T, after)


def test_decoder_speech_scale_recovery_keeps_the_frozen_encoder_in_the_export(tmp_path):
    def network():
        model = nn.Module()
        model.encoder = nn.Linear(64, 64, bias=False)
        model.decoder = nn.Module()
        block = nn.Module()
        block.cross_attn = nn.Linear(64, 2, bias=False)
        block.self_attn = nn.Linear(64, 2, bias=False)
        model.decoder.layer_stack = nn.ModuleList([block])
        return model.requires_grad_(False)

    model = network()
    pack = tmp_path/"cal.pt"
    torch.save({"projections": {"encoder.weight": encode_groups(torch.eye(64))}}, pack)
    cross = cross_attention_codes(model)
    quantize_aed(model, calibration=pack)
    block = model.decoder.layer_stack[0]
    audio = torch.eye(64)
    original = block.cross_attn(audio)
    gains = train_scales(model, pack, cross=cross)
    torch.testing.assert_close(block.cross_attn(audio), original)
    with torch.no_grad():
        gains["decoder.layer_stack.0.cross_attn.weight"][:, 0] *= .5
    adapted = block.cross_attn(audio)
    torch.testing.assert_close(adapted[:32], original[:32]*.5, atol=1.e-5, rtol=0)
    torch.testing.assert_close(adapted[32:], original[32:])
    gains["encoder.weight"] = torch.full((64,), 1.5)
    saved = tmp_path/"voice.pt"
    torch.save({"step": 1, "vectors": {}, "gains": gains, "cross_projections": cross,
                "spec": {"bits": 4, "calibration": pack.name, "decoder_layers": [0]}}, saved)
    loaded = network()
    plain = loaded.decoder.layer_stack[0].self_attn(audio)
    checkpoint = restore_aed_vectors(loaded, saved, pack)
    decoded = loaded.decoder.layer_stack[0]
    torch.testing.assert_close(decoded.self_attn(audio), plain)
    torch.testing.assert_close(decoded.cross_attn(audio), adapted)
    torch.testing.assert_close(loaded.encoder(audio), model.encoder(audio)*1.5, atol=.001, rtol=0)
    for name, (codes, scales) in load_projection_codes(
            pack, checkpoint["gains"], cross=checkpoint["cross_projections"]).items():
        torch.testing.assert_close(loaded.get_parameter(name), decode_groups(codes, scales))


def test_decoder_scale_update_roundtrips_all_blocks_without_moving_vocabulary_or_encoder(tmp_path):
    from copy import deepcopy

    model = nn.Module()
    model.encoder = nn.Linear(64, 32)
    model.decoder = nn.Module()
    model.decoder.tgt_word_emb = nn.Embedding(10, 64)
    model.decoder.layer_stack = nn.ModuleList([nn.Module() for _ in range(2)])
    for layer in model.decoder.layer_stack:
        for name in ("self_attn", "cross_attn", "mlp"):
            setattr(layer, name, nn.Linear(64, 64, bias=False))
    model.requires_grad_(False)
    reference = deepcopy(model)
    pack = tmp_path/"calibration.pt"
    torch.save({"projections": {}}, pack)
    codes = decoder_layer_codes(model, cross_only=False)
    quantize_aed(model, calibration=pack)
    gains = train_scales(model, pack, cross=codes)
    x = torch.eye(64)

    def outputs(m):
        return torch.stack([part(x) for block in m.decoder.layer_stack for part in block.children()])

    old = outputs(model)
    opt = torch.optim.SGD(gains.values(), lr=.1)
    old.square().sum().backward()
    opt.step()
    updated = outputs(model).detach()
    assert (updated != old).any(dim=(1, 2)).all()
    checkpoint = tmp_path/"reader.pt"
    torch.save(dict(step=1, spec=dict(bits=4, calibration=pack.name, decoder_layers=[0, 1]),
                    vectors={}, gains=gains, cross_projections=codes), checkpoint)
    loaded = deepcopy(reference)
    restore_aed_vectors(loaded, checkpoint, pack)
    torch.testing.assert_close(outputs(loaded), updated)
    torch.testing.assert_close(loaded.encoder(x), reference.encoder(x))
    torch.testing.assert_close(loaded.decoder.tgt_word_emb.weight, reference.decoder.tgt_word_emb.weight)


@pytest.mark.parametrize("delta", [False, True])
def test_mixed_decoder_replays_both_projections_with_one_set_of_four_bit_codes(delta):
    a = nn.Linear(64, 32, bias=False)
    b = nn.Linear(64, 32, bias=False)
    original, fitted = {}, {}
    for layer, multiplier in ((b, 1.25), (a, .75)):
        key = layer.weight.data_ptr()
        codes, scales = encode_groups(layer.weight.detach())
        original[key] = scales
        if delta:
            # Exercise both signed endpoints, including crossings of FP16 exponents.
            steps = torch.tensor([-128, -1, 0, 127], dtype=torch.int16).repeat(scales.numel()//4)
            mixed = (scales.view(torch.int16) + steps.reshape_as(scales)).view(torch.float16)
        else:
            mixed = (scales.float()*multiplier).half()
        fitted[key] = codes, mixed

    stream = io.BytesIO()
    writer = SpeechWriter(stream, fitted.copy(), 4, original_scales=original.copy())
    writer.projection(a)
    writer.projection(b)
    writer.write_mixed_scales(delta=delta)
    stream.seek(128)

    def read(dtype, shape):
        size = shape.numel()*torch.empty((), dtype=dtype).element_size()
        return torch.frombuffer(bytearray(stream.read(size)), dtype=dtype).reshape(shape)

    x = torch.linspace(-1., 1., 64)
    weights = []
    for layer in (a, b):
        key = layer.weight.data_ptr()
        codes, _ = fitted[key]
        q = read(codes.dtype, codes.shape)
        scales = read(torch.float16, original[key].shape)
        torch.testing.assert_close(decode_groups(q, scales) @ x, decode_groups(codes, original[key]) @ x)
        weights.append(q)
    for layer, q in zip((a, b), weights, strict=True):
        codes, scales = fitted[layer.weight.data_ptr()]
        if delta:
            offset = read(torch.int8, scales.shape)
            mixed = (original[layer.weight.data_ptr()].view(torch.int16) + offset).view(torch.float16)
            assert torch.equal(mixed, scales)
        else:
            mixed = read(torch.float16, scales.shape)
        torch.testing.assert_close(decode_groups(q, mixed) @ x, decode_groups(codes, scales) @ x)
    assert not stream.read()


@pytest.mark.parametrize("step", [-129, 128])
def test_mixed_scale_delta_does_not_clip_unrepresentable_weights(step):
    layer = nn.Linear(64, 32, bias=False)
    key = layer.weight.data_ptr()
    codes, original = encode_groups(layer.weight.detach())
    mixed = (original.view(torch.int16) + step).view(torch.float16)
    writer = SpeechWriter(io.BytesIO(), {key: (codes, mixed)}, 4, original_scales={key: original})
    writer.projection(layer)
    with pytest.raises(ValueError, match="int8"):
        writer.write_mixed_scales(delta=True)


def test_mobile_vocabulary_uses_one_trained_matrix_for_embeddings_and_logits(tmp_path):
    def network():
        model = nn.Module()
        decoder = model.decoder = nn.Module()
        decoder.tgt_word_emb = nn.Embedding(4, 64)
        decoder.tgt_word_prj = nn.Linear(64, 4, bias=False)
        decoder.tgt_word_prj.weight = decoder.tgt_word_emb.weight
        model.requires_grad_(False)
        return model

    model = network()
    token = token_projection_codes(model)
    quantize_aed(model)
    dec = model.decoder
    ids = torch.tensor([1, 2])
    audio = torch.linspace(-1., 1., 64)
    before = dec.tgt_word_prj(audio)
    gain = train_token_scales(model, token)
    torch.testing.assert_close(dec.tgt_word_prj(audio), before)
    embedded = dec.tgt_word_emb(ids)
    embedded.square().mean().backward()
    assert gain.grad[1:3].abs().sum() > 0 and gain.grad[0].abs().sum() == 0
    dec.tgt_word_prj(audio)[0].backward()
    assert gain.grad[0].abs().sum() > 0
    torch.optim.SGD([gain], lr=.1).step()
    assert not torch.equal(dec.tgt_word_emb(ids), embedded)
    assert not torch.equal(dec.tgt_word_prj(audio), before)

    pack, saved = tmp_path/"cal.pt", tmp_path/"joint.pt"
    torch.save({"projections": {}}, pack)
    torch.save({"step": 1, "vectors": {}, "gains": {TOKEN_WEIGHT: gain.detach()}, "token_projection": token,
                "spec": {"bits": 4, "calibration": pack.name}}, saved)
    restored = network()
    state = restore_aed_vectors(restored, saved, pack)
    torch.testing.assert_close(restored.decoder.tgt_word_emb(ids), dec.tgt_word_emb(ids))
    torch.testing.assert_close(restored.decoder.tgt_word_prj(audio), dec.tgt_word_prj(audio))
    pair = load_projection_codes(pack, state["gains"], token=state["token_projection"])[TOKEN_WEIGHT]
    out = io.BytesIO()
    w = restored.decoder.tgt_word_emb
    SpeechWriter(out, {w.weight.data_ptr(): pair}, 4).projection(w)
    # Decode the one physical vocabulary stored in a mobile package.
    buf = out.getbuffer()
    codes = torch.frombuffer(buf, dtype=torch.uint8, offset=128, count=128).view(4, 32)
    scales = torch.frombuffer(buf, dtype=torch.float16, offset=256, count=8).view(4, 2)
    torch.testing.assert_close(decode_groups(codes, scales), dec.tgt_word_prj.weight)


def test_tail_update_preserves_language_gate_input_and_shared_biases(tmp_path):
    from types import SimpleNamespace

    model = nn.Module()
    model.encoder = nn.Module()
    model.encoder.layer_stack = nn.ModuleList([nn.Linear(32, 32), nn.Linear(32, 32)])
    model.requires_grad_(False)
    pack = tmp_path/"cal.pt"
    torch.save({"projections": {key: encode_groups(value) for key, value in model.named_parameters()
                                if value.ndim == 2}}, pack)
    vectors = attach(SimpleNamespace(model=model), False)
    gains = train_scales(model, pack, group_layers=1)
    tail = switch_tail_parameters(vectors, gains)
    initialize_gains(gains, {name: torch.linspace(.82, 1.13, 32) for name in gains})
    first, last = model.encoder.layer_stack
    wave = torch.eye(32)
    before = first(wave).detach().clone()
    ref = last(before).detach().clone()
    quiet = last(torch.zeros_like(before)).detach().clone()
    fold_frozen_encoder(model, vectors, gains)
    torch.testing.assert_close(last(first(wave)), ref, rtol=0, atol=0)
    opt = torch.optim.AdamW(tail.values(), lr=.01)
    last(first(wave)).square().sum().backward()
    opt.step()
    torch.testing.assert_close(first(wave), before, rtol=0, atol=0)
    torch.testing.assert_close(last(torch.zeros_like(before)), quiet, rtol=0, atol=0)
    assert not torch.allclose(last(before), ref)


def test_group_qat_starts_from_the_channel_checkpoint_and_exports_distinct_scale_updates(tmp_path):
    def encoder():
        model = nn.Module()
        model.encoder = nn.Module()
        model.encoder.layer_stack = nn.ModuleList([nn.Linear(64, 2, bias=False) for _ in range(2)])
        return model.requires_grad_(False)

    model = encoder()
    pack = tmp_path/"cal.pt"
    weights = torch.full((2, 64), .25)
    torch.save({"projections": {key: encode_groups(weights) for key, _ in model.named_parameters()}}, pack)
    gains = train_scales(model, pack, group_layers=1)
    initial = {name: torch.tensor([.75, 1.25]) for name in gains}
    initialize_gains(gains, initial)
    shared, split = model.encoder.layer_stack
    audio = torch.eye(64)
    before = shared(audio).detach()
    torch.testing.assert_close(split(audio), before)
    target = before.clone()
    target[:32] *= 1.1
    target[32:] *= .9
    opt = torch.optim.SGD(gains.values(), lr=.05)
    (split(audio) - target).square().sum().backward()
    opt.step()

    tuned = split(audio).detach()
    assert (tuned-target).norm() < (before-target).norm()
    saved = tmp_path/"groups.pt"
    torch.save({"step": 1, "vectors": {}, "gains": gains,
                "spec": {"bits": 4, "calibration": pack.name}}, saved)
    loaded = encoder()
    state = restore_aed_vectors(loaded, saved, pack)
    torch.testing.assert_close(loaded.encoder.layer_stack[0](audio), before)
    torch.testing.assert_close(loaded.encoder.layer_stack[1](audio), tuned)
    fitted = load_projection_codes(pack, state["gains"])
    exported = decode_groups(*fitted["encoder.layer_stack.1.weight"])
    torch.testing.assert_close(audio @ exported.T, tuned)


def test_fp16_scale_refit_reduces_acoustic_output_error_with_correlated_frames(tmp_path):
    random = torch.Generator().manual_seed(49181)
    frames = torch.randn(160, 18, generator=random) @ torch.randn(18, 96, generator=random)
    model = nn.Module()
    model.encoder = nn.Linear(96, 12, bias=False)
    model.encoder.weight.data.copy_(torch.randn(12, 96, generator=random))
    reference = model.encoder(frames).detach()
    nearest = frames @ decode_groups(*encode_groups(model.encoder.weight)).T
    packed, scales, _ = fit_projection(model.encoder.weight, frames.T @ frames)
    path = tmp_path/"acoustic.pt"
    torch.save({"projections": {"encoder.weight": (packed, scales)}}, path)
    quantize_aed(model, calibration=path)
    after = model.encoder(frames)
    assert (reference-after).square().mean() < (reference-nearest).square().mean()
    torch.testing.assert_close(after, frames @ decode_groups(packed, scales).T)


def test_encoder_precision_is_independent_of_tied_decoder_and_recovered_vectors(tmp_path):
    model = nn.Module()
    model.encoder = nn.Linear(64, 8)
    model.decoder = nn.Embedding(10, 64)
    model.output = nn.Linear(64, 10, bias=False)
    model.output.weight = model.decoder.weight
    codes, scales = encode_rows8(model.encoder.weight)
    decoder = decode_groups(*encode_groups(model.decoder.weight))
    quantize_aed(model, bits=4, encoder_bits=8)
    torch.testing.assert_close(model.encoder.weight, codes.float()*scales.float())
    torch.testing.assert_close(model.output.weight, decoder)
    torch.testing.assert_close(model.decoder.weight, decoder)
    path = tmp_path/"vectors.pt"
    replacement = torch.arange(8, dtype=torch.float)
    torch.save({"step": 100, "spec": {"bits": 4, "calibration": None},
                "vectors": {"encoder.bias": replacement}}, path)
    quantize_aed(model)
    restore_aed_vectors(model, path, None)
    torch.testing.assert_close(model.encoder(torch.zeros(64)), replacement)


def test_speech_recovery_applies_affine_parameters_to_the_retained_layers(tmp_path):
    model = nn.Module()
    model.encoder = nn.Linear(3, 3)
    model.decoder = nn.Module()
    model.decoder.layer_stack = nn.ModuleList(nn.Linear(3, 3) for _ in range(3))
    original = model.decoder.layer_stack[-1].weight.detach().clone()
    path = tmp_path/"compact.pt"
    torch.save({"step": 12, "spec": {"bits": 4, "calibration": None, "decoder_layers": [0, 2]},
                "frozen_encoder": {"encoder.bias": torch.ones(3)},
                "vectors": {"decoder.layer_stack.1.bias": torch.arange(3.)}}, path)
    restore_aed_vectors(model, path, None)
    audio = model.encoder(torch.zeros(3))
    result = model.decoder.layer_stack[-1](audio)
    torch.testing.assert_close(result, original.sum(1)+torch.arange(3.))
    assert model.decoder.n_layers == len(model.decoder.layer_stack) == 2
