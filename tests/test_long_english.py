"""Regression checks for the speech controls used in long-form comparisons."""

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("bits", [4, 8])
def test_precision_control_matches_exporter(bits):
    from eval_english_ceiling import round_weights
    from songyan_lm.export import quantize_group32_int4_packed, quantize_per_row_int8

    torch.manual_seed(911)
    model = torch.nn.Linear(64, 3, dtype=torch.bfloat16)
    with torch.no_grad():
        model.weight[0].zero_()
        model.weight[1, :32].mul_(.005)
    before = model.bias.detach().clone()
    if bits == 4:
        packed, scales = quantize_group32_int4_packed(model.weight)
        nibbles = packed.reshape(-1, 16)
        codes = np.concatenate((nibbles & 15, nibbles >> 4), axis=-1).astype(np.float32) - 8.
        expected = codes * scales.astype(np.float16).astype(np.float32)[:, None]
    else:
        codes, scales = quantize_per_row_int8(model.weight)
        expected = codes * scales[:, None]
    round_weights(model, bits)
    torch.testing.assert_close(model.weight, torch.tensor(expected).reshape_as(model.weight).bfloat16())
    torch.testing.assert_close(model.bias, before)


def test_name_corrections_preserve_surrounding_text_and_use_best_span():
    from calibrate_english_names import apply, key, observations

    assert key("philip") == key("filip")
    assert not list(observations("… ?! 123", set()))
    text = "Filip Dee, met Jon."
    choices = [(0, 9, "Philippe", None), (0, 5, "Philip", None),
               (6, 9, "Day", None), (15, 18, "John", None)]
    assert apply(text, choices, [.72, .93, .2, .81], .5) == "Philip Dee, met John."
    assert apply(text, choices, [.94, .93, .2, .81], .5) == "Philippe, met John."


def test_word_lattice_matches_brute_force_with_insertions_and_deletions():
    from itertools import product
    from audit_hybrid_words import lower_bound, word_options
    from songyan_omni.data_utils import _levenshtein

    first = "have we seen the harbour at noon".split()
    second = "we saw the harbor at noon yesterday".split()
    spans = list(word_options(first, second))
    for text in ("", "we saw the harbour at noon", "have we seen the harbor at two yesterday"):
        reference = text.split()
        expected = min(_levenshtein(reference, sum(choice, [])) for choice in product(*spans))
        assert lower_bound(reference, spans) == expected


def test_structured_speech_channels_keep_pairs_and_ignore_padding():
    from types import SimpleNamespace

    from songyan_omni.compact_conformer import SpeechMoments, narrow_layers

    class Branch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(3, 6)
            self.up_proj = torch.nn.Linear(3, 6)
            self.down_proj = torch.nn.Linear(6, 3)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    torch.manual_seed(742)
    a, b = Branch(), Branch()
    with torch.no_grad():
        for block in (a, b):
            for fc in (block.gate_proj, block.up_proj):
                fc.weight[3:].copy_(fc.weight[:3])
                fc.bias[3:].copy_(fc.bias[:3])
            block.down_proj.weight[:, 3:] = block.down_proj.weight[:, :3] * .01
    x = torch.randn(2, 20, 3)
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    mask[0, 8:] = False
    encoder = SimpleNamespace(layers=[SimpleNamespace(feed_forward1=a, feed_forward2=b)])
    tracker = SpeechMoments(encoder.layers)
    tracker.select(mask)
    with torch.no_grad():
        noisy = x.masked_fill(~mask[..., None], 1e4)
        expected = [f(noisy)[mask] for f in (a, b)]
    tracker.close()
    assert tracker.frames == 28
    for gram in tracker.moments.values():
        assert gram.abs().max().item() < 100
    narrow_layers(encoder, tracker.moments, 3, .0001)
    for f, ref in zip((a, b), expected, strict=True):
        assert f.up_proj(x).shape[-1] == 3
        torch.testing.assert_close(f(x)[mask], ref, atol=2.e-5, rtol=2.e-5)


def test_temporary_depth_restores_the_original_encoder():
    from songyan_omni.compact_conformer import selected_layers

    stack = torch.nn.Module()
    stack.layers = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(4)])
    wave = torch.randn(3)
    baseline = torch.nn.Sequential(*stack.layers)(wave)
    expected = stack.layers[3](stack.layers[1](wave))
    with selected_layers(stack, [1, 3]):
        torch.testing.assert_close(torch.nn.Sequential(*stack.layers)(wave), expected)
    torch.testing.assert_close(torch.nn.Sequential(*stack.layers)(wave), baseline)


def test_acoustic_update_folds_before_bfloat_rounding():
    from copy import deepcopy
    from songyan_omni.attention_adaptation import AttentionAdapters
    from songyan_omni.compact_conformer import fold_updates

    torch.manual_seed(808)
    frozen = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.Linear(6, 3)).eval().bfloat16()
    merged = deepcopy(frozen)
    updates = AttentionAdapters(frozen, 2, False, paths={"0", "1"})
    with torch.no_grad():
        for part in updates.updates:
            part.b.normal_(std=1.)
    payload = dict(model=updates.state_dict(), spec=dict(paths=updates.paths))
    fold_updates(merged, payload)
    wave = torch.randn(3, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = merged(wave)
        expected = frozen(wave)
    torch.testing.assert_close(actual.float(), expected.float(), atol=.01, rtol=.015)

