"""Verify language routing and folding on the same sequence with different padding."""

import torch
from torch import nn

from songyan_omni.english_expert import Projection, spoken_text
from songyan_omni.english_gate import EnglishGate, language_loss


def test_language_inspection_ignores_frames_from_a_longer_neighbour():
    model = EnglishGate(dim=8, hidden=4)
    x = torch.randn(1, 26, 8)
    pad = torch.cat((x, torch.randn(1, 31, 8)*100), dim=1)
    base = model(x, torch.ones(1, 1, 26, dtype=torch.bool))
    other = model(pad, torch.arange(57)[None, None] < 26)
    torch.testing.assert_close(base[0], other[0])
    torch.testing.assert_close(language_loss(base, [1], [1]), language_loss(other, [1], [1]))


def test_mixed_utterance_is_not_supervised_as_all_non_english_frames():
    gate = torch.tensor([0., 0.], requires_grad=True)
    frames = torch.tensor([[1., -1.], [-.5, .5]], requires_grad=True)
    mask = torch.ones_like(frames, dtype=torch.bool)
    language_loss((gate, frames, mask), [0, 1], [-1, 1]).backward()
    assert gate.grad[0] > 0 and gate.grad[1] < 0
    assert not frames.grad[0].any() and (frames.grad[1] < 0).all()


def test_updated_projection_folds_into_one_english_matrix():
    layer = Projection(nn.Linear(12, 9).requires_grad_(False), 4)
    x = torch.randn(3, 7, 12)
    loss = layer(x).square().mean()
    loss.backward()
    torch.optim.SGD(layer.parameters(), lr=.5).step()
    expected = layer(x)
    assert not torch.equal(expected, layer.frozen(x))
    torch.testing.assert_close(layer.fold()(x), expected)


def test_english_training_targets_never_silently_drop_words_or_dates():
    assert spoken_text("That’s déjà vu.") == "that's deja vu"
    assert spoken_text("Started in 1990.") is None
    assert spoken_text("Use 这个 for now.") is None

def test_conversation_scores_ignore_padding_and_survive_restore():
    from songyan_omni.speech_mode import EarlySpeechMode, TemporalSpeechMode

    model = TemporalSpeechMode(dim=8, hidden=4)
    x = torch.randn(1, 25, 8)
    pad = torch.cat((x, torch.randn(1, 17, 8)*100), dim=1)
    expected = model.decide(x, torch.ones(1, 1, 25, dtype=torch.bool))
    restored = EarlySpeechMode.restore(dict(spec=model.spec, model=model.state_dict()))
    torch.testing.assert_close(restored.decide(pad, torch.arange(42)[None, None] < 25), expected)


def test_duration_targets_preserve_capitals_and_punctuation_without_changing_the_spoken_words():
    phrase = "That’s Mr. Gómez, in San Diego!"
    written = spoken_text(phrase, preserve_case=True)
    assert written == "That's Mr. Gomez, in San Diego!"
    assert spoken_text(written) == spoken_text(phrase)
    assert spoken_text("MAYBE I WAS WRONG", preserve_case=True) == "Maybe I was wrong"
    assert spoken_text("Wait 45 seconds", preserve_case=True) is None
