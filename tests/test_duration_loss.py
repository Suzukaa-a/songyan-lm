"""Check the duration marginal against all legal alignments, including zero-time labels."""

import pytest
import torch

from songyan_omni.duration_loss import edge_scores, marginal


def paths(scores, n, m, t=0, u=0):
    if t == n:
        if u == m:
            yield scores.new_zeros(())
        return
    for d in range(min(4, n-t)+1):
        for token in range(2):
            if (not token and d == 0) or (token and u == m):
                continue
            for rest in paths(scores, n, m, t+d, u+token):
                yield scores[t, u, token]+scores[t, u, 2+d]+rest


def test_single_frame_with_one_label_can_end_directly_or_after_blank():
    logits = torch.tensor([[[[.5, .2, .4, .6, .2, .1, .9, .7],
                             [.1, .2, .3, .4, .5, .6, .7, .8]]]], dtype=torch.double)
    scores = edge_scores(logits, torch.tensor([[0, 2]]), sigma=0.)[0]
    tokens = logits[0, 0, :, :3].softmax(-1)
    durations = logits[0, 0, :, 3:].softmax(-1)
    expected = tokens[0, 0]*(durations[0, 1]+durations[0, 0]*tokens[1, 2]*durations[1, 1])
    found = torch.logsumexp(torch.stack(list(paths(scores, 1, 1))), 0)
    assert found.exp().item() == pytest.approx(expected.item(), rel=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training loss")
def test_ragged_duration_probabilities_and_gradients():
    pytest.importorskip("cupy")
    torch.manual_seed(62)
    logits = torch.randn(4, 5, 4, 11, device="cuda", requires_grad=True)
    targets = torch.tensor([[3, 3, 1, 5], [1, 2, 5, 5], [5, 5, 5, 5], [1, 5, 5, 5]], device="cuda")
    lengths, sizes = torch.tensor([2, 3, 4, 5]), torch.tensor([3, 2, 0, 1])
    weights = torch.tensor([.2, -.25, 1., .8], device="cuda")
    scores = edge_scores(logits, targets)
    costs = marginal(scores, lengths, sizes)
    actual = torch.autograd.grad(costs, logits, weights)[0]
    raw = logits.detach().cpu().requires_grad_()
    expected = torch.stack([-torch.logsumexp(torch.stack(list(paths(s, n, m))), 0)
                            for s, n, m in zip(edge_scores(raw, targets.cpu()), lengths.tolist(),
                                               sizes.tolist(), strict=True)])
    grad = torch.autograd.grad(expected, raw, weights.cpu())[0]
    torch.testing.assert_close(costs.cpu(), expected, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(actual.cpu(), grad, atol=3e-5, rtol=1e-5)


def test_prediction_update_round_trip_keeps_acoustic_and_joint_scores_fixed(tmp_path):
    import copy
    from songyan_omni.english_expert import attach, adapted

    torch.manual_seed(141)
    model = torch.nn.Module()
    model.encoder = torch.nn.Module()
    model.encoder.layers = torch.nn.ModuleList()
    model.encoder_projector = torch.nn.Linear(4, 6)
    model.joint = torch.nn.Linear(6, 3)
    model.decoder = torch.nn.Sequential(torch.nn.Embedding(3, 4), torch.nn.Linear(4, 6))
    original = copy.deepcopy(model)
    spec = dict(decoder_only=True)
    params = attach(model, **spec)
    frames = torch.randn(2, 4)
    tokens = torch.tensor([0, 2])

    def scores(m):
        return m.joint(m.encoder_projector(frames)+m.decoder(tokens))

    before = scores(original)
    opt = torch.optim.AdamW(params.values(), lr=.03)
    scores(model).square().mean().backward()
    opt.step()
    assert not torch.allclose(before, scores(model))
    torch.testing.assert_close(model.joint(model.encoder_projector(frames)),
                               original.joint(original.encoder_projector(frames)))
    path = tmp_path/"english.pt"
    torch.save(dict(step=1, spec=spec, updates={k: v.detach() for k, v in params.items()}), path)
    restored = adapted((original, None, []), path)[0]
    torch.testing.assert_close(scores(restored), scores(model))


def test_word_competitor_keeps_reference_case_and_punctuation():
    from songyan_omni.english_expert import competing_words

    ref = "We can't see Paris, but we can hear the train."
    assert competing_words(ref, "we can't see parrots but we can hear the train") == (
        "We can't see Parrots, but we can hear the train.")
    assert competing_words(ref, "we can't see paris but we can hear the train") is None
    assert competing_words(ref, "we can't see paris but we hear the train") is None
    assert competing_words(ref, "These are different words entirely") is None


def test_margin_prefers_correct_transcript_and_skips_unreliable_pairs():
    from songyan_omni.duration_loss import lexical_margin

    gold = torch.tensor([5., 13., 3.], requires_grad=True)
    alternative = torch.tensor([4., 14., 25.], requires_grad=True)
    sizes = torch.tensor([10, 10, 10])
    loss, _ = lexical_margin(gold, alternative, sizes)
    loss.backward()
    assert gold.grad[0] > 0 and alternative.grad[0] < 0
    torch.testing.assert_close(gold.grad, -alternative.grad)
    assert torch.count_nonzero(gold.grad[1:]) == 0
    skipped, _ = lexical_margin(gold[1:], alternative[1:], sizes[1:])
    assert skipped.item() == 0


def test_joint_update_round_trip_preserves_token_history(tmp_path):
    import copy
    from songyan_omni.english_expert import attach, adapted

    torch.manual_seed(43)
    model = torch.nn.Module()
    model.encoder = torch.nn.Module()
    model.encoder.layers = torch.nn.ModuleList()
    model.encoder_projector = torch.nn.Linear(4, 6)
    model.joint = torch.nn.Module()
    model.joint.head = torch.nn.Linear(6, 3)
    model.decoder = torch.nn.Embedding(3, 6)
    original = copy.deepcopy(model)
    spec = dict(word_contrast=True)
    params = attach(model, **spec)
    frames = torch.randn(2, 4)
    tokens = torch.tensor([0, 2])

    def scores(m):
        return m.joint.head(torch.relu(m.encoder_projector(frames)+m.decoder(tokens)))

    opt = torch.optim.AdamW(params.values(), lr=.03)
    scores(model).square().mean().backward()
    opt.step()
    assert not torch.allclose(scores(model), scores(original))
    torch.testing.assert_close(model.decoder(tokens), original.decoder(tokens))
    path = tmp_path/"joint.pt"
    torch.save(dict(step=1, spec=spec, updates={k: v.detach() for k, v in params.items()}), path)
    restored = adapted((original, None, []), path)[0]
    torch.testing.assert_close(scores(restored), scores(model))

