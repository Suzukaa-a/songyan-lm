import torch

from songyan_omni.disfluency import MarkerHead, candidates, choose, restore_markers


def test_recovers_missing_marker_without_taking_mass_from_words():
    scores = torch.tensor([[[8., 0., 1., 0.], [7., 8., 1., 0.], [6., 0., 8., 0.]]])
    classes = torch.tensor([[[-3., 7., 1.]]]).expand(1, 3, -1).clone().requires_grad_()
    ids = torch.tensor([0, 2, 3])
    restored = restore_markers(scores, classes, ids)
    assert restored.argmax(-1).tolist() == [[2, 1, 2]]
    torch.testing.assert_close(restored[:, 1:], scores[:, 1:])
    torch.testing.assert_close(restored.logsumexp(-1), scores.logsumexp(-1))
    restored[0, 0, 2].backward()
    assert classes.grad[0, 0, 1] > 0
    assert classes.grad[0, 1:].count_nonzero() == 0


def test_compressed_scores_give_same_paths_and_padding_is_ignored():
    head = MarkerHead(width=8, markers="啊嗯")
    ids = head.indices(["", "嗯", "我", "啊", "去"])
    taps = {d: torch.randn(2, 10, 512) for d in head.spec["depths"]}
    scores = torch.randn(2, 10, 5)
    scores[0, :3, 0] += 4.
    raw = head(taps, [5, 10])
    alone = head({d: x[:1, :5] for d, x in taps.items()}, [5])
    torch.testing.assert_close(raw[:1, :5], alone)
    bank = candidates(scores, ids)
    for bias in (-8., 0., 8.):
        expected = restore_markers(scores, raw, ids, bias)
        assert torch.equal(choose(bank, raw, ids, bias), expected.argmax(-1))



def test_blank_between_markers_and_right_padding_are_not_positive():
    from songyan_omni.disfluency import aligned_targets, marker_loss
    from songyan_omni.surface_ctc import SurfaceCTC
    graph = SurfaceCTC(["", "嗯", "好"])
    ids = torch.tensor([0, 1])
    # The first marker is faint, the second is already recognized.
    logits = torch.tensor([[[7., 6., 0.], [9., -8., 0.], [0., 8., 0.], [0., 0., 7.], [0., 9., 0.]]])
    target, valid = aligned_targets(graph, logits, [4], ["嗯嗯好"], ids)
    assert valid.item() == 1.
    assert target.tolist() == [[1, 0, 1, 0, -100]]
    raw = torch.zeros(1, 5, 2, requires_grad=True)
    marker_loss(raw, target, logits.argmax(-1) == 0, 30.).backward()
    assert raw.grad[0, 0, 1] < raw.grad[0, 2, 1] < 0.
    assert raw.grad[0, 1, 1] > 0.
    assert raw.grad[0, 4, 1] == 0.



def test_sustained_sound_cannot_duplicate_an_existing_syllable():
    from songyan_omni.disfluency import separated

    ids = torch.tensor([0, 2])
    scores = torch.zeros(1, 12, 3)
    scores[..., 0] = 5.
    scores[0, 2, 2] = 10.
    scores[0, 11, 2] = 12.  # Padding should not inhibit the end of speech.
    raw = torch.zeros(1, 12, 2)
    raw[0, [3, 7, 8, 9], 1] = torch.tensor([12., 6., 10., 7.])
    bank = separated(candidates(scores, ids), raw, ids, [11])
    assert choose(bank, raw, ids)[0, :11].tolist() == [0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0]

