"""Compare prefix-conditioned speech training with exhaustive path probabilities."""
from itertools import product

import pytest
import torch
from torch.nn import functional as F

from songyan_omni.prefix_ctc import collapse_conditioned, edge_scores, prefix_loss


def brute_force(frames, history, target):
    logp = (frames[:, None] + history[None]).log_softmax(-1)
    accepted = []
    for path in product(range(frames.shape[-1]), repeat=len(frames)):
        prev = count = 0
        total = 0.
        for t, v in enumerate(path):
            total = total + logp[t, count, v]
            if v and v != prev:
                if count == len(target) or v != target[count]:
                    break
                count += 1
            prev = v
        else:
            if count == len(target):
                accepted.append(total)
    return -torch.stack(accepted).logsumexp(0)


@pytest.mark.parametrize("target", [[], [2], [1, 1], [1, 2, 1]])
def test_mass_and_gradient(target):
    rng = torch.Generator().manual_seed(2985)
    frames = torch.randn(4, 3, generator=rng, dtype=torch.double, requires_grad=True)
    history = torch.randn(len(target)+1, 3, generator=rng, dtype=torch.double, requires_grad=True)
    label = torch.tensor([target], dtype=torch.long)
    ref = brute_force(frames, history, target)
    scores = edge_scores(frames[None], history[None], label)
    loss = prefix_loss(scores, label, [len(frames)], [len(target)]).sum()
    torch.testing.assert_close(loss, ref)
    for got, expected in zip(torch.autograd.grad(loss, (frames, history)),
                             torch.autograd.grad(ref, (frames, history)), strict=True):
        torch.testing.assert_close(got, expected)


def test_zero_bias_is_ctc():
    gen = torch.Generator().manual_seed(271)
    audio = torch.randn(4, 10, 11, generator=gen)
    labels = torch.tensor([[1, 1, 8, 2], [1, 7, 1, 0], [0]*4, [8, 0, 0, 0]])
    size, words = [10, 7, 4, 2], [4, 3, 0, 1]
    hist = torch.zeros(4, 5, 11)
    actual = prefix_loss(edge_scores(audio, hist, labels), labels, size, words)
    expected = F.ctc_loss(audio.log_softmax(-1).transpose(0, 1), labels, size, words, reduction="none")
    torch.testing.assert_close(actual, expected)
    for x, n in zip(audio, size, strict=True):
        original = [i for i in x[:n].argmax(-1).unique_consecutive().tolist() if i]
        assert collapse_conditioned(x[:n], lambda _: hist[0, 0]) == original


def test_emitted_prefix_can_change_the_next_symbol():
    acoustic = torch.tensor([[0., 5., -3.], [5., -2., 0.], [0., 3., -1.]])
    bias = torch.tensor([0., 0., 6.])
    assert collapse_conditioned(acoustic, lambda h: bias if h else 0.) == [1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA forward-backward")
def test_cuda_lattice():
    rng = torch.Generator().manual_seed(71834)
    for width, n in ((0, 7), (12, 31), (132, 321)):
        y = torch.randint(1, 12, (8, width), generator=rng).cuda()
        t = [n - i % 4 for i in range(8)]
        u = [width*i//7 for i in range(8)]
        edge = torch.randn(8, n, width+1, 3, generator=rng).cuda().log_softmax(-1).requires_grad_()
        expected = prefix_loss(edge, y, t, u, accelerated=False)
        actual = prefix_loss(edge, y, t, u)
        torch.testing.assert_close(actual, expected, rtol=2.e-5, atol=2.e-5)
        grad, = torch.autograd.grad(actual.sum(), edge)
        gold, = torch.autograd.grad(expected.sum(), edge)
        torch.testing.assert_close(grad, gold, rtol=6.e-4, atol=8.e-5)



def test_simultaneous_decoding_matches_causal_replay():
    from songyan_omni.spoken_prefix import greedy_path
    gen = torch.Generator().manual_seed(75512)
    sounds = torch.randn(17, 24, 5, generator=gen)
    # The two spellings of label 2 may alternate without a new lexical decision.
    classes = torch.tensor([0, 1, 2, 3, 2])
    language = torch.randn(4, 4, generator=gen)
    sizes = torch.arange(8, 25)

    def predict(prefix):
        return language[prefix.cumsum(1) % 4]

    path, _ = greedy_path(sounds, sizes, classes, predict)
    for audio, n, run in zip(sounds, sizes, path, strict=True):
        last = state = 0
        for x, chosen in zip(audio[:n], run[:n], strict=True):
            expected = (x+language[state % 4][classes]).argmax()
            assert chosen == expected
            cls = int(classes[expected])
            if last != cls:
                state += cls
            last = cls



def test_causal_prefix_does_not_revise_an_earlier_tie():
    from songyan_omni.spoken_prefix import greedy_path
    # An equal-score blank can round in opposite directions in a longer batch.
    # The second frame is a definite blank regardless of the prefix.
    frames = torch.tensor([[[0., 0.], [10., -10.]]])
    def near_tie(prefix):
        value = 1.e-6 if prefix.size(1) == 1 else -1.e-6
        return torch.tensor([0., value]).expand(*prefix.shape, -1)
    path, _ = greedy_path(frames, torch.tensor([2]), torch.arange(2), near_tie)
    assert path.tolist() == [[1, 0]]

