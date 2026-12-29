"""Check transcript probabilities and gradients against direct path enumeration."""

from itertools import groupby, product

import pytest
import torch

from songyan_omni.context_alignment import agreement, view_mask
from songyan_omni.surface_ctc import SurfaceCTC


def exact(logits, pieces, target):
    return path_cost(logits.log_softmax(-1), pieces, target)


def path_cost(logits, pieces, target):
    paths = []
    for path in product(range(len(pieces)), repeat=len(logits)):
        raw = "".join(pieces[k] for k, _ in groupby(path) if k)
        if raw.strip().lower() == target:
            paths.append(path)
    ids = torch.tensor(paths, device=logits.device)
    return -logits[torch.arange(len(logits), device=logits.device), ids].sum(1).logsumexp(0)


@pytest.mark.parametrize("target,pieces", [
    ("hello", ["", " hello", "HELLO", "hel", "lo", "he", "llo"]),
    ("人人", ["", "人", "入", "天"]),
    ("go home", ["", "go", "home", " home", " ", "goho", "me"]),
    ("学ai", ["", "学", "AI", "a", "i", "A", "ai"]),
])
def test_probability_and_gradient(target, pieces):
    z = torch.randn(3, len(pieces), generator=torch.Generator().manual_seed(91), requires_grad=True)
    loss = SurfaceCTC(pieces).losses(z[None], [3], [target])[0]
    ref = exact(z, pieces, target)
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(*[torch.autograd.grad(v, z)[0] for v in [loss, ref]])


def test_correct_word_starts_and_missing_labels():
    graph = SurfaceCTC(["", "go", "goat", " at", "at", " ", "。"])
    z = torch.full((4, 3, 7), -35.)
    z.scatter_(2, torch.tensor([[1, 3, 0], [1, 5, 4], [1, 4, 0], [2, 0, 6]])[..., None], 20.)
    loss = graph.losses(z, [3]*4, ["go at", "go at", "go at", "goat"])
    assert loss[0] < .001 and loss[1] < .001 and loss[2] > 10 and loss[3] < .001
    assert torch.isinf(graph.losses(z[:1], [3], ["喝水"])).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA comparison")
def test_cuda_matches_cpu_with_variable_lengths():
    pieces = ["", "新", "聞", "闻", " abc", "ab", "bc", "C", "a", " ", "就", "Aa", "。"]
    targets = ["新闻abc", "abc abc", "新", "", "天", "新闻"+"abc aa "*9]
    lengths = [7, 8, 5, 2, 5, 66]
    graph = SurfaceCTC(pieces)
    z = torch.randn(len(targets), max(lengths), len(pieces), generator=torch.Generator().manual_seed(71))
    def check(x):
        x.requires_grad_()
        losses = graph.losses(x, lengths, targets)
        losses[torch.isfinite(losses)].sum().backward()
        return losses.detach().cpu(), x.grad.cpu()
    a, ga = check(z.clone())
    b, gb = check(z.cuda())
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ga, gb, rtol=1e-4, atol=6e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_local_agreement_sums_matched_paths_in_both_views(device):
    pieces = ["", "a", "A", "aa", "你", "好"]
    generator = torch.Generator().manual_seed(335)
    full, local = [torch.randn(2, 4, len(pieces), generator=generator).to(device).requires_grad_()
                   for _ in range(2)]
    labels, sizes = ["aa", "你好"], [4, 3]
    loss, count = agreement(SurfaceCTC(pieces), full, local, sizes, labels)
    logp = (full.log_softmax(-1) + local.log_softmax(-1)) * .5
    ref = torch.stack([(path_cost(row[:n], pieces, label)/3).log1p()
                       for row, n, label in zip(logp, sizes, labels)]).mean()
    assert count == 2
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(torch.autograd.grad(loss, (full, local)),
                               torch.autograd.grad(ref, (full, local)), atol=1e-5, rtol=1e-4)


def test_only_second_views_have_local_attention():
    allowed = view_mask(5, 14, [4, -1], 2, "cpu")
    assert allowed[:3].all()
    assert allowed[:, :4, :].all() and allowed[:, :, :4].all()
    assert allowed[3, 4:8, 4:8].all() and allowed[3, 8:, 8:].all()
    assert not allowed[3, 4:8, 8:].any() and not allowed[3, 8:, 4:8].any()
    assert allowed[4, 7, 9] and not allowed[4, 7, 10]



def test_word_spelling_crosses_blocks_but_cannot_override_clear_audio():
    from collections import Counter
    from audit_word_search import sentence, spellings

    vocab = spellings(Counter({"hello": 200, "a": 900, "please": 250}), 2)
    options = [[("请", 0, "")], [(" hel", 0, "")],
               [("p", 0, ""), ("lo", -.6, "")], [("一下", 0, "")]]
    assert sentence(options, vocab, 0., 0.) == "请 help一下"
    assert sentence(options, vocab, 0., 1.) == "请 hello一下"
    options[2][1] = ("lo", -6., "")
    assert sentence(options, vocab, 0., 1.) == "请 help一下"
    unknown = [[("zz", 0, "")], [("axx", 0, "")]]
    assert sentence(unknown, vocab, .5, 1.) == "zzaxx"



def test_partial_han_preserves_the_words_around_an_unknown_character():
    pieces = ["", "小", "川", "江", "河", "a", "。"]
    graph = SurfaceCTC(pieces, partial_han=True)
    z = torch.randn(2, 3, len(pieces), generator=torch.Generator().manual_seed(426), requires_grad=True)
    loss = graph.losses(z, [3, 3], ["小龘川", "小江川"])
    logp = z.log_softmax(-1)
    # With only three frames, the middle mark can be any unassigned Han row.
    # Neither neighbouring label, Latin letters, blank nor punctuation qualifies.
    expected = -logp[0, 0, 1]-logp[0, 1, 3:5].logsumexp(0)-logp[0, 2, 2]
    torch.testing.assert_close(loss[0], expected)
    torch.testing.assert_close(*[torch.autograd.grad(v, z, retain_graph=True)[0] for v in (loss[0], expected)])
    known = SurfaceCTC(pieces).losses(z[1:], [3], ["小江川"])
    torch.testing.assert_close(loss[1:], known)
    assert torch.isinf(graph.losses(z[:1], [3], ["小b川"])).all()


def test_partial_han_pools_alternatives_before_ctc_repetition():
    pieces = ["", "小", "江", "河", "川"]
    z = torch.full((1, 4, len(pieces)), -35.)
    z.scatter_(2, torch.tensor([[[1], [2], [3], [4]]]), 25.)
    graph = SurfaceCTC(pieces, partial_han=True)
    assert graph.losses(z, [4], ["小龘川"])[0] < .001
    assert graph.losses(z, [4], ["小龘龘川"])[0] > 10


def test_aed_only_encourages_emission_at_trusted_speech_peaks():
    from songyan_omni.ctc_teacher import peak_distillation

    # Rows 1 and 2 start with the same letter despite using different vocabularies.
    logits = torch.tensor([[6., 1., 1., 1.]]*3, requires_grad=True)
    classes = torch.tensor([0, 1, 1, 2])
    target = torch.tensor([[0., .92, .08], [0., 0., 1.], [0., .92, .08]])
    soft, missed, trust = peak_distillation(
        logits, target, classes, torch.tensor([1,1,1]), 1.5, torch.tensor([1., 1., 0.]))
    (soft + missed).backward()
    assert torch.isfinite(soft) and 0 < trust < 1
    assert logits.grad[0,0] > 0 and (logits.grad[0,1:3] < 0).all()
    assert not logits.grad[1].any() and logits.grad[2,0] == 0


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_visible_positions_separate_repeats_and_survive_different_english_pieces(device):
    from songyan_omni.ctc_teacher import HanAlignment, character_peaks

    pieces = ["", "人", "hello", " world", "在", "再", "。"]
    vocabulary = ["<blank>", "人", "HE", "LLO", "WORLD", "在", "再"]
    alphabet = HanAlignment(pieces, vocabulary, device)
    graph = SurfaceCTC(pieces, partial_han=True)
    text = "人人 hello world 在"
    # Two equal labels must straddle a blank. The next Han character follows
    # a two-word switch with different English tokenization on the two sides.
    x = torch.full((2, 6, len(pieces)), -20., device=device)
    x[0, torch.arange(6), [1, 0, 1, 2, 3, 4]] = 15.
    x.requires_grad_()
    nll, (graphs, posterior) = graph.from_log_probs(x.log_softmax(-1), [6, 1], [text, "人人"], align=True)
    assert torch.isinf(nll[1]) and not posterior[1].any()
    hits = list(alphabet.matches(graphs[0], text, [1, 1, 2, 3, 4, 5]))
    assert [i for _, i, _ in hits] == [0, 1, 5]
    rows, times, weights = character_peaks(posterior, [(0, states) for states, _, _ in hits])
    assert rows.tolist() == [0, 0, 0] and times.tolist() == [0, 2, 5]
    torch.testing.assert_close(weights, torch.ones_like(weights))
    assert len(list(alphabet.matches(graphs[0], text, [1, 1, 2, 3, 4, 6]))) == 2
    nll[0].backward()
    assert torch.isfinite(x.grad).all()
    assert not x.grad[1].any()


def test_ignore_ambiguous_frames_and_leave_blank_and_english_scores_to_ctc():
    from songyan_omni.ctc_teacher import conditional_kl

    student = torch.tensor([[8., -3., 4., 2.], [-1., 0., 2., 4.]], requires_grad=True)
    teacher = torch.tensor([[0., .99, .01], [0., .05, .95]])
    classes = torch.tensor([0, 1, 2, 0])
    loss, _ = conditional_kl(student, teacher, classes, torch.tensor([1, 2]), 1.,
                             occupancy=torch.tensor([1., 0.]))
    loss.backward()
    assert student.grad[0, 1] < 0 < student.grad[0, 2]
    assert not student.grad[1].any()
    assert not student.grad[:, [0, 3]].any()


def test_switch_loss_balances_scripts_and_preserves_blank_rate():
    graph = SurfaceCTC(["", "学", "习", "ai", " "], partial_han=True)
    logits = torch.randn(3, 3, 5, generator=torch.Generator().manual_seed(12), requires_grad=True)
    _, positions = graph.from_log_probs(logits.log_softmax(-1), [3, 3, 1], ["学习ai", "学习", "学ai"], align=True)
    cost = graph.switch_loss(logits, positions)
    # In three frames the first recording has just one alignment. The others
    # are monolingual or too short to align and must not supply extra labels.
    expected = -logits[0, :, 1:].log_softmax(-1).diagonal()
    torch.testing.assert_close(cost, .5 * (expected[:2].mean().log1p() + expected[2].log1p()))
    grad, = torch.autograd.grad(cost, logits)
    assert not grad[1:].count_nonzero()
    assert not grad[..., 0].count_nonzero()
    assert (grad[0, :, 1:].diagonal() < 0).all()


def test_unmapped_han_is_not_a_mixed_language_target():
    graph = SurfaceCTC(["", "大", "ai"], partial_han=True)
    z = torch.randn(1, 4, 3, requires_grad=True)
    _, positions = graph.from_log_probs(z.log_softmax(-1), [4], ["小ai"], align=True)
    loss = graph.switch_loss(z, positions)
    assert loss.item() == 0.
    assert not torch.autograd.grad(loss, z)[0].count_nonzero()

@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_homophone_contrast_keeps_aliases_and_ignores_blank_and_english(device):
    from songyan_omni.ctc_teacher import HanContrast

    pieces = ["", "机", "機", "鸡", "急", "abc", "。"]
    graph = SurfaceCTC(pieces, partial_han=True)
    contrast = HanContrast(pieces, device)
    logits = torch.zeros((2, 4, len(pieces)), device=device)
    logits[0, :, 0] = -10
    logits[0, 1, 0] = 12.
    logits[0, 3, 5] = 12.
    logits.requires_grad_()
    _, alignment = graph.from_log_probs(logits.log_softmax(-1), [4, 1], ["机机 abc", "机机"], align=True)
    loss = contrast.loss(logits, alignment)
    # Both printed forms are correct and only one other character has the same tone.
    torch.testing.assert_close(loss, logits.new_tensor(1.5).log())
    loss.backward()
    grad = logits.grad[0, [0, 2]]
    assert (grad[:, 1:3] < 0).all() and (grad[:, 3] > 0).all()
    assert not grad[:, [0, 4, 5, 6]].any()
    assert not logits.grad[1].any() and not logits.grad[0, [1, 3]].any()

