"""Exercise unequal speech clocks, spike shifts and unreliable transcripts."""

from pathlib import Path

import pytest
import torch

from songyan_omni.english_distillation import aligned_states, posterior_loss

TOKENIZER_V10 = Path(__file__).parents[1] / "artifacts" / "v10" / "tokenizer_v10.json"
requires_tokenizer_v10 = pytest.mark.skipif(
    not TOKENIZER_V10.exists(),
    reason="requires gitignored artifacts/v10/tokenizer_v10.json",
)


def test_english_transfer_matches_time_without_stretching_padded_items():
    frames = torch.tensor([[0., 60., 120., 180., 240.], [0., 60., 120., 999., 999.]]).unsqueeze(-1)
    hidden, mask = aligned_states(frames, [5, 3], [4, 2])
    torch.testing.assert_close(hidden[..., 0], torch.tensor([[0., 80., 160., 240.], [0., 80., 0., 0.]]))
    assert mask.sum(1).tolist() == [4, 2]


def test_shifted_spikes_within_a_window_agree_and_odd_last_frame_still_teaches():
    a, b, silence = [5., 0., 0.], [0., 5., 0.], [0., 0., 5.]
    valid = torch.tensor([[True]*3, [True, False, False], [True]*3])
    teacher = torch.tensor([[a, silence, b], [a]*3, [b]*3], requires_grad=True)
    student = torch.tensor([[silence, a, a], [b]*3, [a]*3], requires_grad=True)
    loss = posterior_loss(student, teacher, valid, torch.tensor([1., .5, 0.]))
    loss.backward()
    assert teacher.grad is None
    torch.testing.assert_close(student.grad[0, :2], torch.zeros(2, 3), atol=1.e-7, rtol=0.)
    assert student.grad[0, 2, 1] < 0
    assert student.grad[1, 0, 0] < 0
    assert not student.grad[1, 1:].any() and not student.grad[2].any()



def test_only_monolingual_english_recordings_can_take_teacher_gradients():
    from songyan_omni.english_distillation import english_only
    en = dict(lang="en", is_csw=False)
    assert english_only([en], "early morning", "en")
    assert not english_only([en, dict(lang="cmn")], "English only", "en")
    assert not english_only([en], "early morning 早上", "en")
    assert not english_only([dict(en, is_csw=True)], "early morning", "en")
    assert not english_only([], "", "en")

def test_english_decoder_must_follow_the_correct_speech_span():
    from songyan_omni.speech_bridge import readout_alignment

    query = torch.tensor([[[[2.]], [[4.]]]])
    key = torch.tensor([[[[4.]], [[-4.]], [[40.]]]])
    text = torch.tensor([[True, False]])
    audio = torch.tensor([[True, True, False]])
    reference = dict(q_norm=query, k_norm=key, o_proj=torch.ones(1,2,1))
    padded = key.clone()
    padded[0,2,0,0] = -70.
    match = dict(reference, k_norm=padded)
    loss, context, seconds = readout_alignment([reference], [match], audio, text)
    assert (loss.item(),context.item(),seconds.item()) == (0.,0.,0.)

    wrong = key[:,[1,0,2]].clone().requires_grad_()
    misplaced = dict(match,k_norm=wrong,o_proj=torch.tensor([[[1.],[73.]]]))
    loss, context, seconds = readout_alignment([reference],[misplaced],audio,text)
    assert .079 < seconds.item() < .081
    assert context.item() == 0
    loss.backward()
    assert wrong.grad[0,0,0,0] < 0 < wrong.grad[0,1,0,0]
    assert wrong.grad[0,2,0,0] == 0



def test_free_prefix_supervision_uses_teacher_up_to_first_stop():
    from songyan_omni.speech_bridge import feedback_loss, generated_positions

    # The start prompt itself can include the stop token. The last clip hits the decoding limit.
    tokens = torch.tensor([[7, 1, 3, 7, 7, 7], [7, 1, 2, 3, 0, 2], [7, 1, 7, 7, 7, 7]])
    valid = generated_positions(tokens, 2, [7, 8])
    assert valid.tolist() == [[False, True, True, False, False], [False, True, True, True, True],
                              [False, True, False, False, False]]
    student = torch.zeros(3, 5, 9, requires_grad=True)
    teacher = torch.zeros_like(student)
    teacher[..., 4] = 5.
    teacher.requires_grad_()
    feedback_loss(student[valid], teacher[valid]).backward()
    assert (student.grad[..., 4][valid] < 0).all()
    assert (student.grad[..., 3][valid] > 0).all()
    assert not student.grad[~valid].any()
    assert teacher.grad is None

def test_english_bridge_recovers_per_channel_scale_without_learning_from_padding():
    from songyan_omni.speech_bridge import SpeechBridge

    net = SpeechBridge(width=16, layers=1, teacher_dim=2, retain=6)
    expected = torch.tensor([[[0., 70.], [2., 90.], [-1000., 1000.]], [[4., 110.], [6., 130.], [9., 9.]]])
    mask = torch.tensor([[True, True, False], [True, True, False]])
    net.fit_channels([(expected[:1], mask[:1]), (expected[1:], mask[1:])])
    z = torch.tensor([[[-3., -3.], [-1., -1.], [25., 25.]],
                      [[1., 1.], [3., 3.], [25., 25.]]], requires_grad=True)
    z = z / (5 ** .5)
    torch.testing.assert_close(net.restore_channels(z, mask), expected * mask[..., None])
    assert net.match_channels(z, expected, mask).item() < 1.e-10
    gradient = torch.autograd.grad(net.match_channels(z+1., expected, mask), z)[0]
    assert torch.all(gradient[mask] > 0)
    assert torch.count_nonzero(gradient[~mask]) == 0

def test_shared_vocabulary_transfer_keeps_human_label_when_the_teacher_is_wrong():
    from train_english_distillation import objective

    student = torch.zeros(2,3,requires_grad=True)
    teacher = torch.tensor([[10.,-5.,-1.],[10.,-5.,-1.]],requires_grad=True)
    truth = torch.tensor([1,0])
    loss,_ = objective(student,teacher,truth,1.4,.8)
    loss.backward()
    assert teacher.grad is None
    assert student.grad[0,1] < 0 < student.grad[0,0]
    assert student.grad[1,0] < 0 < student.grad[1,1]



def test_english_sentence_risk_uses_true_word_edits_and_masks_the_prompt_and_tail():
    from songyan_omni.english_risk import expected_edits,score_hypotheses,word_errors
    from songyan_omni.speech_bridge import generated_positions

    count,errors = word_errors("City of Paris.",["City of Paris","city of parties","city"])
    assert (count,errors)==(3,[0,1,2])
    ids = torch.tensor([[3,4,7,3,0],[3,4,6,3,0],[3,4,5,1,3]])
    valid = generated_positions(ids,2,[3])
    logits = torch.zeros(3,4,8,requires_grad=True)
    scores = score_hypotheses(logits,ids,valid)[None]
    loss = expected_edits(scores,torch.tensor([errors]))
    loss.backward()
    assert logits.grad[0,1,7]<0
    assert logits.grad[2,1,5]>0
    assert not logits.grad[~valid].any()
    torch.testing.assert_close(loss,expected_edits(scores,torch.tensor([errors])+6))
    assert float(expected_edits(scores.detach(),torch.ones_like(scores)))==0.



def test_english_frozen_speech_matches_the_exported_nibbles_and_row_scales():
    from songyan_lm.export import quantize_group32_int4_packed, quantize_per_row_int8
    from songyan_omni.english_risk import mobile_weight

    x = torch.randn(7,96, generator=torch.Generator().manual_seed(84))
    x[0] = 0.
    x[:,32:64] *= .00001
    raw, scale = quantize_per_row_int8(x)
    want = torch.from_numpy(raw).float()*torch.from_numpy(scale)[:,None]
    torch.testing.assert_close(mobile_weight(x,8),want,atol=0.,rtol=0.)
    packed, scale = quantize_group32_int4_packed(x)
    values = torch.from_numpy(packed).reshape(-1,16)
    q = torch.cat((values&15,values>>4),dim=-1).float()-8
    unpacked = q*torch.from_numpy(scale).half().float().reshape(-1,1)
    torch.testing.assert_close(mobile_weight(x,4),unpacked.view_as(x),atol=0.,rtol=0.)


@requires_tokenizer_v10
def test_rare_speech_pieces_reach_the_keyboard_without_a_second_text_vocabulary():
    from collections import Counter
    from pathlib import Path

    from songyan_omni.english_rows import keyboard_paths
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer

    tok = SongyanUnifiedTokenizer.load(Path(__file__).parents[1]/"artifacts/v10/tokenizer_v10.json")
    pieces = [b"", b"", b"", b"", "無".encode(), b" Westminster", b" Inter", b"national",
              b" 20", b"23 ", b" R", b"\xc3", b"\xa9", b"sum", "é".encode(), b""]
    # No training example contains these proper nouns or dates.
    kept, prefix, variants = keyboard_paths(tok, pieces, Counter({14:1}), [0,15])
    assert [kept[i] for i in prefix] == [0,15]
    assert 4 not in kept
    result = []
    for code in (5,6,7,8,9,10,11,12,13,14):
        result.extend(variants[2*kept.index(code)+int(not result)])
    assert tok.decode(result) == "Westminster International 2023  Résumé"

