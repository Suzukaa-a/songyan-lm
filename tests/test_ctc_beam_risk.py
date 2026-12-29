"""Check mobile candidate training against exhaustive CTC and complete mixed sentences."""

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.ctc_beam_risk import beam_expectation, compare_spans


def test_edit_training_matches_the_full_alphabet_with_repeats_and_silence():
    torch.manual_seed(496)
    x = torch.randn(2,7,13,requires_grad=True)
    windows = [(0,0,5,[[5,5],[7],[]],[0.,.2,.4]), (0,6,1,[[6],[]],[0.,.2]),
               (1,2,4,[[9,6],[6,6],[6]],[.8,.4,0.])]
    actual = beam_expectation(x,windows,1.25)
    full = x.log_softmax(-1)
    reference = []
    for i,start,n,paths,costs in windows:
        prob = full[i,start:start+n].unsqueeze(1).repeat(1,len(paths),1)
        y = torch.tensor([s for p in paths for s in p])
        score = -F.ctc_loss(prob,y,[n]*len(paths),list(map(len,paths)),reduction="none")
        reference.append((torch.softmax(score/1.25,0)*torch.tensor(costs)).sum())
    expected = sum(reference)/2
    torch.testing.assert_close(actual,expected)
    grad = torch.autograd.grad(actual,x)[0]
    torch.testing.assert_close(grad,torch.autograd.grad(expected,x)[0],atol=2e-6,rtol=1e-4)


def test_mixed_words_can_cross_a_pause_without_receiving_two_edits():
    # Only one complete English word differs; the two spellings of the first
    # span contribute to the same pronunciation.
    pieces = ["","试"," we","w","e","  ","b","t"]
    groups = [[([1,2],1.),([1,5,3,4],.1)], [([7],1.),([6],-.3)]]
    frames = np.zeros((10,9))
    frames[4,0] = 10
    spans = list(compare_spans(groups,frames,pieces,"试 web",3))
    assert len(spans)==1
    start,n,paths,edits = spans[0]
    assert (start,n,paths)==(5,5,[[7],[6]])
    assert edits==[1/3,0.]

