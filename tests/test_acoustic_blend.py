"""Check that a learned transfer needs only the original encoder at inference."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from songyan_omni.acoustic_blend import TransferRates, from_factors


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders0 = nn.ModuleList([nn.Linear(6, 4)])
        self.encoders = nn.ModuleList([nn.Linear(4, 4)])
        self.tp_encoders = nn.ModuleList([nn.Linear(4, 2)])

    def forward(self, x):
        for layer in (*self.encoders0, *self.encoders, *self.tp_encoders):
            x = layer(x)
        return x


def test_acoustic_training_folds_into_the_same_inference_network():
    torch.manual_seed(5790)
    base, guide = Tower(), Tower()
    x = torch.randn(7, 6)
    draft = deepcopy(base)
    delta = TransferRates(draft,guide.state_dict(),channels=2)
    mix = deepcopy(base)
    with torch.no_grad():
        for p, q in zip(mix.encoders.parameters(),guide.encoders.parameters(),strict=True):
            p.lerp_(q,.25)
    expected = mix(x)
    torch.testing.assert_close(draft(x),expected)
    opt = torch.optim.AdamW(delta.parameters(),lr=.02)
    draft(x).square().mean().backward()
    opt.step()
    result = draft(x)
    assert not torch.allclose(result,expected)
    saved = dict(model=delta.state_dict(),spec=delta.spec)
    state = {name:from_factors(name,w,guide.state_dict()[name],saved)
             for name,w in base.state_dict().items()}
    base.load_state_dict(state)
    torch.testing.assert_close(base(x),result)


def test_acoustic_group_quantization_preserves_correlated_features_after_packing():
    from songyan_omni.acoustic_quant import calibrated_group32, pack_group32

    rng = torch.Generator().manual_seed(7301)
    w = torch.randn(2, 37, 128, generator=rng)
    inputs = torch.randn(2, 128, 512, generator=rng)
    inputs[:, :32] += 3*inputs[:, 96:]
    codes, scales = calibrated_group32(w, inputs @ inputs.transpose(1, 2))
    packed = pack_group32(codes).reshape(2, 37, -1, 16)
    decoded = (torch.cat((packed & 15, packed >> 4), dim=-1).float()-8)*scales.float().unsqueeze(-1)
    actual = (decoded.flatten(-2)-w) @ inputs
    simple = w.unflatten(-1, (-1, 32))
    naive = (simple/scales.unsqueeze(-1)).round()*scales.unsqueeze(-1)
    assert actual.square().mean() < ((naive.flatten(-2)-w) @ inputs).square().mean()


def test_group_scale_fit_reduces_projection_error_without_new_codes():
    from songyan_omni.acoustic_quant import calibrated_group32, refit_group32

    rng = torch.Generator().manual_seed(702)
    x = torch.randn(2,128,507,generator=rng)
    x[:,32:64] += 1.8*x[:,:32]
    w = torch.randn(2,16,128,generator=rng)
    w[:,0] = 0.
    gram = x@x.transpose(1,2)
    codes,base = calibrated_group32(w,gram)
    updated = refit_group32(w,gram,codes,base)

    def errors(scale):
        unpacked = codes.float()*scale.half().float().repeat_interleave(32,dim=-1)
        return ((unpacked-w)@x).square().mean(-1)

    assert errors(updated).mean() < errors(base).mean()
    assert torch.count_nonzero(errors(updated)[:,0]) == 0


def test_fold_transfer_matches_supervised_attention_after_mixing(tmp_path):
    from argparse import Namespace
    from export_acoustic_transfer import apply_transfer_update
    from songyan_omni.attention_adaptation import AttentionAdapters

    torch.manual_seed(91)
    original = Tower()
    adapted = deepcopy(original)
    adapter = AttentionAdapters(adapted,2,False,paths={"encoders.0","tp_encoders.0"})
    x = torch.randn(4,6)
    opt = torch.optim.AdamW(adapter.parameters(),lr=.1)
    adapted(x).square().sum().backward()
    opt.step()
    path = tmp_path/"update.pt"
    torch.save(dict(step=1,model=adapter.state_dict(),
                    spec=dict(transfer=(1,50,.25),rank=2,paths=adapter.paths)),path)
    args = Namespace(update=path,range=(1,50),mix=.25,learned=None)
    weights = {"encoder."+k:v for k,v in original.state_dict().items()}
    apply_transfer_update(weights,args,prefix="encoder.")
    torch.testing.assert_close(original(x),adapted(x))


def test_verified_long_audio_and_rejected_formatting_are_distinct():
    from prepare_transfer_batches import pool_name

    row = dict(source="espnet/yodas2:zh000",duration=26.,text="今天说一下新出的手机",
               lang="cmn",is_csw=False,is_regional=False,review="FireRedASR2-AED-CTC")
    assert pool_name("passages",row)=="continuous"
    assert pool_name("passages",dict(row,review="rejected"))=="review"
    assert pool_name("speech",dict(row,review="keep",is_csw=True))=="switch"


def test_language_gate_cancels_the_full_update_on_dialogue_and_interpolates_between_words():
    from export_ctc_mobile import subtract_update

    def factors(paths, rank):
        model = {}
        for i in range(len(paths)):
            model[f"updates.{i}.a"] = torch.randn(rank, 7)
            model[f"updates.{i}.b"] = torch.randn(11, rank)
        return {"spec": {"paths": paths, "rank": rank}, "model": model}

    def project(branch, path):
        i = branch["spec"]["paths"].index(path)
        return branch["model"][f"updates.{i}.b"] @ branch["model"][f"updates.{i}.a"]

    routed = factors(["early", "middle", "late"], 3)
    learned = factors(["late", "middle"], 2)
    packed = subtract_update(routed, learned)
    p = torch.tensor([0., .15, .6, 1.])[:, None]
    x = torch.randn(4, 7)
    for path in routed["spec"]["paths"]:
        a = project(routed, path)
        b = project(learned, path) if path != "early" else torch.zeros_like(a)
        mobile = x @ b.T + p * (x @ project(packed, path).T)
        torch.testing.assert_close(mobile, p * (x @ a.T) + (1-p) * (x @ b.T), atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("freeze_input", [False, True])
def test_large_utterance_gradients_are_bounded_before_batch_reduction(freeze_input):
    from songyan_omni.attention_adaptation import AttentionAdapters
    from songyan_omni.depth_training import recording_gradients

    torch.manual_seed(9581)
    audio = Tower().double()
    adapter = AttentionAdapters(audio, 2, False, paths={"encoders.0", "tp_encoders.0"}).double()
    with torch.no_grad():
        for p in adapter.parameters():
            p.normal_(std=.2)
    if freeze_input:
        for branch in adapter.updates:
            branch.a.requires_grad_(False)
    tuned = [p for p in adapter.parameters() if p.requires_grad]
    clips = torch.randn(4, 8, 6, dtype=torch.double)
    clips[-1] *= 90
    reference = audio(clips)
    exact = []
    for clip in clips:
        loss = audio(clip[None]).square().mean()
        gradients = torch.autograd.grad(loss, tuned)
        exact.append(torch.cat([v.flatten() for v in gradients]))
    norms = torch.stack(exact).norm(dim=1)
    cap = float(norms[:-1].max()*2)
    assert norms[-1] > cap
    expected = torch.stack(exact)
    expected[-1] *= cap/norms[-1]
    with recording_gradients(adapter, len(clips)) as reduce_gradients:
        prediction = audio(clips)
        torch.testing.assert_close(prediction, reference)
        individual = reduce_gradients(prediction.square().mean(), cap)
    torch.testing.assert_close(individual, norms)
    torch.testing.assert_close(torch.cat([p.grad.flatten() for p in tuned]), expected.mean(0))
    torch.testing.assert_close(audio(clips[:1]), reference[:1])

