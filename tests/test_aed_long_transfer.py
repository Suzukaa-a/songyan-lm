"""Regression tests for teacher alignment, scheduling, and lossless route folding."""
import io
import json
import zipfile
from collections import Counter

import numpy as np
import pytest
import torch

from fold_aed_long_transfer import fold
from prepare_aed_long_contrasts import confusions
from prepare_aed_long_teachers import match, read_transcripts
from songyan_omni.aed_quant import adjusted_scales, decode_groups, encode_groups
from songyan_omni.aed_transfer import END
from train_aed_long_transfer import (
    contrast_loss, contrast_objective, retention, schedule, speech_targets, token_loss, training_metrics,
)


def test_teacher_errors_never_replace_labels_or_teach_an_early_end():
    reference = [10, 11, 12, 13, 14, END]
    extra = match(reference, [10, 15, 11, 12, 13, 14, END])
    assert extra["keep"] == [True, False, True, True, True, True, True]
    wrong = match(reference, [10, 11, 12, 13, 15, END])
    assert wrong["keep"] == [True, True, True, True, False, False]
    short = match(reference, [10, 11, 12, 13, END])
    assert not short["keep"][-1]
    assert match(reference, [10, 11, 12, END]) is None
    assert match(reference, [END]) is None


def test_failed_decodes_are_ignored_and_collisions_do_not_overwrite(tmp_path):
    entries = [{"id": "en-3", "text": "unknown", "lang": 0},
               {"id": "en-4", "text": "truncated", "stop": 2},
               {"id": "en-5", "text": "spoken"}]
    f = tmp_path / "english.jsonl"
    f.write_text("".join(json.dumps(e) + "\n" for e in entries))
    assert read_transcripts([f]) == {"en-3": "", "en-4": "", "en-5": "spoken"}
    with pytest.raises(ValueError):
        read_transcripts([f, f])


def test_two_teachers_do_not_double_the_weight_of_consensus():
    text = [10, 11, 12, 13, 14, END]
    correct = match(text, text)
    other = match(text, [10, 99, 12, 13, 14, END])
    teachers = {"agree": {"long": correct, "english": correct},
                "differ": {"long": correct, "english": other},
                "absent": {"long": None}}
    paths = speech_targets(teachers, list(teachers), ("long", "english"))
    assert [owner for owner, *_ in paths] == [0, 1, 1]
    assert paths[0][-1] == 1.0
    assert paths[1][-1] > paths[2][-1]
    assert paths[1][-1] + paths[2][-1] == pytest.approx(1.)
    assert not paths[2][2][1]


def test_parallel_readers_keep_audio_aligned_and_replay_both_channels(tmp_path):
    def features(f, value, replay):
        n = 2 if replay else 1
        np.savez(f, lengths=np.array([3] * n), group=np.array([1]),
                 features=torch.full((n*3, 4), value, dtype=torch.bfloat16).view(torch.int16).numpy(),
                 tokens=np.array([[value, END, -100]]), ids=[str(value)])

    for value in range(5, 18):
        features(tmp_path / f"speech_{value}.npz", value, False)
    replay = io.BytesIO()
    features(replay, 61, True)
    for part in range(48):
        with zipfile.ZipFile(tmp_path / f"batch{part+1:03d}.zip", "w") as f:
            for i in range(part*24 + 1, (part+1)*24 + 1):
                f.writestr(f"{i:04d}.npz", replay.getvalue())
    def read(workers):
        batches = schedule(tmp_path, tmp_path, 42, 2, None, workers)
        return [[(int(x[0, 0]), y.tolist(), key) for x, y, tag, key in b] for b in batches]
    sequence = read(1)
    assert sequence == read(4)
    assert sequence[3] == [(61, [61, END], None)] * 2
    assert sorted((v, tuple(t), key) for b in sequence for v, t, key in b if key) == [
        (v, (v, END), str(v)) for v in range(5, 18)]


def test_kl_preserves_only_unpadded_positions():
    labels = torch.tensor([[7, END, -100]])
    a = torch.randn(1, 3, 9, requires_grad=True)
    b = torch.randn_like(a)
    loss = retention(a, b, labels)
    torch.testing.assert_close(loss, retention(a[:, :2], b[:, :2], labels[:, :2]))
    loss.backward()
    assert torch.count_nonzero(a.grad[:, -1]) == 0
    assert a.grad[:, :2].abs().sum() > 0


def test_w4_fold_preserves_bilingual_scales_and_updates_primary(tmp_path):
    enc, dec = "encoder.proj.weight", "decoder.cross.weight"
    coded, scales = encode_groups(torch.linspace(-1, 1, 128).view(2, 64))
    cal = tmp_path / "cal.pt"
    torch.save({"projections": {enc: (coded, scales)}}, cal)
    old = torch.tensor([[.99, 1.02], [1.02, 1.0]])
    new = torch.tensor([[1.003, .99], [1.01, .98]])
    initial = dict(spec={"switch_tail": True}, vectors={}, step=384,
                   gains={enc: old, dec: old}, base_tail={enc: torch.ones_like(old)},
                   cross_projections={dec: (coded, scales)})
    changes = dict(arm="trio", step=286, schedule=(286, 42, 8, .00038), gains={enc: new, dec: new})
    result = fold(initial, changes, cal)
    codes, main = result["cross_projections"][dec]
    assert torch.equal(decode_groups(codes, main), decode_groups(coded, adjusted_scales(scales, new)))
    for name, base in ((enc, scales), (dec, main)):
        assert torch.equal(adjusted_scales(base, result["gains"][name]), adjusted_scales(scales, old))
    assert torch.equal(adjusted_scales(scales, result["base_tail"][enc]), main)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton")
@pytest.mark.parametrize("channels", [1280, 4096, 1331])
def test_fused_row_quantization_matches_values_and_gradient(channels):
    from songyan_omni.aed_cuda import row8 as fused
    from songyan_omni.mobile_qat import row8
    x = torch.randn((3, channels, 21), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    x[0, :2] = 0
    x.requires_grad_(True)
    a, b = row8(x), fused(x)
    assert torch.equal(a, b)
    gradient = torch.randn_like(a)
    assert torch.equal(torch.autograd.grad(a, x, gradient)[0], torch.autograd.grad(b, x, gradient)[0])


def test_only_correct_teacher_spans_can_authorize_a_negative():
    y = [20, 21, 22, 23, 24, END]
    q = match(y, [20, 21, 26, 23, 24, END])
    c = match(y, y)
    beams = [[20, 21, 26, 23, 24], [20, 21, 27, 22, 23, 24], [20, 22, 23, 24]]
    contrasts = {"utterance": confusions(y, beams, {"long": q, "english": c})}
    z = torch.zeros(1, len(y), 32, requires_grad=True)
    costs = []
    for arm in ["duo", "trio"]:
        loss, used = contrast_loss(z, torch.tensor([y]), ["utterance"], contrasts, arm)
        assert used == 1
        costs.append(torch.autograd.grad(loss.sum(), z)[0][0])
    # The long teacher repeats the student's substitution. Only the English teacher can correct it.
    assert not costs[0][2].any()
    assert costs[1][2, 22] < 0 < costs[1][2, 26]
    assert costs[0][1, 21] < 0 < costs[0][1, 22]
    assert not costs[1][3:].any()


def test_preserve_correct_transcripts_in_ranking_loss():
    y = [8, 9, 10, END]
    assert not confusions(y, [y[:-1]], {"long": match(y, y)})
    loss, used = contrast_loss(torch.randn(1, len(y), 22), torch.tensor([y]), ["x"], {"x": []}, "trio")
    assert not used and loss.item() == 0


def test_balanced_contrast_does_not_dilute_one_mistake_in_a_long_utterance():
    z = torch.randn(1, 11, 13, generator=torch.Generator().manual_seed(92))
    y = torch.tensor([[5, 6, 7, 8, 9, 10, 7, 6, 5, 8, END]])
    labels = {"x": [[0, 9, 1, 0]]}
    short, _ = contrast_loss(z[:, :3], y[:, :3], ["x"], labels, "trio", balanced=True)
    long, _ = contrast_loss(z, y, ["x"], labels, "trio", balanced=True)
    torch.testing.assert_close(short, long)


def test_balanced_training_keeps_unmatched_labels_and_excludes_replay_from_coverage():
    z = torch.zeros(2, 3, 13, requires_grad=True)
    y = torch.tensor([[5, 6, END], [8, END, -100]])
    base = token_loss(z, y).sum(-1) / y.ne(-100).sum(-1)
    args = dict(logits=z, frozen=z.detach(), y=y, base=base, arm="trio", balanced=True,
                contrasts={"a": [[0, 9, 1, 0]], "b": []}, stats=Counter())
    short, _ = contrast_objective(**args, keys=[None, None])
    long, _ = contrast_objective(**args, keys=["a", "b"])
    torch.testing.assert_close(short, .15 * base.mean())
    gradient = torch.autograd.grad(long, z)[0]
    assert gradient[1, 0, 8] < 0
    assert not gradient[1, 2].any()
    args["stats"].update(steps=2, loss=(short + long).item(), ce=2 * base.mean().item())
    metrics = training_metrics(args["stats"])
    assert metrics["active_rate"] == .5
    assert metrics["objective_loss"] == pytest.approx((short + long).item()/2)
