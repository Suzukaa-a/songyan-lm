"""Exercise early routing, expert isolation, and deterministic continuation on actual PCM."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from songyan_omni.speech_coverage import Exposure
from songyan_omni.speech_mode import SpeechMode, UpperExpert, switch_density
from train_upper_expert import ContinuingTurns


def test_spoken_languages_do_not_treat_every_conversation_as_a_switch():
    from train_mandarin_route import language_target

    assert language_target("嗯。", "csw") == "cmn"
    assert language_target("今天 3 点开会", "cmn") == "cmn"
    assert language_target("用 Python 写", "cmn") == "csw"
    assert language_target("It works", "csw") == "en"
    assert language_target("佢哋", "yue") == "dialect"
    assert language_target("123", "cmn") is None


def test_switch_density_separates_embedded_words_from_read_numbers_and_pure_english():
    assert switch_density("我们试试 dropout") == 0
    assert switch_density("切换到另一个 app 里面继续看") == 1
    assert switch_density("在 2026 年更新") == 2
    assert switch_density("the next stage") == 3


def test_decision_ignores_padded_frames():
    gate = SpeechMode()
    inputs = torch.randn(2, 34, 512)
    expected = gate(inputs[:1, :15], [15])
    inputs[0, 15:] = 97.
    torch.testing.assert_close(gate(inputs, [15, 34])[:1], expected)


def test_only_selected_audio_uses_the_expert():
    layers = nn.Module()
    layers.tp_encoders = nn.Sequential(nn.Linear(512, 512))
    expert = UpperExpert(layers)
    x = torch.randn(2, 3, 512)
    before = layers.tp_encoders(x)
    with expert.install(layers, torch.tensor([0., 1.])):
        torch.testing.assert_close(layers.tp_encoders(x), before)
        loss = layers.tp_encoders(x)[1].sum()
        loss.backward()
        torch.optim.SGD(expert.parameters(), lr=.1).step()
        updated = layers.tp_encoders(x)
        torch.testing.assert_close(before[0], updated[0])
        assert (before[1]-updated[1]).norm() > .01
    torch.testing.assert_close(layers.tp_encoders(x), before)


def test_playing_overlapping_turns_then_the_whole_recording():
    data = Exposure()
    row = dict(tar="speech.tar", member="sample.wav", is_csw=True, lang="cmn", duration=36.)
    data.observe([[dict(row, turn=(0, 480000))], [dict(row, turn=(240000, 576000))]])
    assert data.summary()["csw"]["unique_hours"] == .01
    data.observe([[row]])
    assert data.summary()["csw"]["unique_hours"] == .01
    assert data.summary()["csw"]["hours"] > .02


@pytest.mark.parametrize("introduce", [None, 12, 19])
def test_resume_uses_next_audio_batch_with_the_same_prefetch_order(tmp_path, introduce):
    import soundfile as sf

    root = tmp_path/"real_shards"
    root.mkdir()
    config = dict(weights=dict(en=1.), counts=dict(en=36))
    (tmp_path/"speech.json").write_text(json.dumps(config))
    with (tmp_path/"train.jsonl").open("w") as f:
        for i in range(36):
            path = root/f"item{i}.wav"
            frames = np.arange(16000+100*i)
            sf.write(path, .1*np.sin(frames*(i+1)*.044), 16000)
            row = dict(text="reading "+str(i), lang="en", group="en", member=path.name, tar=path.name,
                       offset=0, size=path.stat().st_size, is_csw=False, is_regional=False,
                       duration=len(frames)/16000, source="recordings")
            print(json.dumps(row), file=f)
    args = SimpleNamespace(speech=tmp_path, turns=None, additional=None, seed=1843, workers=2,
                           shares=dict(en=1.), batch=5)
    if introduce is not None:
        dialogue = tmp_path / "dialogue"
        (dialogue/"real_shards").mkdir(parents=True)
        target = dialogue/"real_shards"/"conversation.wav"
        sf.write(target, .07*np.sin(np.arange(32000)*.037), 16000)
        sample = dict(row, tar=target.name, member=target.name, source="dialogue", duration=2.,
                      text="in conversation", size=target.stat().st_size, is_synth=False)
        (dialogue/"train.jsonl").write_text(json.dumps(sample)+"\n")
        args.dialogue, args.dialogue_after, args.dialogue_mix = dialogue, introduce, 0.
        args.dialogue_en, args.book_share = .4, None
    live = ContinuingTurns(args, 0)
    try:
        for step in range(19):
            _, labels, _, _ = live.batch()
            if introduce is not None and step < introduce:
                assert "in conversation" not in labels
        first = live.exposure.summary()
        wanted = [live.batch() for _ in range(7)]
        if introduce is not None:
            assert any('in conversation' in labels for _, labels, _, _ in wanted)
    finally:
        live.close()
    resumed = ContinuingTurns(args, 19)
    try:
        assert first == resumed.exposure.summary()
        for waves, text, _, _ in wanted:
            other, labels, _, _ = resumed.batch()
            assert text == labels
            for x, y in zip(waves, other, strict=True):
                np.testing.assert_array_equal(x, y)
    finally:
        resumed.close()


@pytest.mark.parametrize("after", (0, 2))
def test_folded_encoder_reproduces_adapted_features(after):
    from copy import deepcopy
    from songyan_omni.depth_training import merge_shared, shared_projections

    net = nn.Sequential()
    net.add_module("encoders0", nn.Sequential(nn.Linear(12, 8), nn.SiLU()))
    net.add_module("encoders", nn.Sequential(nn.Linear(8, 8), nn.SiLU()))
    net.add_module("tp_encoders", nn.Sequential(nn.Linear(8, 8)))
    net.add_module("tp_norm", nn.LayerNorm(8))
    original = deepcopy(net)
    wave = torch.randn(3, 25, 12)
    trainable = shared_projections(net, 4, after=after)
    torch.testing.assert_close(net(wave), original(wave))
    loss = net(wave)[..., 0].sum()
    loss.backward()
    torch.optim.SGD(trainable.parameters(), lr=.02).step()
    trained = net(wave)
    if after:
        torch.testing.assert_close(net.encoders0(wave), original.encoders0(wave), rtol=0., atol=0.)
    assert (trained - original(wave)).abs().max() > 1.e-4
    merge_shared(original, dict(spec=trainable.spec, model=trainable.state_dict()))
    torch.testing.assert_close(trained, original(wave))


def test_stacked_mel_bands_and_padding():
    from songyan_omni.depth_training import mask_speech

    features = torch.ones(4, 60, 560)
    lengths = torch.tensor([5, 12, 40, 60])
    torch.testing.assert_close(mask_speech(features, lengths, 0.), features)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(24576)
        changed = mask_speech(features, lengths, 1.)
    assert (changed == 0).any()
    for row, n in zip(changed, lengths):
        assert (row[n:] == 1).all()
        bands = row[:n].view(n, 7, 80)
        torch.testing.assert_close(bands, bands[:, :1].expand_as(bands))



def test_average_keeps_equal_speech_changes_with_opposite_low_rank_factors(tmp_path):
    from export_ctc_mobile import fold_updates

    (tmp_path/"config.json").write_text('{"base": "initial.pt"}')
    files = [tmp_path/"left.pt", tmp_path/"right.pt"]
    x = torch.tensor([[1., -2., 3.]])
    base = torch.eye(3)
    a = torch.tensor([[1., 2., 3.]])
    b = torch.tensor([[1.], [-2.], [.5]])
    for file, sign in zip(files, (1., -1.)):
        torch.save(dict(spec=dict(paths=["proj.weight"]),
                        model={"updates.0.a": sign*a, "updates.0.b": sign*b}), file)
    fold_updates({"encoder.proj.weight": base}, files, Path("initial.pt"))
    torch.testing.assert_close(x @ base.T, x + x @ a.T @ b.T)


def test_joined_switch_draws_keep_the_full_recordings_in_both_orders(tmp_path):
    import gzip
    import soundfile as sf
    from songyan_omni.data_utils import tokenize_for_mer
    from songyan_omni.speech_curriculum import WholeSwitches
    from songyan_omni.unified_batches import _unpack

    folder = tmp_path/"real_shards"
    folder.mkdir()
    records = []
    for i, (lang, text) in enumerate([("cmn", "吃完饭了。"), ("en", "Let's go home.")]):
        path = folder/f"speaker{i}.wav"
        sf.write(path, np.full(16000, .125 if i == 0 else -.125), 16000)
        records.append(dict(tar=path.name, member=path.name, lang=lang, group=lang,
                            text=text, source="readings", duration=1., size=path.stat().st_size, offset=0))
    (tmp_path/"train.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    manifest = tmp_path/"pairs.jsonl.gz"
    locations = [[i, row["member"]] for i, row in enumerate(records)]
    with gzip.open(manifest, "wt") as f:
        for order in (locations, locations[::-1]):
            print(json.dumps(order), file=f)
    source = WholeSwitches(SimpleNamespace(seed=51, context_after=15, context_share=1.,
                                           whole_pairs=manifest, speech=tmp_path))
    groups = [[{"is_csw": True}], [{"is_csw": True}], []]
    source.include(15, groups)
    assert list(map(len, groups)) == [1, 1, 0]
    source.include(16, groups)
    assert not groups[2]
    waves, labels, languages = _unpack((tmp_path, groups[:2], 600, 0.))
    assert set(languages) == {"cmn", "en"}
    for wave, label, first in zip(waves, labels, languages):
        start = .125 if first == "cmn" else -.125
        np.testing.assert_allclose(wave[:16000], start)
        np.testing.assert_allclose(wave[-16000:], -start)
        expected = records if first == "cmn" else records[::-1]
        assert tokenize_for_mer(label) == [t for r in expected for t in tokenize_for_mer(r["text"])]


def test_short_captions_preserve_switches_and_the_original_split(tmp_path):
    import gzip
    import soundfile as sf
    from songyan_omni.speech_curriculum import ShortCaptions
    from songyan_omni.unified_batches import _unpack

    root = tmp_path/"expanded"
    (root/"real_shards").mkdir(parents=True)
    path = root/"real_shards"/"sentence.wav"
    sf.write(path, .05*np.sin(np.arange(32000)*.022), 16000)
    row = dict(text="那就明天吧", member=path.name, tar=path.name, offset=0, size=path.stat().st_size,
               group="cmn", lang="cmn", is_csw=False, is_regional=False, duration=2.,
               source="yodas2_zh000_exp")
    (root/"train.jsonl").write_text(json.dumps(row)+"\n")
    index = tmp_path/"reviewed.jsonl.gz"
    with gzip.open(index, "wt") as f:
        print(json.dumps([0, path.name, 1]), file=f)
    opts = SimpleNamespace(expanded=root, short_captions=index, seed=19, short_share=1., short_after=7)
    source = ShortCaptions(opts)
    cmn = dict(row, text="很高兴认识你")
    mixed = dict(cmn, is_csw=True)
    english = dict(cmn, lang="en")
    groups = [[cmn], [mixed], [cmn, english], [dict(cmn, is_regional=True)], []]
    before = [g.copy() for g in groups]
    source.include(7, groups)
    assert groups == before
    source.include(8, groups)
    assert groups[1:] == before[1:]
    waves, labels, _ = _unpack((tmp_path, groups[:1], 128, 0.))
    assert labels == ["那就明天吧"]
    np.testing.assert_allclose(waves[0], sf.read(path)[0])
    (root/"train.jsonl").write_text(json.dumps(dict(row, val_bucket="cmn"))+"\n")
    with pytest.raises(ValueError):
        ShortCaptions(opts)


def test_short_clips_check_both_audio_edges_including_an_incomplete_frame():
    from prepare_short_speech import edge_quality

    waveform = np.zeros(32241, dtype=np.float32)
    waveform[4800:-4800] = .12*np.sin(np.arange(len(waveform)-9600)*.09)
    assert edge_quality(waveform) == "keep"
    for region in (slice(0, 400), slice(-240, None)):
        bad = waveform.copy()
        bad[region] = .11
        assert edge_quality(bad) == "active_edge"


def test_frame_prior_ignores_batch_padding():
    from audit_word_margins import log_prior

    logp = torch.tensor([[[.3, .7], [.1, .9]], [[.1, .9], [.95, .05]]]).log()
    actual = log_prior(logp, [2, 1]).exp()
    torch.testing.assert_close(actual, torch.tensor([[[.2, .8]], [[.1, .9]]]))


def test_early_routing_reuses_only_the_requested_upper_projections():
    from copy import deepcopy
    from eval_upper_expert import route_at_trunk
    from songyan_omni.depth_training import shared_projections
    from songyan_omni.speech_mode import EarlySpeechMode

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2, bias=False)
            nn.init.eye_(self.proj.weight)

        def forward(self, x, mask):
            return self.proj(x), mask

    model = nn.Module()
    model.encoders0 = nn.Sequential(Layer())
    model.encoders = nn.Sequential(Layer())
    model.tp_encoders = nn.Sequential(Layer())
    model.tp_norm = nn.LayerNorm(2)
    all_blocks = shared_projections(deepcopy(model), 1)
    with torch.no_grad():
        for index, pair in enumerate(all_blocks.updates, 1):
            pair.a.fill_(1.)
            pair.b.fill_(index)
    expert = UpperExpert.from_shared(model, 2, {"model": all_blocks.state_dict(), "spec": all_blocks.spec})
    probe = torch.zeros(5, 4)
    probe[2, 0], probe[2, 3] = 1., -1.
    router = EarlySpeechMode(probe, 2)
    wave = torch.zeros(2, 7, 2)
    wave[:, 4:6, 0] = torch.tensor([[1.], [-1.]])
    wave[:, 6] = torch.tensor([[-50., 0.], [90., 0.]])
    mask = torch.tensor([[[True]*6+[False]]]*2)
    draft = SimpleNamespace(speech=SimpleNamespace(encoder=model))
    with route_at_trunk(draft, router, {1: expert}, "normal"):
        h, _ = model.encoders0[0](wave, mask)
        h, _ = model.encoders[0](h, mask)
        torch.testing.assert_close(h, wave)
        active, _ = model.tp_encoders[0](h, mask)
        torch.testing.assert_close(active[0, 4], torch.tensor([4., 3.]))
        torch.testing.assert_close(active[1], wave[1])
    unchanged, _ = model.tp_encoders[0](wave, mask)
    torch.testing.assert_close(unchanged, wave)

def test_spoken_cantonese_videos_do_not_cross_partitions():
    from holdout_cantonese import select_segments

    segments = {str(i): [(1, 5000, "廣東話"), (5100, 9300, "下半段")] for i in range(20)}
    allowed = {f"{key}_1_5000" for key in segments}
    held = select_segments(segments)
    train = select_segments(segments, allowed)
    assert train and held and train.keys().isdisjoint(held)
    assert train.keys() | held.keys() == segments.keys()
    assert all(group == [(1, 5000, "廣東話")] for group in train.values())


def test_conversation_training_preserves_cantonese_and_read_english():
    from validate_conditional_speech import route_for_conversation

    assert route_for_conversation("hi", "en", [{"source": "public/yodas-granary:en"}]) == 0
    assert route_for_conversation("hi", "en", [{"source": "fsicoli/common_voice_22_0:en"}]) == 2
    assert route_for_conversation("我寫 APP", "cmn", [{"source": "fsicoli/common_voice_22_0:yue"}]) == 3
    assert route_for_conversation("我写 APP", "cmn", [{"source": "fsicoli/common_voice_22_0:zh-CN"}]) == 0



def test_long_expert_uses_only_real_frames_and_keeps_mixed_and_cantonese_paths():
    from songyan_omni.speech_mode import EarlySpeechMode, SUSTAINED_FRAMES

    probe = torch.zeros(1025, 4)
    probe[:4] = torch.eye(4)
    router = EarlySpeechMode(probe, 10, sustained=True)
    width = SUSTAINED_FRAMES + 8
    states = torch.zeros(6, width, 512)
    states[:, 0, :4] = torch.eye(4)[[0, 1, 2, 3, 2, 1]]
    mask = torch.ones(6, 1, width)
    mask[4:, :, SUSTAINED_FRAMES+3:] = 0
    # Routing is shared across the utterance. Short items must remain short
    # even if a much longer utterance is present in the same minibatch.
    assert router.decide(states, mask).argmax(-1).tolist() == [1, 2, 2, 0, 0, 0]

def test_local_expert_keeps_other_frames_unchanged():
    layers = nn.Module()
    layers.tp_encoders = nn.Sequential(nn.Linear(4, 4))
    expert = UpperExpert(layers, rank=2)
    with torch.no_grad():
        for parameter in expert.parameters():
            parameter.fill_(.2)
    x = torch.ones(2, 3, 4)
    original = layers.tp_encoders(x)
    with expert.install(layers):
        mixed = layers.tp_encoders(x)
    change = mixed-original
    assert change.norm() > .1
    switches = torch.tensor([[0., 1., .25], [.5, 0., 0.]])
    with expert.install(layers, switches):
        torch.testing.assert_close(layers.tp_encoders(x), original + switches[..., None]*change)


def test_short_utterance_inside_one_local_window_matches_full_gate():
    from songyan_omni.speech_mode import TemporalSpeechMode

    gate = TemporalSpeechMode(dim=8, hidden=4)
    states = torch.randn(2, 25, 8)
    valid = torch.arange(25)[None, None, :] < torch.tensor([9, 21])[:, None, None]
    whole = gate(states, valid)
    local = gate.local_scores(states, valid, 25)
    for i, n in enumerate((5, 17)):
        torch.testing.assert_close(local[i, :n], whole[i].expand(n, -1))


def test_nearby_switch_supervision_distinguishes_the_surrounding_language():
    from train_local_route import neighbourhoods

    mass = torch.zeros(3, 160, 2)
    mass[:, ::5, 0] = 1.
    mass[0, 89:95, 1] = 1.
    labels = neighbourhoods(mass, torch.tensor([150, 160, 160]), torch.tensor([False, True, False]),
                            torch.tensor([False, False, True]))
    assert labels[0, 4] == 1
    assert labels[0, 94] == 0
    assert labels[0, 147] == 1
    assert labels[0, 150] == -1
    assert (labels[1] == 3).all()
    assert (labels[2] == 0).all()


def test_transcript_loss_can_train_local_gate_without_changing_the_expert():
    from songyan_omni.speech_mode import TemporalSpeechMode
    from songyan_omni.speech_mode import varying_expert

    class Stem(nn.Module):
        def forward(self, x, mask):
            return x, mask

    net = nn.Module()
    net.encoders0 = nn.Sequential(Stem())
    net.encoders = nn.Sequential()
    net.tp_encoders = nn.Sequential(nn.Linear(8, 8))
    net.requires_grad_(False)
    expert = UpperExpert(net, rank=2).requires_grad_(False)
    for param in expert.parameters():
        param.fill_(.1)
    gate = TemporalSpeechMode(depth=1, dim=8, hidden=4)
    states = torch.ones(2, 102, 8)
    mask = torch.arange(102)[None, None] < torch.tensor([60, 102])[:, None, None]
    with varying_expert(net, expert, gate):
        out, _ = net.encoders0[0](states, mask)
        before = net.tp_encoders(out)
        before[:, 5].sum().backward()
        torch.optim.SGD(gate.parameters(), lr=.05).step()
        out, _ = net.encoders0[0](states, mask)
        after = net.tp_encoders(out)
    assert after[:, 5].sum() < before[:, 5].sum()
    torch.testing.assert_close(after[0, 60:], before[0, 60:])


def test_merging_the_shared_update_preserves_time_varying_expert_output(tmp_path):
    from copy import deepcopy
    from export_ctc_mobile import fold_updates
    from songyan_omni.depth_training import shared_projections
    from songyan_omni.speech_mode import TemporalSpeechMode, varying_expert

    class Stem(nn.Module):
        def forward(self, x, mask):
            return x, mask

    net = nn.Module()
    net.encoders0 = nn.Sequential(Stem())
    net.encoders = nn.Sequential()
    net.tp_encoders = nn.Sequential(nn.Sequential(nn.Linear(8, 8)))
    net.tp_norm = nn.LayerNorm(8)
    net.requires_grad_(False)
    merged = deepcopy(net)
    expert = UpperExpert(net, rank=2, after=1).requires_grad_(False)
    for p in expert.parameters():
        p.uniform_(-.2, .2)
    gate = TemporalSpeechMode(depth=1, dim=8, hidden=4).eval().requires_grad_(False)
    states = torch.randn(2, 102, 8)
    mask = torch.arange(102)[None, None] < torch.tensor([60, 102])[:, None, None]

    def read(model):
        return model.tp_encoders(model.encoders0[0](states, mask)[0])

    with varying_expert(net, expert, gate):
        original = read(net)
        shared = shared_projections(net, 2, after=1)
        read(net).sum().backward()
        torch.optim.SGD(shared.parameters(), lr=.1).step()
        expected = read(net)
    assert not torch.allclose(original, expected)
    route = ["router.pt", "expert.pt"]
    (tmp_path/"config.json").write_text(json.dumps({"base": "initial.pt", "frozen_route": route}))
    path = tmp_path/"update.pt"
    torch.save(dict(spec=shared.spec, model=shared.state_dict()), path)
    weights = {"encoder."+name: value for name, value in merged.state_dict().items()}
    with pytest.raises(ValueError):
        fold_updates(weights, [path], Path("initial.pt"))
    fold_updates(weights, [path], Path("initial.pt"), frozen_route=list(map(Path, route)))
    with varying_expert(merged, expert, gate):
        torch.testing.assert_close(read(merged), expected)



def test_training_and_loading_the_gated_expert_preserves_unselected_frames(tmp_path):
    from songyan_omni.depth_training import routed_projections
    from export_ctc_mobile import fold_updates

    encoder = nn.Module()
    encoder.encoders0 = nn.Sequential(nn.Linear(8, 8))
    encoder.encoders = nn.Sequential()
    encoder.tp_encoders = nn.Sequential(nn.Sequential(nn.Linear(8, 8)))
    encoder.tp_norm = nn.LayerNorm(8)
    encoder.requires_grad_(False)
    state = torch.randn(2, 7, 8)
    mixing = torch.tensor([[0., 0., 0., 1., 1., 1., 1.], [0., .4, .5, 1., 1., 0., 0.]])
    before = encoder.tp_encoders(state)
    expert = UpperExpert(encoder, rank=2, after=1).requires_grad_(False)
    with expert.install(encoder, mixing):
        trainable = routed_projections(encoder, expert)
        optimizer = torch.optim.SGD(trainable.parameters(), lr=.05)
        encoder.tp_encoders(state).sum().backward()
        optimizer.step()
        expected = encoder.tp_encoders(state)
    assert not torch.allclose(expected, before)
    torch.testing.assert_close(expected[mixing == 0.], before[mixing == 0.])
    update = dict(spec=trainable.spec, model=trainable.state_dict())
    loaded = UpperExpert.from_shared(encoder, 1, update)
    with loaded.install(encoder, mixing):
        torch.testing.assert_close(encoder.tp_encoders(state), expected)
    (tmp_path/"config.json").write_text(json.dumps({"base": "original.pt", "fit_expert": True}))
    path = tmp_path/"trained.pt"
    torch.save(update, path)
    with pytest.raises(ValueError):
        fold_updates({}, [path], Path("original.pt"))



def test_estimated_edit_savings_preserve_local_speech_and_short_turns():
    from songyan_omni.expert_utility import change_weights, paired_objective

    choices = torch.tensor([[.2, .8], [.8, .2], [.5, .5]])
    duration = torch.tensor([1., 0., .4])
    gains, times = change_weights(choices, duration, torch.tensor([[0., .5], [1., 1.], [-1., 0.]]))
    torch.testing.assert_close(gains, torch.tensor([[.2, .8], [1., 1.], [0., 0.]]))
    torch.testing.assert_close(times, torch.tensor([.5, 0., .4]))
    # The mixed path wins for one speaker but loses for another. Ties cast no vote.
    errors = torch.tensor([[2, 3, 1, 2], [2, 1, 4, 3]])
    votes = torch.zeros(2, 3, requires_grad=True)
    paired_objective(votes, errors, torch.tensor([9, 24])).backward()
    assert (-votes.grad.sign()).tolist() == [[-1., 1., 0.], [1., -1., -1.]]


def test_utility_preserves_utterance_when_batched_with_long_audio():
    from songyan_omni.speech_mode import TemporalSpeechMode
    from songyan_omni.expert_utility import ExpertUtility, learned_policy

    torch.manual_seed(77)
    gate = TemporalSpeechMode()
    policy = learned_policy(ExpertUtility(), gate, .1)
    inputs = torch.randn(2, 520, 512)
    mask = torch.arange(520)[None, None, :] < torch.tensor([240, 520])[:, None, None]

    def gains(x, valid):
        local = gate.gains(x, valid)[0]
        duration = ((valid[:, 0, 4:].sum(1)*.006)-1.).clamp(0., 1.)
        return policy(x, valid, local, duration)

    single, time = gains(inputs[:1, :240], mask[:1, :, :240])
    inputs[0, 240:] = 87.
    together, durations = gains(inputs, mask)
    torch.testing.assert_close(single, together[:1, :240])
    torch.testing.assert_close(time, durations[:1])
