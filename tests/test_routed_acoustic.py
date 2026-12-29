"""Check bilingual clip boundaries, objective gradients and the unmodified acoustic path."""
import io
from itertools import product

import numpy as np
import torch

from mine_spoken_switches import paired_onsets, turns, word_offsets
from songyan_omni.routed_acoustic import BilingualResidual, paired_risk, path_costs
from songyan_omni.unified_batches import read_record


def test_switch_turn_keeps_an_english_phrase_intact():
    text = ["查", "一", "下", "time", "zone", "怎", "么", "改"]
    pieces = ["查", "一", "下", "ti", "me", "zone", "怎", "么", "改"]
    positions = word_offsets(text, pieces)
    # Speech bursts separated by a silence. English includes a two-piece word.
    peaks = np.arange(len(pieces))*4160+2080
    wave = np.zeros(len(pieces)*4160, np.float32)
    for p in peaks:
        wave[p-1700:p+1700] = .3
    found = turns(wave, text, positions, peaks)
    assert found
    for a, b, left, right in found:
        assert a <= 3 and b >= 5
        assert left < peaks[3] < peaks[5] < right
        assert a < 3 or b > 5


def test_spoken_pair_only_removes_one_audible_word_before_the_same_english_phrase():
    tokens = ["呃", "你", "能", "开", "hot", "spot", "吗"]
    offsets = word_offsets(tokens, tokens)
    peaks = np.arange(len(tokens))*4800+2400
    wave = np.zeros(len(tokens)*4800, np.float32)
    for p in peaks:
        wave[p-1750:p+1750] = .3
    [(a, b, first, second, end)] = paired_onsets(wave, tokens, offsets, peaks)
    assert tokens[a:b] == tokens and first < peaks[0] < second < peaks[1] < peaks[-1] < end
    # A subtitle that mentions a missing filler must not create a positive example.
    wave[:second] = 0.
    assert not list(paired_onsets(wave, tokens, offsets, peaks))


def test_turn_duration_is_separate_from_original_duration(tmp_path):
    import soundfile as sf

    wave = np.arange(32000, dtype=np.int16)
    data = io.BytesIO()
    sf.write(data, wave, 16000, format="FLAC", subtype="PCM_16")
    store = tmp_path/"real_shards"
    store.mkdir()
    (store/"one.tar").write_bytes(data.getvalue())
    item = dict(tar="one.tar", member="a.flac", offset=0, size=len(data.getvalue()),
                recording_duration=2., duration=.75, turn=(7200, 19200))
    np.testing.assert_array_equal(read_record(tmp_path, item), wave[7200:19200]/32768.)


def test_restored_dialogue_uses_the_separate_index_and_keeps_the_saved_cut(tmp_path):
    import gzip
    import json
    from argparse import Namespace

    import soundfile as sf
    from prepare_speech_extension import run

    review, panel, extra = (tmp_path/name for name in ("review", "panel", "dialogue"))
    review.mkdir()
    panel.mkdir()
    (extra/"real_shards").mkdir(parents=True)
    parts = tmp_path/"dialogue.json"
    parts.write_text(json.dumps({"dialogue": ["train_0000.tar"]}))
    (review/"training.json").write_text(json.dumps({"packed": "absent.json", "rooms": str(review)}))
    torch.save({"rooms": [], "ambient": [], "competing": []}, review/"training.pt")

    wave = np.arange(32000, dtype=np.int16)
    data = io.BytesIO()
    sf.write(data, wave, 16000, format="FLAC", subtype="PCM_16")
    (extra/"real_shards/train_0000.tar").write_bytes(data.getvalue())
    row = dict(tar="train_0000.tar", member="a.flac", offset=0, size=len(data.getvalue()),
               source="spoken", id="clip", duration=2., text="今天开 meeting 吗")
    with gzip.open(extra/"train.jsonl.gz", "wt") as f:
        print(json.dumps(row), file=f)
    (panel/"training.json").write_text(json.dumps({"seed": 1, "records": 1, "replies": "mixed"}))
    label = [[3200, 20800], "spoken\tclip", "csw", "开 meeting 吗"]
    with gzip.open(panel/"references.jsonl.gz", "wt") as f:
        print(json.dumps(label), file=f)
    out = tmp_path/"restored"
    run(Namespace(review=review, restore=panel, extension_index=parts, out=out, workers=1,
                  preflight=False, replies=None))
    np.testing.assert_array_equal(np.fromfile(out/"original.f32", dtype="<f4"), wave[3200:20800]/32768.)
    with gzip.open(out/"references.jsonl.gz", "rt") as f:
        assert json.loads(f.readline()) == label


def test_same_words_do_not_prefer_a_specific_ctc_segmentation():
    pieces = ["", "我", " meeting", " meet", "ing", "没"]
    paths = [[[1, 1, 0, 2, 0, 5], [1, 0, 3, 3, 4, 5], [1, 5, 5, 5, 0, 5]]]
    assert path_costs(paths, [5], ["我 meeting"], pieces) == [[0., 0., 1/3]]


def test_sampled_gradient_matches_exact_expected_word_error():
    logits = torch.tensor([.4, .6, -.25], dtype=torch.float64, requires_grad=True)
    logp = logits.log_softmax(-1)
    error = torch.tensor([0., 1., 2.], dtype=logits.dtype)
    truth, = torch.autograd.grad((logp.exp()*error).sum(), logits, retain_graph=True)
    expectation = torch.zeros_like(truth)
    for pair in product(range(len(logits)), repeat=2):
        terms = logp[list(pair)]
        estimate = paired_risk(terms[None, :], error[list(pair)][None, :])
        gradient, = torch.autograd.grad(estimate, logits, retain_graph=True)
        expectation.add_(terms.sum().detach().exp()*gradient)
    torch.testing.assert_close(expectation, truth)


def test_untrained_routes_preserve_the_encoder():
    h = torch.randn(2, 48, 16)
    for routed in [False, True]:
        layer = BilingualResidual(16, 8, routed)
        output, _ = layer(h)
        assert torch.equal(output, h)


def test_matched_switches_preserve_words_and_gaps_on_both_sides():
    import random
    from mine_switch_pairs import matches

    text = ["下", "周", "用", "time", "zone", "好", "了", "哦"]
    cuts = {i: (i*4800, .01) for i in range(len(text)+1) if i != 4}
    pairs = list(matches(text, cuts, random.Random(123), maximum=12))
    assert pairs
    assert any(kind == "en" for _, kind, _ in pairs)
    for side, kind, (a, b, c, d) in pairs:
        assert a <= c < d <= b and 4 not in (a, b, c, d)
        if side == "start":
            assert a < c and b == d
        else:
            assert a == c and d < b
        if kind == "en":
            assert (text[a:c] + text[d:b]) == ["time", "zone"]


def test_switch_contrast_counts_both_missing_and_invented_speech():
    from songyan_omni.matched_speech import comparison
    from songyan_omni.surface_ctc import SurfaceCTC

    graph = SurfaceCTC(["", "先", " go", " "])
    scores = torch.tensor([[[-8., 6., -8., -8.], [3., -6., 0., -6.]],
                           [[-8., 6., -8., -8.], [0., -6., 3., -6.]]], requires_grad=True)
    loss, acc = comparison(graph, scores, [2, 2], ["先 go", "先"])
    loss.backward()
    assert acc.tolist() == [0., 0., 1.]
    assert scores.grad[0, 1, 2] < 0 < scores.grad[1, 1, 2]
    better, acc = comparison(graph, scores.detach().flip(0), [2, 2], ["先 go", "先"])
    assert better < loss and acc.tolist() == [1., 1., 1.]
    no_fit, acc = comparison(graph, scores, [2, 1], ["先 go", "先"])
    assert torch.isfinite(no_fit) and acc[2] == .5



def test_whole_switch_uses_the_same_recording_and_its_complete_transcript(tmp_path):
    import gzip
    import json
    import soundfile as sf
    from train_routed_acoustic import index_turns

    folder = tmp_path/"real_shards"
    folder.mkdir()
    wave = np.arange(32000, dtype=np.int16)
    path = folder/"example.flac"
    sf.write(path, wave, 16000)
    source = dict(lang="cmn", group="csw", text="主板的 USB 接口需要清理", tar=path.name,
                  member=path.name, size=path.stat().st_size, offset=0, duration=2.)
    crop = dict(line=0, member=path.name, start=4000, end=16000, text="的 USB 接")
    (tmp_path/"train.jsonl").write_text(json.dumps(source)+"\n")
    (tmp_path/"dev.jsonl").write_text("")
    turns = tmp_path/"turns.jsonl.gz"
    turns.write_bytes(gzip.compress((json.dumps(crop)+"\n").encode()))
    short, = index_turns(tmp_path, turns)
    full, = index_turns(tmp_path, turns, whole=True)
    assert short["text"] == crop["text"]
    assert full["text"] == source["text"]
    np.testing.assert_array_equal(read_record(tmp_path, short), wave[4000:16000]/32768.)
    np.testing.assert_array_equal(read_record(tmp_path, full), wave/32768.)



def test_verbatim_review_keeps_the_order_of_missing_words_and_requires_matching_neighbors():
    from audit_verbatim_training import inspect

    _, edits = inspect("我们看光碟", "我们看那个光碟", "我们看那个光碟")
    assert edits == [[3, ["那", "个"]]]
    assert inspect("我们看光碟", "我们看那个光碟", "我们看那些光碟")[1] == []
    assert inspect("这个很清楚", "这个呢就清楚", "这个呢就清楚")[1] == []


def test_single_word_contrast_uses_current_errors_without_moving_the_reference():
    import random
    from songyan_omni.data_utils import tokenize_for_mer
    from train_shared_speech import speech_rival

    rng = random.Random(7)
    reference = "嗯打开 WiFi"
    for heard, kind in [("打开 WiFi", "omitted"), ("嗯打开那个 WiFi", "inserted"),
                        ("嗯打开网", "language"), ("啊打开 WiFi", "replaced")]:
        rival, action = speech_rival(reference, heard, rng)
        assert action == kind
        if kind in ("omitted", "replaced"):
            assert tokenize_for_mer(rival) == tokenize_for_mer(heard)
        else:
            from songyan_omni.ctc_choices import distance
            assert distance(tokenize_for_mer(rival), tokenize_for_mer(reference)) == 1
    assert speech_rival(reference, reference, rng) == (reference, "none")


def test_whole_word_margin_corrects_deletion_and_extra_word_but_leaves_correct_speech_alone():
    from songyan_omni.surface_ctc import SurfaceCTC
    from train_shared_speech import supervision

    graph = SurfaceCTC(["", "啊", " wifi"])
    scores = torch.tensor([[[2., 0., -7.], [-6., -7., 3.]],
                           [[0., 2., -7.], [-6., -7., 3.]],
                           [[0., 2., -7.], [-6., -7., 3.]]], requires_grad=True)
    targets = ["啊 WiFi", "WiFi", "啊 WiFi"]
    other = [("WiFi", "omitted"), ("啊 WiFi", "inserted"), ("啊 WiFi", "none")]
    plain, _ = supervision(graph, scores, [2]*3, targets)
    ref, _, extra, counts = supervision(graph, scores, [2]*3, targets, rivals=other)
    torch.testing.assert_close(plain, ref)
    assert counts.tolist() == [2, 2]
    extra.backward()
    assert scores.grad[0, 0, 1] < 0 and scores.grad[1, 0, 1] > 0
    assert torch.isfinite(scores.grad).all() and scores.grad[2].count_nonzero() == 0


def test_sustained_recordings_keep_consecutive_speech_and_whole_words():
    from prepare_sustained_speech import passages, source_order

    clips = [dict(source="yodas31_wild_zh", group="cmn", id=f"y31_zh:video:{i}", duration=seconds)
             for i, seconds in [(0, 12.), (2, 14.), (3, 16.), (4, 19.), (7, 13.), (8, 12.)]]
    rows = [(source_order(c)[1], c) for c in clips]
    # A missing caption must never turn the previous line into adjacent speech.
    assert list(passages(rows, False)) == [clips[1:3], clips[4:6]]
    book = dict(group="book_en", member="12-45-0006.flac", id="book", duration=29.)
    assert source_order(book) == ("12-45", 6)
    assert list(passages([(6, book)], False)) == [[book]]


def test_long_form_error_attribution_preserves_trailing_insertions():
    from audit_utterance_length import details
    from types import SimpleNamespace

    row = SimpleNamespace(text="one two three four five six", lang="en")
    total, deleted, inserted, left, middle, right = details(row, "won two three four five six seven")
    assert np.isclose(total, 200/6)
    assert np.isclose(left + middle + right, total)
    assert deleted == middle == 0
    assert inserted == right


def test_typing_context_completes_a_split_english_word_without_changing_script():
    from audit_typing_context import context_options, learn

    counts = learn(["我常用 python 写项目"]*12)
    blocks = [[("我常用 py", 0., "")], [("tan", 0., ""), ("thon", -.5, ""), ("它", -.4, "")],
              [(" 写项目", 0., "")]]
    _, candidates, _ = context_options(blocks, counts, 1000)
    assert max(candidates, key=lambda p: p[1]+.2*p[2])[0] == "thon"
    assert all(t != "它" for t, _, _ in candidates)


def test_spoken_series_excludes_overlapping_prompts_before_building_a_passage(tmp_path):
    import gzip
    import json
    from prepare_sustained_speech import spoken_series
    from songyan_omni.eval_isolator import EvalIsolator

    held = EvalIsolator()
    held.add_sample("This sentence already belongs in the independent pool")
    texts = ["The workers finished harvesting rice", "This sentence already belongs in the independent pool",
             "A flock of starlings took flight", "Ships departed at sunset"]
    with (tmp_path/"train.jsonl").open("w") as f:
        for i,t in enumerate(texts):
            row = dict(group="narrated_en", lang="en", edition="en", voice="reader", source="wiki:kokoro",
                       duration=26 if i==3 else 12, id=str(i), text=t, is_synth=True, tar="readings.tar",
                       member=f"sample{i}.ogg")
            print(json.dumps(row),file=f)
    spoken_series(tmp_path, held, set(), set(), tmp_path/"selected")
    with gzip.open(tmp_path/"selected"/"training_passages.jsonl.gz") as f:
        groups = [[member for _,member in keys] for name,keys,_ in map(json.loads,f)]
    assert sorted(sorted(g) for g in groups)==[["sample0.ogg","sample2.ogg"],["sample3.ogg"]]


def test_recorded_units_do_not_invent_a_sound_for_an_unseen_word():
    import random
    from songyan_omni.acoustic_units import UnitPool, intervals

    # A repeated label with no separate center must not yield two donors for one sound.
    assert [i for i,_,_ in intervals([3,6,6,9],12)] == [0,3]
    bank = UnitPool([10], seed=38)
    bank.seeds["cmn"] = [torch.zeros(4,1,2)]
    bank.offer(5,torch.ones(3,1,2))
    rng = random.Random(45)
    assert bank.make([5,6],"cmn",rng) is None
    assert bank.make([5,6],"cmn",rng,{6:[5]}).shape[0] == 10


def test_frame_exchange_gradient_includes_ctc_repeats_and_padding():
    from songyan_omni.routed_acoustic import local_risk, replacement_costs

    logits = torch.tensor([[.3, -.1], [.5, .7], [-.2, .7], [.3, .5]],
                          dtype=torch.float64, requires_grad=True)
    logp = logits.log_softmax(-1)
    paths = [list(p)+[1] for p in product(range(2), repeat=3)]
    pieces = ["", "你"]
    costs = logits.new_tensor(path_costs([paths], [3], ["你"], pieces)[0])
    scores = torch.stack([logp[torch.arange(3), p[:3]].sum() for p in paths])
    exact, = torch.autograd.grad((costs*scores.exp()).sum(), logits, retain_graph=True)
    valid = torch.tensor([[True, True, True, False]])
    for width in (1, 2, 4):
        expectation = logits.new_zeros(())
        for i, j in product(range(len(paths)), repeat=2):
            pair = [paths[i], paths[j]]
            values, delta = replacement_costs([pair], [3], ["你"], pieces, width, 4)
            selected = logp.gather(1, torch.tensor(pair).T)
            est = local_risk(selected[None], valid, logits.new_tensor(values), logits.new_tensor(delta), width)
            expectation = expectation + (scores[i]+scores[j]).detach().exp()*est
        result, = torch.autograd.grad(expectation, logits, retain_graph=True)
        torch.testing.assert_close(result, exact)


def test_turn_contrast_keeps_split_words_together_and_targets_switches_first():
    import random
    from train_shared_speech import turn_rival
    from songyan_omni.data_utils import tokenize_for_mer

    rng = random.Random(403)
    target = "今天我们打开 notebook 就行"
    for heard in ["我们打开 note book 就行", "今天我们打开 笔记本 就行", "今天我们打开 就行"]:
        other, kind = turn_rival(target, heard, rng)
        assert kind == "switch"
        assert tokenize_for_mer(other) == tokenize_for_mer("今天"+heard.removeprefix("今天"))
    for heard in ["我今天来过", "我来过", "我今天确实来过"]:
        other, kind = turn_rival("我今天来过", heard, rng)
        assert tokenize_for_mer(other) == tokenize_for_mer(heard)
        assert kind == {"我今天来过":"none", "我来过":"omitted", "我今天确实来过":"inserted"}[heard]
    assert turn_rival("我今天来过", "随便说", rng)[1] == "none"
    assert turn_rival("he went out", "he went", rng)[1] == "none"
