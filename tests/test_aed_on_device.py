import gzip
import io
import itertools
import json
import os
import tarfile
import zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from analyze_unified_csw import analyze as analyze_mixed, content_errors
from compare_aed_beams import score_ctc
from eval_aed_windows import join, recordings, slices, waveform
from eval_native_aed import Native
from eval_native_golden import Recording, evaluate as score_package
from export_aed_english import expand_rows
from export_mobile_aed import acoustic_switch
from export_standalone_dictation import emissions
from package_mobile import voice_zip
from prepare_aed_risk import alternatives
from prepare_review_audio import choose as select_recordings
from probe_aed_quiet import statistics, transit_pairs
from score_dialogue_asr import error_rates, load_hypotheses, reference_group
from score_car_speech import run as score_car
from train_mobile_aed_qat import (
    Alternatives, Recordings, SpeechStarts, beam_contrast, foreground_pair, microphone_pairs, onset_objective, unseen_transcripts,
    SwitchContrast, word_contrasts,
)
from train_aed_switch_gate import cutoff, local_loss, script_lookup, script_spans, scripts, selection, split_conversations
from train_long_aed import CachedSpeech, beam_inputs, split_books, split_sources
from train_dictation_route import partition as partition_audio, target as dictation_target
from train_aed_language_gate import (
    ENGLISH, MANDARIN, OTHER, LanguageGate, choose, gate_targets, language_family, pair_recordings,
    reading_evidence, script_evidence, speech_class,
)
from songyan_omni.aed_adaptation import ProjectionResidual
from songyan_omni.aed_transfer import AedGuide, END, PAD, START
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.golden import load_dialogue_references


def test_switch_calibration_separates_speakers_and_controls_each_monolingual_group():
    records = [
        [j, f"nsc\tnsc4_SE{i}-SP{2*i+j}_{j}", "csw", f"切换 group {i} {j}"]
        for i in range(120) for j in range(2)
    ]
    corpus = SimpleNamespace(labels=records, train=np.arange(len(records)))
    fit, calibration = selection(corpus, 128)
    assert fit and calibration and len(fit)+len(calibration) == len(records)
    assert not {i//2 for i in fit}.intersection(i//2 for i in calibration)

    # The smaller English sample must remain protected when there are
    # many more easy Mandarin examples than English examples.
    labels = torch.tensor([scripts("今天几点")] * 200 + [scripts("see you")] * 5 + [scripts("明天 meet")])
    values = torch.tensor([[4., -5.]] * 200 + [[1., 4.]] * 5 + [[2., 4.]])
    active = values.amin(1) > cutoff(values, labels, .05)
    assert active[-1] and not active[:-1].any()


def test_switch_decision_is_evaluated_on_whole_unseen_conversations():
    rows = []
    for session in range(8):
        for speaker in (2*session, 2*session+1):
            for i, (lang, text) in enumerate((("csw", "在开 meeting"), ("en", "in a meeting"))):
                rows.append([i, f"source\tnsc4_SE{session}-SP{speaker}_{i}", lang, text])
    rows.append([0, "source\tnsc4_SE9-SP20_1", "csw", "下班去 gym"])
    parts = split_conversations(enumerate(rows), 123)
    assert all(parts)
    assert sorted(i for part in parts for i in part) == list(range(len(rows)-1))
    for part in parts:
        for session in {i//4 for i in part}:
            assert set(range(4*session, 4*session+4)) <= set(part)


def test_editor_improvement_does_not_change_the_recognizer_score():
    def turn(name, target):
        return SimpleNamespace(split=name, lang="cmn", text=target, entities=(),
                               load=lambda: np.zeros(16000, dtype=np.float32))

    clips = [turn("ascend_zh", "我想买票"), turn("ascend_csw", "不要 cancel")]
    recognized = iter(["我我想买票", "不要 cancel"])
    edits = {"我我想买票": "我想买票。", "不要 cancel": "要 cancel。"}
    result = io.BytesIO()
    report = score_package(lambda pcm: (next(recognized), 0, 0), clips, result,
                           keep=np.array([False, True]), editor=edits.__getitem__)
    assert report["full"]["splits"]["ascend_zh"]["errors"] == 1
    assert report["edited"]["splits"]["ascend_zh"]["errors"] == 0
    assert report["selected"]["splits"]["ascend_csw"]["errors"] == 0
    assert report["selected_edited"]["splits"]["ascend_csw"]["errors"] == 1


def test_overlong_take_counts_as_missing_and_the_next_take_still_works():
    library = os.environ.get("SONGYAN_SPEECH_LIB")
    fixture = os.environ.get("SONGYAN_VOICE_FIXTURE")
    if not library or not fixture:
        pytest.skip("Set SONGYAN_SPEECH_LIB and SONGYAN_VOICE_FIXTURE to replay a keyboard take")
    root = Path(fixture)
    speech = np.fromfile(root / "mandarin.pcm", dtype="<i2").astype(np.float32) / 32768
    phrase = (root / "mandarin.txt").read_text().strip()

    def clip(wave):
        return SimpleNamespace(split="ascend_zh", lang="cmn", text=phrase, entities=(), load=lambda: wave)

    # Reaching the keyboard's recording limit must not remove a hard example
    # from the denominator or leave a partial transcript for the next take.
    clips = [clip(np.pad(speech, (0, 60 * 16000))), clip(speech)]
    with closing(Native(Path(library), root / "mandarin.syad", 2, 10,
                        reader_bits=4, activity=root / "voice.syav")) as model:
        scores = score_package(Recording(model), clips, io.BytesIO(), keep=np.array([False, True]))
    assert scores["recording_limits"] == 1
    assert scores["full"]["splits"]["ascend_zh"]["mer_pct"] == 50
    assert scores["selected"]["splits"]["ascend_zh"]["errors"] == 0


def test_dictation_reports_content_separately_without_excusing_missing_words():
    clips = [SimpleNamespace(split=split, uid="turn", lang="cmn", text="嗯不要买 RTX 4080")
             for split in ("ascend_csw", "cs_dialogue_test")]
    runs = {name: {(c.split, c.uid): text for c in clips}
            for name, text in [("literal", "不要买 RTX 4080"), ("altered", "要买 RTX 4090")]}
    report = analyze_mixed(clips, runs)["ascend_csw"]
    assert report["literal"]["mer"] > 0 and report["literal"]["content"]["mer"] == 0
    counts = report["altered"]["content"]["counts"]
    assert counts["digits_changed"] == counts["negation_changed"] == 1
    assert counts["edits"] == 2
    assert report["altered"]["content"]["paired"]["losses"] == 1
    assert content_errors(["嗯"], [])["edits"] == 1
    assert content_errors(["哦", "嗯", "好"], ["好"])["edits"] == 1
    assert content_errors(["听", "嗯", "ok"], ["听", "ok"])["edits"] == 1
    assert content_errors(["额", "度"], ["度"])["edits"] == 1


def test_content_flags_contractions_and_spoken_numbers_after_mer_tokenization():
    ref = tokenize_for_mer("嗯 I didn't say 三点十五分")
    changed = content_errors(ref, tokenize_for_mer("I did say 三点五十分"))
    assert changed["negation_changed"] == changed["spoken_numerals_changed"] == 1
    kept = content_errors(ref, tokenize_for_mer("I didn’t say 三点十五分"))
    assert kept["negation_changed"] == kept["spoken_numerals_changed"] == kept["edits"] == 0
    assert not content_errors(tokenize_for_mer("John T Smith"), [])["negation_clips"]


def test_one_short_switch_has_the_same_weight_as_the_surrounding_speech(tmp_path):
    table = tmp_path/"dict.txt"
    table.write_text("<blank> 0\n中 1\n▁OK 2\n2 3\n<zh_en> 4\n")
    lookup = script_lookup(table, "cpu")
    sequence = torch.tensor([[1, 0, 1, 2, 3, 0], [1, 1, 0, 0, 0, 0]])
    logits = F.one_hot(sequence, 5).float()*30
    spans = script_spans(logits, [5, 2], [[1, 1, 2, 3], [1, 1]], lookup)
    assert torch.allclose(spans[0], torch.tensor([[1., 0.], [0., 0.], [1., 0.], [0., 1.], [0., 0.], [0., 0.]]))
    assert not spans[1].any()
    prediction = torch.zeros_like(spans, requires_grad=True)
    local_loss(prediction, spans).backward()
    grad = prediction.grad
    assert grad[0, 3, 0] > 0 and grad[0, 3, 1] < 0
    assert torch.allclose(grad[0, 3], -grad[0, [0, 2]].sum(0))
    assert not grad[0, [1, 4, 5]].any() and not grad[1].any()


@pytest.mark.parametrize("kind,encoder", [("attention_only", "init_encoder"), ("decoder_scales", "from_encoder"),
                                           ("switch_tail", "init_encoder")])
def test_speech_switch_keeps_the_fitted_cutoff_and_rejects_a_different_encoder(tmp_path, kind, encoder):
    torch.manual_seed(718)
    gate = LanguageGate(width=32)
    path = tmp_path/"gate.pt"
    source = {"layers": 12, "width": 32, "calibration": "w4.pt", "vectors": "m/step_0100.pt"}
    x = torch.randn(10, 12, 1280)
    lengths = torch.tensor([12, 10, 4, 1, 2, 8, 11, 10, 9, 3])
    scores = gate(x, lengths).amin(1)
    cut = scores.detach().sort().values[4:6].mean()
    torch.save({"spec": source, "weights": gate.state_dict(), "threshold": cut}, path)
    spec = {kind: True, "calibration": "w4.pt", encoder: "m/step_0100.pt"}
    down, bias, up, offset, threshold = acoustic_switch(path, spec)
    frames = F.linear(F.silu(F.linear(x, down, bias)), up, offset)
    valid = torch.arange(x.size(1))[None, :] < lengths[:, None]
    mass = (frames-threshold).exp().masked_fill(~valid[:, :, None], 0.).sum(1)
    assert torch.equal((mass > lengths[:, None]).all(1), scores > cut)
    with pytest.raises(ValueError):
        acoustic_switch(path, {**spec, encoder: "other/step_0100.pt"})


def test_mixed_tail_cannot_silently_replace_the_primary_recognizer():
    with pytest.raises(ValueError, match="--switch-gate"):
        acoustic_switch(None, {"switch_tail": True})
    assert acoustic_switch(None, {}) is None


def test_importable_voice_archive_keeps_original_license_and_training_attribution():
    assets = {"mandarin.syad": b"weights", "voice.syav": b"voice",
              "MODEL_LICENSE": b"upstream terms", "NOTICE": b"upstream authors"}
    profile = dict(component="speech", tier="S", format=2, options={},
                   files={k:dict(source="restore/"+k, bytes=len(v)) for k,v in assets.items()})
    def read(relative):
        return io.BytesIO(assets[relative.removeprefix("restore/")])

    output = io.BytesIO()
    voice_zip(profile, read, output, training_credits="训练录音来源")
    with zipfile.ZipFile(output) as archive:
        assert archive.read("NOTICE").decode() == "upstream authors\n\n训练录音来源\n"
        assert archive.read("MODEL_LICENSE") == assets["MODEL_LICENSE"]
        assert set(archive.namelist()) == set(assets) | {"profile.json"}
        assert b"restore/" not in archive.read("profile.json")
    with pytest.raises(ValueError):
        voice_zip(profile, read, io.BytesIO(), training_credits="音"*22000)


@pytest.mark.parametrize("tier", ["S", "M"])
def test_voice_download_compresses_and_restores_model_data(tier):
    block = bytes(range(256)) * 256
    files = {"mandarin.syad": block, "voice.syav": b"speech", "MODEL_LICENSE": b"terms", "NOTICE": b"credits"}
    if tier == "M":
        files.update({"mandarin.syma": block, "speech.sydr": block, "voice.syat": b"gate"})
    profile = dict(component="speech", tier=tier, format=2, options={},
                   files={k: dict(source=k, bytes=len(v)) for k, v in files.items()})
    editor = b"SYPT\x02\x00\x00\x00" + block
    output = io.BytesIO()
    voice_zip(profile, lambda key: io.BytesIO(files[key]), output, io.BytesIO(editor))
    with zipfile.ZipFile(output) as archive:
        for key, data in {**files, "voice.sypost": editor}.items():
            assert archive.read(key) == data
            if len(data) >= len(block):
                assert archive.getinfo(key).compress_size < len(data)


def test_balanced_speech_replays_every_language_without_using_the_holdout(tmp_path):
    def make_panel(name, groups):
        path = tmp_path/name
        path.mkdir()
        lengths = np.arange(5, 5+len(groups))
        np.save(path/"sizes.npy", lengths)
        np.zeros(lengths.sum(), dtype="<f4").tofile(path/"original.f32")
        with gzip.open(path/"references.jsonl.gz", "wt") as f:
            for i, lang in enumerate(groups):
                print(json.dumps([i, f"{name}:{i}", lang, f"{name} {i}"]), file=f)
        return path

    languages = ["csw"]*5+["cmn", "regional_cmn", "yue", "en", "cmn", "en"]
    root = make_panel("base", languages)
    corpus = Recordings(root)
    args = SimpleNamespace(batch=2, seed=14, csw_share=.5)
    draws = list(itertools.islice(corpus.batches(args), 12))
    assert all(len(set(row)) == 2 for row in draws)
    assert sum(languages[i] == "csw" for row in draws for i in row) == 12
    assert {i for row in draws for i in row} == set(range(1, len(languages)))

    new = Recordings(root, conversation=make_panel("dialogue", ["csw"]*4))
    changed = list(itertools.islice(new.batches(args), 12))
    assert sum(i >= len(languages) for row in changed for i in row) == 6
    assert sum(0 < i < 5 for row in changed for i in row) == 6
    assert [row for row in changed if 5 <= row[0] < len(languages)] == [
        row for row in draws if languages[row[0]] != "csw"]

    # Each conversation archive extends the index. A supplied mixed schedule
    # must leave replay identical, including after resuming mid-epoch.
    combined = Recordings(root, conversation=[tmp_path/"dialogue", make_panel("extra", ["csw"]*2)])
    plan = [[11, 16], [1, 3], [15, 13], [4, 14], [2, 12], [11, 15]]
    args.steps, args.switch_batches = 12, tmp_path/"mixed.json.gz"
    with gzip.open(args.switch_batches, "wt") as f:
        json.dump(plan, f)
    ordered = [list(row) for row in itertools.islice(combined.batches(args), args.steps)]
    assert [row for row in ordered if row[0] < 5 or row[0] >= len(languages)] == plan
    assert [row for row in ordered if 5 <= row[0] < len(languages)] == [
        row for row in draws if languages[row[0]] != "csw"]
    assert [list(row) for row in itertools.islice(combined.batches(args), 7, args.steps)] == ordered[7:]
    for bad in ([0, 1], [1, 5], [14, 14], [2, 17]):
        with gzip.open(args.switch_batches, "wt") as f:
            json.dump([bad, *plan[1:]], f)
        with pytest.raises(ValueError):
            next(combined.batches(args))


def test_mixed_turn_reads_only_its_labeled_audio_from_the_training_archive(tmp_path):
    from pack_course_speech import store_clip

    np.save(tmp_path/"sizes.npy", np.full(10, 800))
    np.zeros(8000, dtype="<f4").tofile(tmp_path/"original.f32")
    with gzip.open(tmp_path/"references.jsonl.gz", "wt") as f:
        for i in range(10):
            print(json.dumps([i, i, "cmn", f"原录音{i}"]), file=f)
    extra = tmp_path/"turns"
    (extra/"real_shards").mkdir(parents=True)
    wave = np.linspace(-.5, .5, 16000, dtype=np.float32)
    with tarfile.open(extra/"real_shards"/"train.tar", "w") as tar:
        row = store_clip(tar, "speaker", wave)
    row.update(id=15, source="speech", tar="train.tar", text="先看 video", is_csw=True,
               turn=[2030, 11230], recording_duration=1., duration=9200/16000)
    with gzip.open(extra/"clips.jsonl.gz", "wt") as f:
        print(json.dumps(row), file=f)
    corpus = Recordings(tmp_path, conversation=extra)
    np.testing.assert_allclose(corpus.audio(10), wave[2030:11230], atol=1/32768)
    assert corpus.labels[10][2:] == ["csw", "先看 video"]
    replay = tmp_path/"english"
    replay.mkdir()
    (replay/"real_shards").symlink_to(extra/"real_shards", target_is_directory=True)
    with gzip.open(replay/"clips.jsonl.gz", "wt") as f:
        print(json.dumps(dict(row, id=16, text="watch this", lang="en", is_csw=False,
                              turn=[0, 2030], duration=2030/16000)), file=f)
    paired = Recordings(tmp_path, conversation=extra, replay_archive=replay)
    np.testing.assert_array_equal(paired.audio(10), corpus.audio(10))
    np.testing.assert_allclose(paired.audio(11), wave[:2030], atol=1/32768)
    assert paired.labels[11][2:] == ["en", "watch this"]
    assert list(paired.conversation) == [10]
    with pytest.raises(ValueError):
        Recordings(tmp_path, conversation=replay)
    with gzip.open(extra/"clips.jsonl.gz", "wt") as f:
        print(json.dumps(dict(row, val_bucket="dev")), file=f)
    with pytest.raises(ValueError):
        Recordings(tmp_path, conversation=extra)


def test_competing_paths_share_the_correct_audio_and_accumulate_gradients():
    k = torch.nn.Linear(3, 4)
    v = torch.nn.Linear(3, 4)
    shared = SimpleNamespace(w_ks=k, w_vs=v)
    guide = AedGuide.__new__(AedGuide)
    guide.decoder = SimpleNamespace(layer_stack=[SimpleNamespace(cross_attn=shared)])
    guide.predict = lambda x, mask, q: (k(x)*q).softmax(1)*v(x)*mask
    signal = torch.randn(2, 5, 3, requires_grad=True)
    mask = torch.ones(2, 5, 1)
    mask[1, -1] = 0
    owners = torch.tensor([0, 1, 1, 1])
    queries = torch.randn(4, 1, 4)
    actual = guide.predict_paths(signal, mask, queries, owners)
    reference = guide.predict(signal[owners], mask[owners], queries)
    torch.testing.assert_close(actual, reference)
    params = (signal, k.weight, v.weight)
    torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), params),
                               torch.autograd.grad(reference.square().sum(), params))


def test_confident_wrong_beam_still_teaches_the_transcript_with_phone_scores():
    # Both hypotheses end in EOS. The shorter one is a confident deletion.
    logits = torch.tensor([[-48., 3.], [1.5, .1], [1., 2.], [-48., 3.], [1., 0.]], requires_grad=True)
    tokens = torch.tensor([0, 0, 1, 1, 0])
    paths = torch.tensor([0, 0, 0, 1, 2])
    ce, loss, mass = beam_contrast(logits, tokens, paths, [2, 1], [0., .5, 0.], 1.25)
    expected = F.cross_entropy(logits[[0, 1, 2, 4]], tokens[[0, 1, 2, 4]])
    torch.testing.assert_close(ce, expected)
    lp = (logits*.8).log_softmax(-1)
    good = (lp[0, 0]+lp[1, 0]+lp[2, 1])/(8/6)**.6
    wrong = lp[3, 1]
    torch.testing.assert_close(loss, F.softplus(wrong-good)*.5/2)
    torch.testing.assert_close(mass, (torch.sigmoid(good-wrong)+1)/2)
    loss.backward()
    assert logits.grad[0, 0] < -.1
    assert torch.count_nonzero(logits.grad[4]) == 0


def test_live_beam_risk_counts_eos_and_contrasts_a_confident_deletion():
    from songyan_omni.aed_online import phone_risk

    # The first recording has a long reference, a deletion and an
    # equivalent spelling. The second has only the supplied transcript.
    targets = torch.tensor([[0, 1], [1, -100], [1, 1], [1, -100]])
    owners = torch.tensor([0, 0, 0, 1])
    ranks = torch.tensor([0, 1, 2, 0])
    errors = torch.tensor([0., .5, 0., 0.])
    logits = torch.tensor([[[1., -1.], [-2., 0.]], [[1., 2.], [4., 6.]],
                           [[0., 0.], [-2., 0.]], [[0., 1.], [0., 0.]]])
    risk = phone_risk(logits, targets, owners, ranks, errors, 2, 4, False)
    lp = (logits*.8).log_softmax(-1)
    scores = torch.stack([(lp[0, 0, 0]+lp[0, 1, 1])/(7/6)**.6, lp[1, 0, 1],
                          (lp[2, 0, 1]+lp[2, 1, 1])/(7/6)**.6])
    torch.testing.assert_close(risk, torch.stack([scores.softmax(0)[1]*.5, scores.new_zeros(())]))
    logits[0, 0, 0] = logits[2, 0, 1] = -100
    logits.requires_grad_()
    phone_risk(logits, targets, owners, ranks, errors, 2, 4, True).sum().backward()
    assert logits.grad[0, 0, 0] < -.01 and logits.grad[2, 0, 1] < -.01
    assert logits.grad[1, 0, 1] > 0
    assert not logits.grad[3].any() and not logits.grad[1, 1].any()


def test_online_risk_preserves_both_channel_gradients_across_microbatches():
    from songyan_omni.aed_online import OnlineRisk

    class Decoder:
        layer_stack = []

        def batch_beam_search(self, memory, mask, **kwargs):
            # The short reference is missing from the noisy channel's beam.
            return [[{"yseq": torch.tensor([5] if level < .5 else [6])},
                     {"yseq": torch.tensor([6])}] for level in memory.flatten()]

    corpus = Recordings.__new__(Recordings)
    corpus.labels = [(0, 0, "csw", "我"), (1, 1, "csw", "我去开会")]
    logits = torch.nn.Parameter(torch.linspace(-.5, .5, 8))
    guide = SimpleNamespace(
        device="cpu", decoder=Decoder(),
        tokenizer=SimpleNamespace(tokenize=lambda text: (None, [5]*len(text)),
                                  detokenize=lambda ids: "".join("我" if i == 5 else "你" for i in ids)),
        encode=lambda waves: (torch.tensor(waves)[:, None, None], None, torch.ones(len(waves), 1)),
        predict_paths=lambda x, mask, ids, owners: logits*(x[owners]+ids.unsqueeze(-1)*.01),
    )

    def gradients(width, weight):
        logits.grad = None
        scores = corpus.score(guide, [0, 1, 0, 1], waves=[.1, .3, .6, .9], backward=True,
                              support_power=.34, microbatch=width, online=OnlineRisk(2, weight, True))
        return scores.detach(), logits.grad

    whole = gradients(0, .3)
    torch.testing.assert_close(gradients(2, .3), whole)
    assert whole[1][5] < gradients(2, 0.)[1][5]


@pytest.mark.parametrize("with_risk", [False, True, "contrast"])
def test_microbatch_preserves_token_weighting_and_per_utterance_risk(with_risk):
    corpus = Recordings.__new__(Recordings)
    corpus.pcm = [0.2, 0.3, 0.1]
    corpus.labels = [(i, i, "cmn", text) for i, text in enumerate(("一", "二三四五", "六七"))]
    weight = torch.nn.Parameter(torch.linspace(-.6, .6, 16))
    guide = SimpleNamespace(
        tokenizer=SimpleNamespace(tokenize=lambda text: (None, [6]*len(text))),
        device="cpu",
        encode=lambda x: (torch.tensor(x)[:, None, None], None, torch.ones(len(x), 1)),
        predict=lambda memory, mask, tokens: weight*(memory+tokens.unsqueeze(-1)*.01),
    )
    guide.predict_paths = lambda x, mask, t, ids: guide.predict(x[ids], mask[ids], t)
    alternatives = Alternatives.__new__(Alternatives)
    alternatives.spec = {"temperature": 1.15, "weight": 1.4, "beam_contrast": with_risk == "contrast"}
    alternatives.rows = {0: [([5], 1)], 2: [([5, 6], 1), ([5, 7, 6], 2)]}

    def step(width):
        weight.grad = None
        if with_risk:
            values = alternatives.backward(guide, corpus, range(3), width)
        else:
            values = corpus.score(guide, range(3), negatives=[.7, .9], microbatch=width, backward=True)
        return values, weight.grad

    whole = step(0)
    assert whole[1].abs().sum() > 0
    for width in (1, 2):
        torch.testing.assert_close(step(width), whole)
    if with_risk:
        # Replayed audio must be rescored at its actual amplitude, even
        # when the same recording ID occurs twice in the paired batch.
        def paired(audio):
            weight.grad = None
            values = alternatives.backward(guide, corpus, [0, 1, 0, 1], 2, waves=audio)
            return values, weight.grad

        clean = paired([.2, .3, .2, .3])
        distant = paired([.6, .7, .6, .7])
        both = paired([.2, .3, .6, .7])
        assert not torch.allclose(clean[1], distant[1])
        torch.testing.assert_close(both[1], (clean[1]+distant[1])/2)


def test_word_contrast_uses_both_channels_at_the_disagreement_and_never_the_held_split(tmp_path):
    corpus = Recordings.__new__(Recordings)
    corpus.labels = [(0, "dev", "csw", "选 bag"), (1, "a", "csw", "选 bug"), (2, "b", "cmn", "选")]
    corpus.train = np.array([1, 2])
    schedule = tmp_path/"train.json.gz"
    with gzip.open(schedule, "wt") as f:
        json.dump([[1]], f)
    path = tmp_path/"pairs.jsonl.gz"
    tok = SimpleNamespace(dict=SimpleNamespace(id2word=range(12)),
                          tokenize=lambda s: (None, [5, 6, 7] if "bug" in s else [5]))

    def read(pair):
        with gzip.open(path, "wt") as f:
            print(json.dumps(pair), file=f)
        return word_contrasts(path, corpus, schedule, tok)

    with pytest.raises(ValueError):
        read([0, "dev", 0, 5, 8])
    with pytest.raises(ValueError):
        read([1, "a", 2, 8, 7])
    contrasts = read([1, "a", 2, 7, 8])
    scores = torch.nn.Parameter(torch.zeros(4, 4, 12))
    guide = SimpleNamespace(device="cpu", tokenizer=tok,
                            encode=lambda waves: (list(waves), None, None),
                            predict=lambda rows, mask, tokens: scores[rows])

    def gradient(plan, width):
        scores.grad = None
        corpus.score(guide, [1, 2, 1, 2], waves=range(4), backward=True,
                     microbatch=width, contrasts=plan)
        return scores.grad

    extra = gradient(contrasts, 1) - gradient(None, 1)
    expected = torch.zeros_like(scores)
    expected[[0, 2], 2, 7] = -torch.sigmoid(torch.tensor(1.))/12
    expected[[0, 2], 2, 8] = -expected[0, 2, 7]
    torch.testing.assert_close(extra, expected)
    torch.testing.assert_close(gradient(contrasts, 4), gradient(contrasts, 1))


def test_clear_channel_preserves_supervision_for_noisy_words_across_microbatches():
    corpus = Recordings.__new__(Recordings)
    corpus.labels = [(0, 0, "csw", "选A"), (1, 1, "csw", "选B了")]
    tokenizer = SimpleNamespace(tokenize=lambda s: (None, [5, 6] if s == "选A" else [5, 7, 8]))
    raw = torch.zeros(4, 4, 9)
    # The first word is clear on one microphone. Neither supports the second.
    raw[0, 1, 6] = 9
    raw[1, 1, 7] = raw[3, 1, 7] = raw[2, 1, 6] = -12
    z = raw.requires_grad_()
    guide = SimpleNamespace(device="cpu", tokenizer=tokenizer, encode=lambda w: (list(w), None, None),
                            predict=lambda rows, mask, tokens: z[rows])

    def step(power, width, waves=range(4)):
        z.grad = None
        stats = corpus.score(guide, [0, 1, 0, 1], waves=waves, backward=True,
                             microbatch=width, support_power=power)
        return stats, z.grad

    plain, before = step(0., 4)
    stats, after = step(.4, 3)
    torch.testing.assert_close(plain, stats)
    assert after[2, 1, 6] < .99*before[2, 1, 6] < 0
    assert 0 > after[3, 1, 7] > .01*before[3, 1, 7]
    assert after[0, 3].count_nonzero() == 0
    torch.testing.assert_close(step(.4, 4, [2, 3, 0, 1])[1], after)


def test_language_switch_loss_requires_local_evidence_in_both_directions():
    vocab = ["<blank>", "<unk>", "<pad>", "<sos>", "<eos>", "选", "好", "▁bug", "▁bag", "▁"]
    contrast = SwitchContrast(SimpleNamespace(dict=SimpleNamespace(id2word=vocab)), "cpu")
    labels = torch.tensor([[5, 9, 7, 6, 4, -100]])

    def score(logits):
        ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return contrast(logits, labels, ce)

    neutral = torch.zeros(1, 6, len(vocab))
    english_everywhere = neutral.clone()
    english_everywhere[0, [0, 2, 3], 7:9] = 3.
    torch.testing.assert_close(score(english_everywhere), score(neutral))
    localized = neutral.clone()
    localized[0, 2, 7:9] = 3.
    assert score(localized) < score(neutral)
    specific = localized.clone()
    specific[0, 2, 7] += 1.
    assert score(specific) < score(localized)
    loss = score(neutral.requires_grad_())
    loss.backward()
    assert neutral.grad[0, 2, 7] < 0
    assert (neutral.grad[0, [0, 3], 7] > 0).all()
    assert neutral.grad[0, 4, 4] < 0
    assert not neutral.grad[0, 5].any()


def test_language_switch_loss_preserves_monolingual_and_silence_training():
    vocab = ["<blank>", "<unk>", "<pad>", "<sos>", "<eos>", "选", "好", "▁bug", "▁bag"]
    contrast = SwitchContrast(SimpleNamespace(dict=SimpleNamespace(id2word=vocab)), "cpu")
    labels = torch.tensor([[5, 6, 4], [7, 8, 4], [4, -100, -100]])
    logits = torch.randn(3, 3, len(vocab), requires_grad=True)
    ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    expected = torch.autograd.grad(ce.sum(), logits, retain_graph=True)[0]
    got = torch.autograd.grad(contrast(logits, labels, ce), logits)[0]
    torch.testing.assert_close(got, expected)


def test_onset_learning_rewards_a_filler_only_where_the_sound_is_present():
    labels = torch.tensor([0, 1, 0, 2])
    neutral = torch.zeros(4, 3)
    prefer_filler = neutral.clone()
    prefer_filler[:, 0] = 3.
    aligned = neutral.scatter(1, labels[:, None], 3.)
    assert onset_objective(aligned, labels) < onset_objective(neutral, labels)
    assert onset_objective(neutral, labels) < onset_objective(prefer_filler, labels)
    assert onset_objective(aligned, labels) < onset_objective(aligned[[1, 0, 2, 3]], labels)


def test_training_replays_the_same_suffix_with_and_without_its_first_word(tmp_path):
    import soundfile as sf

    parent = tmp_path/"speech"
    (parent/"real_shards").mkdir(parents=True)
    data = io.BytesIO()
    pcm = np.arange(32000, dtype=np.int16)
    sf.write(data, pcm, 16000, format="FLAC")
    (parent/"real_shards"/"train_0.tar").write_bytes(data.getvalue())
    text = "嗯你去哪里"
    row = dict(source="reading", id="one", tar="train_0.tar", member="one.flac", offset=0,
               size=len(data.getvalue()), duration=2., lang="cmn", text=text)
    with gzip.open(parent/"train.jsonl.gz", "wt") as f:
        print(json.dumps(row), file=f)
    selection = tmp_path/"index.json"
    selection.write_text(json.dumps({"speech":["train_0.tar"]}))
    panel = tmp_path/"paired.jsonl.gz"
    pair = [[[800, 24000], "reading\tone", "cmn", text], [[4800, 24000], "reading\tone", "cmn", text[1:]]]
    with gzip.open(panel, "wt") as f:
        print(json.dumps(pair), file=f)
    tokenizer = SimpleNamespace(tokenize=lambda s: (None, [ord(c) for c in s]))
    starts = SpeechStarts(panel, selection, tokenizer, 16)
    (positive, negative), labels = starts.batch(83, count=1)
    assert labels == [ord("嗯"), ord("你")]
    np.testing.assert_array_equal(positive, pcm[800:24000]/32768.)
    np.testing.assert_array_equal(negative, positive[4000:])


def test_acoustic_supervision_aligns_repeats_without_decoder_eos_or_padded_frames():
    recordings = Recordings.__new__(Recordings)
    recordings.pcm = [0, 1]
    recordings.labels = [(0, 0, "cmn", "看看"), (1, 1, "cmn", "书")]
    memory = torch.nn.Parameter(torch.linspace(-.4, .7, 2*3*8).reshape(2, 3, 8))
    guide = SimpleNamespace(
        device="cpu",
        tokenizer=SimpleNamespace(tokenize=lambda s: (None, [6 if ch == "看" else 7 for ch in s])),
        model=SimpleNamespace(ctc=SimpleNamespace(ctc_lo=torch.nn.Identity())),
        encode=lambda ids: (memory[ids], torch.tensor([3, 1])[ids], None),
        predict=lambda x, mask, tokens: x*0,
    )
    # Three frames for two identical characters allow exactly one CTC path.
    path = F.cross_entropy(memory[0], torch.tensor([6, 0, 6]), reduction="sum")
    path = path + F.cross_entropy(memory[1, :1], torch.tensor([7]), reduction="sum")
    expected, = torch.autograd.grad(.2*path/5, memory)
    for width in (1, 2):
        memory.grad = None
        recordings.score(guide, [0, 1], backward=True, ctc_weight=.2, microbatch=width)
        torch.testing.assert_close(memory.grad, expected)


def test_padded_duration_budget_fits_long_recordings_without_truncation():
    recordings = Recordings.__new__(Recordings)
    recordings.pcm = [np.full(n, i+1, dtype="f") for i, n in enumerate((4000, 9000, 9000, 40000))]
    recordings.labels = [(i, i, "cmn", "字"*(1+i)) for i in range(4)]
    weight = torch.nn.Parameter(torch.linspace(-1., 1., 12))

    def encode(waves):
        if len(waves) > 1 and len(waves)*max(map(len, waves)) > 16000:
            raise MemoryError("The padded batch does not fit")
        memory = torch.tensor([x.sum()/16000 for x in waves])[:, None, None]
        return memory, None, None

    guide = SimpleNamespace(device="cpu", encode=encode,
                            tokenizer=SimpleNamespace(tokenize=lambda s: (None, [6]*len(s))),
                            predict=lambda x, mask, tokens: x*weight + 0*tokens[..., None])

    def train(**kwargs):
        weight.grad = None
        stats = recordings.score(guide, range(4), backward=True, **kwargs)
        return stats, weight.grad

    torch.testing.assert_close(train(microbatch_seconds=1.), train(microbatch=1))


def test_switch_batches_limit_padded_audio_without_losing_late_recordings():
    from mine_packed_switches import recording_batches

    rows = [(None, {"duration": t}) for t in (1., 3., 3., 8., 12., 17., 19., 24.)]
    batches = list(recording_batches(rows, 3, 36.))
    assert [r for _, batch in batches for r in batch] == rows
    for start, part in batches:
        assert part == rows[start:start+len(part)]
        assert len(part) <= 3
        assert len(part)*max(r["duration"] for _, r in part) <= 36.


def test_switch_turns_exclude_neighbouring_subtitles_and_mistagged_speech(tmp_path):
    import io
    import soundfile as sf
    from mine_packed_switches import candidates

    folder = tmp_path/"voice"
    (folder/"real_shards").mkdir(parents=True)
    audio = io.BytesIO()
    sf.write(audio, np.zeros(16000), 16000, format="FLAC")
    data = audio.getvalue()
    (folder/"real_shards"/"train_001.tar").write_bytes(data)
    base = dict(tar="train_001.tar", member="clip.flac", offset=0, size=len(data), duration=1.,
                lang="cmn", text="今天 online 吗", source="yodas2_zh000_real_csw")
    rows = [dict(base, id="y2_csw:02:same:1"), dict(base, id="y2_csw:02:same:2"),
            dict(base, id="y2_csw:01:other:1"), dict(base, id="y2_csw:01:other:2"),
            dict(base, id="mistagged", source="fsicoli/common_voice_22_0:yue"),
            dict(base, id="ey_csw:ZH_my_video_W000004", source="emilia_yodas_real_csw"),
            dict(base, id="y31_csw:other_recording:81", source="yodas31_zh_real_csw"),
            dict(base, id="y2_csw:01:one_clip:2")]
    selection = tmp_path/"selection.json"
    selection.write_text(json.dumps({"voice": ["train_001.tar"]}))
    with gzip.open(folder/"train.jsonl.gz", "wt") as table:
        for row in rows:
            print(json.dumps(row), file=table)
    with gzip.open(tmp_path/"eligible.gz", "wt") as table:
        for row in rows[:3] + rows[4:]:
            print(json.dumps([row["source"], row["id"]]), file=table)
    with gzip.open(tmp_path/"reserve.gz", "wt") as table:
        print(json.dumps(["spoken", "voice", rows[0]]), file=table)
        for source, key in (("emilia_yodas_wild_zh", "ey_zh:ZH_my_video_W000002"),
                            ("yodas31_wild_zh", "y31_zh:other_recording:20"),
                            ("espnet/yodas2:zh000", "y2_04_one_clip_5000_6400")):
            print(json.dumps(["spoken", "voice", dict(source=source, id=key)]), file=table)
    selected = candidates(selection, tmp_path/"eligible.gz", tmp_path/"reserve.gz")
    assert [r["id"] for _, r in selected] == ["y2_csw:01:other:1"]


def test_supplement_excludes_all_crops_of_both_earlier_speech_sets(tmp_path):
    rows = [(length, [(None, {"source":"talk", "id":str(i)})], i, "cmn")
            for i in range(12) for length in (1., 3.)]
    available = {rows[i][2] for i in select_recordings(rows, 0, 123)}
    first, second = sorted(available)[:2]
    with gzip.open(tmp_path/"references.jsonl.gz", "wt") as stream:
        for entry in [[2*first, first, "cmn", "甲"], [1, f"talk\t{second}", "cmn", "乙"]]:
            stream.write(json.dumps(entry)+"\n")
    selected = select_recordings(rows, 0, 123, [tmp_path])
    assert {rows[i][2] for i in selected} == available - {first, second}
    assert len(selected) == len(available)-2


def test_english_emissions_keep_word_boundaries_after_standalone_conversion():
    # The opening label lacks the leading space of its mid-sentence form.
    symbols = [b" re", b"re", b"ad", b" ", b"again"]
    rows = np.array([0, 2, 1, 2, 3, 4, 4])
    offsets = np.array([0, 2, 4, 6, 7])
    words = expand_rows(offsets, rows, symbols)
    assert b"".join(words).lstrip() == b"read again"
    with pytest.raises(ValueError):
        expand_rows(offsets, rows, [b"wrong", *symbols[1:]])


def test_long_dialogue_events_do_not_create_switches_or_deletion_errors(tmp_path):
    path = tmp_path/"panel.json.gz"
    with gzip.open(path,"wt") as stream:
        json.dump([[1,720000,"開<FIL/>會<SPK/>**<NON/><NPS/>了","mixed","a"],
                   [2,800000,"發送<FIL/> email","mixed","b"]],stream)
    plain, switch = load_dialogue_references(path)
    assert tokenize_for_mer(plain[2],lang=plain[3]) == ["开","会","了"]
    assert compute_normalized_mer(plain[2],"开会了",lang=plain[3]) == 0.
    assert tokenize_for_mer(switch[2],lang=switch[3]) == ["发","送","email"]


def test_english_only_dialogue_is_not_a_language_switch():
    assert reference_group(["see","you","tomorrow"])=="English"
    assert reference_group(["明","天","见"])=="Mandarin"
    assert reference_group(["明","天","review"])=="mixed"
    assert reference_group(["2026"])=="other"


def test_raw_and_dictation_views_keep_meaningful_words_and_pair_by_clip_id(tmp_path):
    path = tmp_path/"outputs.json"
    panel = [(42,900,"有呃逆","cmn","one"), (3,800,"嗯好的","cmn","two")]
    path.write_text(json.dumps([[3,800,"嗯呃好的"],[42,900,"有呃逆"]]))
    targets = [tokenize_for_mer(r[2]) for r in panel]
    counts,_ = error_rates(targets,load_hypotheses(path,panel))
    assert counts.tolist() == [[0,0],[1,0]]
    path.write_text(json.dumps([[3,800,"嗯呃好的"],[42,801,"有呃逆"]]))
    with pytest.raises(ValueError,match="Unmatched"):
        load_hypotheses(path,panel)


def test_foreground_example_keeps_the_correct_speech_and_the_same_background():
    rng = np.random.default_rng(120)
    a, b, other = rng.uniform(-.2, .2, (3, 8000)).astype(np.float32)
    rows = {17: a, 19: b}
    scene = rng.uniform(-.3, .3, 90000).astype(np.float32)
    key, mix, background = foreground_pair([17, 19, 17, 19], [a, b, other, other], [scene], 120, 1)
    sources = np.stack([rows[key], background], axis=1)
    gains = np.linalg.lstsq(sources, mix, rcond=None)[0]
    assert np.all(gains > 0)
    np.testing.assert_allclose(sources @ gains, mix, atol=1.e-6)


def test_transit_detection_compares_matched_foreground_and_background(tmp_path):
    import soundfile as sf

    rng = np.random.default_rng(24)
    for scene in ("TBUS", "PSTATION", "PCAFETER"):
        sf.write(tmp_path/(scene+".wav"), rng.uniform(-.25, .25, 16_000*14), 16000)
    corpus = SimpleNamespace(pcm=[rng.uniform(-.2, .2, 8000)])
    (positive, speech), (negative, background) = transit_pairs(
        tmp_path, corpus, [0], [np.ones(1, np.float32)], 24)
    assert (speech, background) == (1, 0)
    assert positive.shape == negative.shape
    assert np.mean(positive**2) == pytest.approx(np.mean(negative**2), rel=.001)
    ratio = positive[abs(negative) > 1.e-5] / negative[abs(negative) > 1.e-5]
    matches = np.isclose(ratio, np.median(ratio), rtol=.001)
    assert 0 < (~matches).sum() <= 8000


def test_acoustic_scores_match_full_ctc_including_silence_and_repeated_words():
    frames = torch.tensor([5, 3])
    scores = torch.randn(2, 5, 37, generator=torch.Generator().manual_seed(7)).log_softmax(-1)
    targets = torch.tensor([[22, 22], [7, 0], [0, 0], [19, 23]])
    sizes = torch.tensor([2, 1, 0, 2])
    actual, silence = score_ctc(scores, frames, targets, sizes, 2)
    expected = -F.ctc_loss(scores.repeat_interleave(2, 0).transpose(0, 1), targets,
                           frames.repeat_interleave(2), sizes, reduction="none")
    torch.testing.assert_close(actual.flatten(), expected)
    torch.testing.assert_close(silence, torch.stack([scores[0, :, 0].sum(), scores[1, :3, 0].sum()]))


def test_reply_panel_reads_only_extracted_utterances(tmp_path):
    folder = tmp_path/"csd_replies"
    folder.mkdir()
    (folder/"sizes.json").write_text(json.dumps({"1640": 221000, "73": 34000, "5": 16000}))
    (folder/"short.json").write_text(json.dumps([[5, 16000], [73, 34000]]))
    assert recordings(tmp_path, "replies") == [
        (5, folder/"clip_00005.wav"), (73, folder/"clip_00073.wav")]


def test_commute_panel_preserves_nonconsecutive_recording_ids_and_lengths(tmp_path):
    panel = tmp_path/"dialogue"
    panel.mkdir()
    np.save(panel/"ids.npy",[21,4])
    np.save(panel/"sizes.npy",[3,2])
    np.array([1,2,3,4,5],dtype="<f4").tofile(panel/"road10.f32")
    items = recordings(tmp_path,"dialogue","road10")
    assert [(idx,waveform(x).tolist()) for idx,x in items] == [(21,[1,2,3]),(4,[4,5])]


def test_long_dictation_keeps_every_sample_and_separates_english_words():
    wave = np.ones(28*16000+137, dtype=np.float32)
    wave[9*16000:9*16000+1600] = 0
    parts = list(slices(wave, 10))
    assert 9*16000 < len(parts[0]) < 9*16000+1600
    assert all(len(part) <= 160000 for part in parts)
    np.testing.assert_array_equal(np.concatenate(parts), wave)
    assert join(["会议", "next", "week", "开始"]) == "会议next week开始"


@pytest.mark.parametrize("seconds", [6, 7, 8, 10, 35])
def test_reader_limits_each_cut_and_preserves_the_last_frame(seconds):
    rng = np.random.default_rng(713)
    limit = seconds * 16000
    for samples in (limit, limit + 1, 4 * limit - 1):
        pcm = rng.normal(size=samples).astype(np.float32)
        pieces = list(slices(pcm, seconds))
        assert all(16000 <= len(part) <= limit for part in pieces)
        np.testing.assert_array_equal(np.concatenate(pieces), pcm)


def test_language_switch_remains_visible_in_a_long_passage():
    import torch
    from train_script_evidence import contrary, frame_count, scripts

    assert scripts("<SPK/>我在 New York 听歌") == [1,1,2,2,1,1]
    assert frame_count(scripts("好好")) == 3
    pure = torch.tensor([[-8.,8.,-8.]]).repeat(100,1)
    mixed = pure.clone()
    mixed[50] = torch.tensor([-8.,-8.,8.])
    x = torch.stack([pure,mixed,mixed])
    against = contrary(x,torch.tensor([100,100,50]))
    assert against[0,0]<.01 and against[1,0]>.99
    torch.testing.assert_close(against[0],against[2])


def test_dictation_label_preserves_partial_utf8_until_the_next_piece():
    labels = [b"meet", b" ", "明".encode()[:2], "明".encode()[2:], "天".encode()]
    offsets = np.array([0]*33 + [2, 3, 5])
    ids = np.arange(len(labels))
    words = emissions(offsets, ids, labels)
    assert b"".join(words[32:]).decode() == "meet 明天"
    with pytest.raises(ValueError):
        emissions(offsets, np.array([0, 1, 2, 0, 1]), labels)


def test_refitting_standalone_dictation_replaces_the_old_update(tmp_path):
    import struct
    from export_long_mandarin_update import export
    from songyan_omni.mandarin import reader_precision
    from songyan_omni.tokenizer import BYTE_OFFSET

    base = tmp_path/"voice.sydr"
    header = bytearray(192)
    struct.pack_into("<4s6I",header,0,b"SYDR",2,33000,128,1,1,1)
    struct.pack_into("<Q",header,64,len(header))
    struct.pack_into("<I",header,88,4)
    struct.pack_into("<I",header,128,32768)
    base.write_bytes(header)
    spec = dict(reader=tmp_path.name, rank=1, decoder_layers=1, emissions=32768-BYTE_OFFSET,
                encoder_lora_active=False, encoder_window_mode="noncausal_104", speech_text_ffn_dim=0,
                qat="activations", quantization=reader_precision(8,4))
    weights = {f"updates.{i}.{k}":torch.ones(shape)
               for i in (0,1) for k,shape in (("a",(1,128)),("b",(128,1)))}
    ckpt = tmp_path/"step.pt"
    first, second, direct = (tmp_path/name for name in ("first","second","direct"))
    torch.save(dict(spec=spec,model=weights,step=20),ckpt)
    export(base,tmp_path,ckpt,first)
    weights["updates.1.b"].mul_(.5)
    torch.save(dict(spec=spec,model=weights,step=40),ckpt)
    export(first,tmp_path,ckpt,second)
    export(base,tmp_path,ckpt,direct)
    assert first.read_bytes() != second.read_bytes() == direct.read_bytes()
    spec["quantization"] = reader_precision(8,8)
    torch.save(dict(spec=spec,model=weights,step=60),ckpt)
    with pytest.raises(ValueError):
        export(first,tmp_path,ckpt,second)


def test_sequence_training_counts_each_distinct_error_once():
    table = ["明天", "开会", "Meeting", "meeting", "<sil>", "后天"]
    tokenizer = SimpleNamespace(detokenize=lambda ids: "".join(table[i] for i in ids))
    found = alternatives(tokenizer, "明天 Meeting", "csw",
                         [[0, 2], [0, 3, 4], [5, 2], [5, 3], [0, 1], []])
    assert found == [([5, 2], 1), ([0, 1], 2), ([], 3)]
    rate = alternatives(tokenizer, "明天 Meeting", "csw", [[5, 2], [0, 1], []], normalize=True)
    assert rate == [([5, 2], 1/3), ([0, 1], 2/3), ([], 1.)]


def test_sequence_training_rejects_a_held_recording_even_if_its_key_matches(tmp_path):
    cfg = dict(encoder="norm/step.pt", calibration="cal.pt", activation8=True,
               train="train", extension=None)
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    with gzip.open(tmp_path/"train_000000.jsonl.gz", "wt") as out:
        for i in [1, 0]:
            out.write(json.dumps([i, f"recording{i}", [[[3], 1]]])+"\n")
    args = SimpleNamespace(risk=tmp_path, from_encoder=tmp_path/cfg["encoder"],
                           calibration=tmp_path/"cal.pt", activation=True, train=tmp_path/"train",
                           extension=None, risk_weight=1., temperature=1.25, preflight=False)
    corpus = SimpleNamespace(train=[1], labels=[(0, "recording0"), (1, "recording1")])
    with pytest.raises(ValueError, match="Incorrect training recording"):
        Alternatives(args, corpus)


def test_held_read_speech_excludes_prompts_repeated_by_another_speaker():
    records = [(0, "one", "csw", "今天 Meeting。"), (1, "two", "cmn", "明天见"),
               (2, "three", "csw", "今天 meeting")]
    assert unseen_transcripts(records, 2).tolist() == [1]


def test_car_background_skips_overlaps_and_never_uses_unlabelled_edges():
    from prepare_paired_car_training import between_turns

    events = [(100000, 143000, 0, "一句话"), (110000, 120000, 1, "插话"),
              (215000, 225000, 0, "[noise]"), (264999, 271000, 1, "继续")]
    assert list(between_turns(events)) == [147000, 179000]


def test_paired_training_preserves_both_microphones_at_turn_boundaries(tmp_path):
    import soundfile as sf

    data = np.arange(340, dtype=np.int16).reshape(170, 2)
    sf.write(tmp_path/"paired.flac", data, 16000)
    np.save(tmp_path/"sizes.npy", [101, 69])
    with gzip.open(tmp_path/"references.jsonl.gz", "wt") as f:
        for i, text in enumerate(["第一句", "下一句"]):
            f.write(json.dumps([i, str(i), "cmn", text])+"\n")
    meta = dict(split="train", channels=["headset", "DX01C01"], records=2)
    (tmp_path/"training.json").write_text(json.dumps(meta))
    rows, pairs = microphone_pairs(tmp_path)
    assert rows[1][3] == "下一句"
    np.testing.assert_array_equal(pairs[1].read()*32768, data[101:])
    np.testing.assert_array_equal(pairs[0].read()*32768, data[:101])
    np.save(tmp_path/"sizes.npy", [101, 68])
    with pytest.raises(ValueError, match="boundaries"):
        microphone_pairs(tmp_path)


def test_car_scores_pair_near_and_far_by_utterance_after_exclusions(tmp_path, capsys):
    panels = [[32000, "启动导航", "cmn", "02", 0, 0, 0],
              [16000, "停车", "cmn", "02", 0, 12000, 0],
              [16000, "保留", "cmn", "03", 0, 0, 32000]]
    with gzip.open(tmp_path/"labels.json.gz", "wt") as f:
        json.dump(panels, f)
    np.save(tmp_path/"keep.npy", [True, True, False])
    for name in ("A", "B"):
        for channel in ("original", "close"):
            words = ["停车", "启动导航"] if name == "B" or channel == "close" else ["", "启动导航"]
            np.savez(tmp_path/f"{name}_{channel}_00000.npz", ids=[1, 0], sizes=[16000, 32000], words=words)
    score_car(tmp_path, tmp_path/"labels.json.gz", tmp_path/"keep.npy", ["A", "B"])
    scores = {(r["group"], r["channel"]): r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert scores["all", "far"]["mer"] == [50., 0.]
    assert scores["all", "far"]["token_mer"] == [33.333, 0.]
    assert scores["all", "far"]["first_minus_others_95"] == [[50., 50.]]
    assert scores["all", "far"]["token_first_minus_others_95"] == [[33.333, 33.333]]
    assert scores["all", "near"]["mer"] == [0., 0.]
    assert scores["overlap", "far"]["blank"] == [1, 0]
    assert scores["alone", "far"]["mer"] == [0., 0.]


def test_car_sessions_with_the_same_number_in_different_splits_resample_separately():
    from score_car_speech import combine_panels

    def panel(speech):
        row = [16000, "导航", "cmn", "001", 0, 0, 0]
        return [row], {(name, mic): [speech if name=="A" else "导航"]
                       for name in ("A", "B") for mic in ("original", "close")}

    far = next(combine_panels([panel("导航"), panel("")], ["A", "B"]))
    assert far["sessions"] == 2 and far["mer"] == [50., 0.]
    assert far["first_minus_others_95"] == [[0., 100.]]


def test_cached_speech_targets_start_at_sos_and_exclude_padded_eos():
    prefix, target = beam_inputs([torch.tensor([31, 32, END]),torch.tensor([11, END])])
    assert prefix.tolist() == [[START, 31, 32], [START, 11, PAD]]
    assert target.tolist() == [[31, 32, END], [11, END, -100]]


def test_cached_fp16_recording_feeds_a_bfloat16_speech_decoder():
    head = torch.nn.Linear(4,64,dtype=torch.bfloat16)
    guide = SimpleNamespace(decoder=SimpleNamespace(tgt_word_emb=head),
                            predict=lambda x,mask,tokens: head(x))
    data = SimpleNamespace(device="cpu", lengths=np.array([2]), starts=np.array([0]),
                           frames=torch.ones(2,4,dtype=torch.float16),
                           labels=[torch.tensor([3,END])])
    loss,_,n = CachedSpeech.loss(data,guide,np.array([0]))
    assert n==2 and torch.isfinite(loss)
    loss.backward()
    assert head.weight.grad.abs().sum()>0


def test_long_recordings_hold_out_two_sources_even_when_the_model_is_wrong():
    labels = [(i, name, "cmn", text) for i, (name, text) in enumerate([
        ("held", "欢迎回来"), ("brief", "换个地方"), ("articleSpeech:0", "天气如何"),
        ("uncutDialogue:0", "明天再见"), ("wildPassage:0", "一起去玩"),
        ("wildPassage:1", "你好世界")])]
    quality = np.zeros((6,2))
    quality[[2,3,5]] = [3.5,.8]
    split = split_sources(labels,1,2,quality)
    assert [x.tolist() for x in split] == [[1], [4], [0], [2,3]]


def test_speech_projection_starts_unchanged_and_can_learn_without_moving_base_weights():
    base = torch.nn.Linear(7,3).requires_grad_(False)
    x = torch.randn((2,9,7))
    before = base(x)
    adapter = ProjectionResidual(base,2)
    handle = base.register_forward_hook(adapter.apply_update)
    torch.testing.assert_close(base(x),before)
    optimizer = torch.optim.SGD(adapter.parameters(),lr=.02)
    loss = base(x).square().mean()
    loss.backward()
    optimizer.step()
    assert base(x).square().mean() < loss.detach()
    handle.remove()
    torch.testing.assert_close(base(x),before)


def test_english_specialist_holds_out_whole_readers_and_their_prompts():
    labels = [(0, "replay", "en", "start again"), (1, "other", "csw", "等一秒")]
    for reader in ["A","B","C"]:
        for word in ["start again", f"story {reader}"]:
            i = len(labels)
            labels.append((i, f"approvedBooks:{reader}:{i}", "en", word))
    a,b,c,d = split_books(labels,0,2,np.array([20,600]*4),111)
    assert len(c)==len(d)==1 and len(a)==0 and len(b)==2
    held = {labels[i][1].split(":")[1] for i in [*c,*d]}
    assert len(held)==1
    assert all(labels[i][1].split(":")[1] not in held for i in b)


def test_short_voice_activity_ignores_the_other_recordings_padding():
    memory = torch.tensor([[[3.,1.],[5.,-3.],[900.,100.]],[[9.,-8.],[4.,5.],[7.,8.]]])
    result = statistics(memory,torch.tensor([2,1]))
    torch.testing.assert_close(result[0],torch.tensor([4.,-1.,1.,2.,2.,4.]))
    torch.testing.assert_close(result[1],torch.tensor([9.,-8.,0.,0.,0.,0.]))


def test_language_gate_keeps_mixed_regional_and_ambiguous_speech_on_primary_decoder():
    assert speech_class("cmn", "开 Zoom 会议") == OTHER
    assert speech_class("yue", "等阵先") == OTHER
    assert speech_class("en", "come back") == ENGLISH
    assert speech_class("cmn", "等一等") == MANDARIN
    scores = torch.tensor([[-2.,1.], [2.,-3.], [-2.,-2.], [0.,2.], [2.,1.]])
    assert choose(scores, torch.zeros(2)).tolist() == [MANDARIN, ENGLISH, OTHER, OTHER, OTHER]


def test_mixed_speech_retains_both_utterances_and_ignores_gaps_after_the_end():
    frames = torch.tensor([[[1.],[2.],[3.]], [[4.],[99.],[99.]]])
    classes = gate_targets(torch.tensor([MANDARIN, ENGLISH]))
    x,n,targets = pair_recordings(frames, torch.tensor([3,1]), classes)
    assert x[:,:4,0].tolist() == [[1.,2.,3.,4.], [4.,1.,2.,3.]]
    assert n.tolist() == [4,4] and targets.all()
    x = x.expand(-1,-1,1280)
    for family in (False,True):
        model = LanguageGate(family=family)
        torch.testing.assert_close(model(x,n), model(x[:,:4],n))


def test_long_mandarin_accepts_a_single_name_but_keeps_longer_switches_on_primary():
    assert language_family("regional_cmn")==OTHER and language_family("yue")==OTHER
    han = "讨论明天上午的会议"*6
    eng = "a train for the airport tomorrow morning"
    assert script_evidence(han+"<sil>")==MANDARIN
    assert script_evidence(eng)==ENGLISH
    assert script_evidence(han+"USB")==MANDARIN and script_evidence(eng+"吧")==OTHER
    assert script_evidence(han+"USB port")==OTHER
    assert script_evidence("<blank>嗯")==OTHER


def test_speech_diagnostics_keep_word_boundaries_and_ignore_control_tokens():
    class Vocabulary:
        SPM_SPACE = "▁"
        dict = ["<blank>", "汉", "▁Open", "AI", "<sil>", "▁app"]
    assert reading_evidence(Vocabulary, [1]*32+[2,4,3]) == (MANDARIN,32,1,"openai")
    assert reading_evidence(Vocabulary, [1]*32+[2,3,5]) == (OTHER,32,2,"")


def test_speech_routing_uses_one_loanword_without_treating_a_switch_as_narration():
    assert dictation_target("csw","能把 WiFi 密码发我吗") == MANDARIN
    assert dictation_target("csw","前面有个 coffee shop") == OTHER
    assert dictation_target("cmn","嗯等我想一想") == OTHER
    assert dictation_target("regional_cmn","你等一下") == OTHER
    assert dictation_target("en","wait for me") == ENGLISH


def test_speech_selector_excludes_repeated_book_prompts_and_reserved_sources():
    rows = [(i,f"approvedBooks:{i//2}:{i}","en",f"Chapter {i}") for i in range(40)]
    rows.extend((i+40,f"other:{i}","en",f"CHAPTER {i}.") for i in range(40))
    rows += [(80,"uncutDialogue:0","csw","在 office 等我"),(81,"articleSpeech:0","cmn","周末下雨")]
    train,cal,held = partition_audio(rows,31885)
    assert {80,81} <= set(held)
    kept = set(train) | set(cal)
    assert not set(train) & set(cal)
    for i in held:
        if i<40:
            assert (i^1) in held
            assert i+40 not in kept
