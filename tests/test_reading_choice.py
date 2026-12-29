import torch

from songyan_omni.reading_choice import Alphabet, ReadingChoice


def inventory():
    return Alphabet([1, 2, 3, 4, 5], [6, 7, 8, 7, 6], ["晴", "天", "在", "添", "清"])


def test_unsupported_characters_split_context_without_shifting_spelling_offsets():
    assert list(inventory().runs("晴天 VPN 在！天添")) == [(0, [1, 2]), (7, [3]), (9, [2, 4])]


def test_same_sound_cannot_reveal_the_observed_character_to_its_own_ranking():
    torch.manual_seed(37)
    model = ReadingChoice(torch.randn(9, 32), inventory(), width=64, depth=2).eval()
    text = torch.tensor([[1, 2, 3], [1, 4, 3]])
    scores = model(text, text)
    torch.testing.assert_close(scores[0, 1], scores[1, 1])
    assert not torch.allclose(scores[0, 0], scores[1, 0])
    masked = model(text, torch.zeros_like(text))
    torch.testing.assert_close(masked[0], masked[1])


def test_scores_match_on_the_same_recording_alone_or_in_a_longer_batch():
    model = ReadingChoice(torch.randn(9, 32), inventory(), width=64, depth=1)
    text = torch.tensor([[1, 2, 3, 0, 0], [2, 4, 3, 5, 2]])
    alone = text[:1, :3]
    a, b = model(alone, alone), model(text, text)
    torch.testing.assert_close(a[0], b[0, :3])
    loss = torch.nn.functional.cross_entropy(b.flatten(0, 1), model.index[text].flatten(), reduction="none")
    loss[text.flatten().ne(0)].mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_acoustic_runs_keep_repetitions_across_blanks_and_trim_leading_spaces():
    from audit_reading_fusion import spellings

    text, choices = spellings(["", " ", "在", "再", "看"],
                             [[1, 0], [2, 4], [2, 3], [0, 2], [2, 4], [1, 2]],
                             [[0, -1], [-2, -4], [0, -3], [0, -1], [0, -5], [0, -3]])
    assert text == "在在"
    assert choices == [{"再": 3}, {"看": 5}]


def test_reading_fusion_respects_acoustic_cost_and_margin():
    from audit_reading_fusion import choose

    candidates = [(0, [("再", 1., 2.)]), (1, [("见", 1., 3.), ("建", 4., 4.)])]
    assert choose("在件", candidates, 1., 1.) == "在见"
    assert choose("在件", candidates, 0., 0.) == "在件"


def test_keyboard_reranking_stays_inside_proposals_with_identical_readings():
    from audit_keyboard_readings import alternatives, select

    row = {"all": "清天", "proposals": [{"text": t} for t in ("清天", "晴天", "清在", "晴天在", "未知")]}
    assert [word for word, _ in alternatives(row, inventory())] == ["清天", "晴天"]
    options = [("清天", -4., -3.), ("晴天", -1., -5.)]
    assert select("清天", options, 1., 2.) == "晴天"
    assert select("清天", options, 0., 1.) == "清天"
    assert select("清天", options, 1., 3.) == "清天"
    assert select("清天", [], 0., 0.) == "清天"


def test_acoustic_calibration_only_sees_eligible_training_recordings(tmp_path):
    import json
    from audit_reading_fusion import training_recordings

    real = dict(lang="cmn", is_csw=False, is_synth=False, source="yodas31_wild_zh",
                group="cmn", duration=22., text="等下出门先去买两桶水")
    clips = [real, dict(real, val_bucket="held"), dict(real, turn=[0, 500]),
             dict(real, is_csw=True), dict(real, is_synth=True),
             dict(real, source="wikimedia/wikipedia:zh:kokoro", group="narrated_cmn", is_synth=True)]
    (tmp_path/"train.jsonl").write_text("".join(json.dumps(row)+"\n" for row in clips))
    selected = training_recordings(tmp_path, 20)
    assert {group for _, group in selected} == {"natural", "read"}
    assert len(selected) == 2



def test_spoken_training_pairs_preserve_offsets_and_ignore_missing_words():
    from calibrate_reading_fusion import labeled_slots

    assert labeled_slots("早上，大家在见。", "早上大家再见！")[5] == "再"
    assert 2 not in labeled_slots("大家嗯再见", "大家再见")
    assert not labeled_slots("今天可以出门了", "电话在楼下响起来")


def test_acoustic_calibration_skips_other_errors_and_never_fits_held_text():
    import pytest
    from calibrate_reading_fusion import fit, select

    rows = [("train_natural", "cmn", "时", truth) for truth in ("时", "是", "事", "是", "时")]
    choices = [[(0, "是", [cost])] for cost in (9., 1., 1., 1., 9.)]
    rule = fit(rows, choices)
    assert select("时", choices[0], rule) == "时"
    assert select("时", choices[1], rule) == "是"
    with pytest.raises(ValueError):
        fit([("held", "cmn", "时", "是")], choices[:1])


def test_context_phrase_can_recover_a_name_missing_from_frame_candidates():
    from calibrate_phrase_spellings import collect, options
    from calibrate_reading_fusion import select

    heard = "开会 Zoom 后去松燕公园"
    table = str.maketrans({"燕":"烟"})
    counts = {"松烟公园":{"松烟公园":6}}
    candidates = options(heard, [{} for _ in heard], collect(heard,table,counts,{}), False)
    assert [(p,c) for p,c,_ in candidates] == [(heard.index("燕"),"烟")]
    positive = dict(bias=1.,weights=[0.]*len(candidates[0][2]))
    assert select(heard,candidates,positive) == "开会 Zoom 后去松烟公园"


def test_phrases_need_written_context_and_cannot_bridge_other_languages():
    from calibrate_phrase_spellings import collect, options

    table = str.maketrans({"燕":"烟","首":"手","松":"送","工":"公"})
    bank = {"送烟公园":{"松烟公园":7},"送烟手":{"松烟手":5}}
    for heard in ["送燕手","送燕 APP 公园"]:
        assert not options(heard,[],collect(heard,table,bank,{}), False)



def test_mapped_phrases_follow_audio_duration_and_protect_language_switches(tmp_path):
    import gzip
    import json
    import os
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    from eval_mobile_runtime import Session
    from export_phrase_index import build

    if not all(os.getenv(k) for k in ("SONGYAN_MOBILE_LIB", "SONGYAN_MOBILE_KEYBOARD")):
        pytest.skip("Set SONGYAN_MOBILE_LIB and SONGYAN_MOBILE_KEYBOARD for the mobile integration test")
    (tmp_path/"phones.json").write_text(json.dumps({"烟":"延", "燕":"延", "筷":"快", "块":"快"}))
    with gzip.open(tmp_path/"index.tsv.gz","wt") as f:
        f.write("松延公园\t松烟公园\t2\n")
    with gzip.open(tmp_path/"train-0.jsonl.gz","wt") as f:
        for i in range(3):
            print(json.dumps([i, "用一双筷子"]),file=f)
        print(json.dumps([4,"石块堆"]),file=f)
    # Both public names and independently repeated contexts are strong in this tiny model.
    rule = [0.]*29
    rule[0],rule[5] = 1.,1.
    (tmp_path/"rules.json").write_text(json.dumps({"text":{"weights":rule,"bias":-1.5},
                                                   "peaks":{"weights":[0.]*33,"bias":-1.}}))
    packed = tmp_path/"table.sypi"
    build(SimpleNamespace(rules=tmp_path/"rules.json",names=tmp_path,articles=tmp_path,min_count=3,out=packed))
    session=Session(Path(os.environ["SONGYAN_MOBILE_LIB"]),Path(os.environ["SONGYAN_MOBILE_KEYBOARD"]))
    try:
        session.attach_phrase_index(packed)
        raw="今天下午约好一起去松燕公园散步然后回家吃饭用一双块子路边还有石快堆"
        corrected=raw.replace("松燕公园","松烟公园").replace("一双块子","一双筷子")
        assert session.review_transcript(raw,16000*15)==corrected
        assert session.review_transcript(raw,16000*15-1)==raw
        assert session.review_transcript("松燕公园",16000*20)=="松燕公园"
        assert session.review_transcript(raw+" Zoom",16000*20)==raw+" Zoom"
        assert session.review_transcript(raw+"🎙️",16000*20)==corrected+"🎙️"
        session.attach_phrase_index(None)
        with pytest.raises(RuntimeError):
            session.review_transcript(raw,16000*15)
    finally:
        session.close()



def test_spelling_scores_hide_the_current_character_and_use_both_neighbours():
    from songyan_omni.reading_choice import SpellingContext

    torch.manual_seed(2702)
    model = SpellingContext(torch.randn(12, 64), torch.arange(2, 11), width=64, depth=2).eval()
    words = torch.tensor([[2, 4, 7, 0], [2, 6, 7, 0], [2, 0, 7, 0], [1, 4, 7, 0], [2, 4, 5, 0]])
    lengths = torch.full((len(words),), 3)
    scores = model(words, lengths)
    torch.testing.assert_close(scores[:3, 1], scores[0, 1].expand(3, -1))
    assert not torch.allclose(scores[0, 1], scores[3, 1])
    assert not torch.allclose(scores[0, 1], scores[4, 1])
    alone = model(words[:1, :3], lengths[:1])
    torch.testing.assert_close(scores[:1, :3], alone)
    options = torch.randint(1, 10, (*words.shape, 3))
    restricted = model(words, lengths, choices=options)
    torch.testing.assert_close(restricted, scores.gather(-1, options))
    torch.nn.functional.cross_entropy(scores.flatten(0, 1), words.flatten(), ignore_index=0).backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
