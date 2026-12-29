"""Offline correction must preserve published token IDs and untouched spans."""

from audit_spelling_context import encode, restore, wordpieces
from eval_name_inventory import choose, search


def test_oracle_cannot_join_incompatible_words_in_the_same_block():
    from score_speech_choices import least_edits

    assert least_edits("今天回家", [["昨天", "今夜"], ["回", "来"], ["家"]]) == 1
    assert least_edits("今天回家", [["我", ""], ["今天"], ["回", "来"], ["家"]]) == 0


def test_diagnostic_separates_pruning_and_selection():
    from score_speech_choices import metrics, summarize
    import numpy as np

    rows = []
    for selected in (0, 1):
        observation = {"text": "进站", "draft": "进站", "edits": [],
                       "beam": [[("进站", 1, 0.), ("近战", selected, -2.5)]]}
        rows.append(metrics(observation, "近战"))
    result = summarize(np.asarray(rows))
    assert result["wrong"] == 2
    assert result["exact_reachable"] == 1
    assert result["exact_before_pruning"] == 2


def test_published_line_separator_is_a_wordpiece(tmp_path):
    path = tmp_path/"vocab.txt"
    path.write_text("[UNK]\n\u2028\n我\n\u2029\n们\n", encoding="utf-8")
    vocabulary = {w:i for i,w in enumerate(wordpieces(path))}
    assert list(encode("我们", vocabulary, {})) == [(0,2,None),(1,4,None)]


def test_edit_location_survives_an_english_word():
    text = "check 一下合肥"
    tokens = list(encode(text, {"[UNK]":0, "check":1}, {"合":"he"}))
    pos = next(i for i,_,sound in tokens if sound=="he")
    assert restore(text, [(pos,"河",4.5)], 5.) == text
    assert restore(text, [(pos,"河",4.5)], 4.) == "check 一下河肥"


def test_ambiguous_and_overlapping_known_names_are_left_alone():
    text = "甲乙丙丁"
    phones = str.maketrans(dict.fromkeys(text+"戊己", "a"))
    tied = search(text, phones, {"aaaa":{"甲乙丙戊":2,"甲乙丙己":2}})
    guarded = search(text, phones, {"aaa":{"乙丙丁":1},"aaaa":{"甲乙丙戊":2}})
    for choices in (tied, guarded):
        assert choose(text,choices,4,1,1) == text


def test_align_acoustic_options_after_a_different_english_prefix():
    from eval_acoustic_spelling import overlay

    original = "go一下合肥"
    options = [{} for _ in original]
    options[-2] = {"河": 2.}
    result = overlay(original, options, "check 一下合肥")
    assert result[-2] == {"河": 2.}
    assert all(not entry for entry in result[:-2])
    assert not any(overlay(original, options, "go一下河肥"))


def test_spoken_labels_cannot_add_words_to_the_acoustic_candidates():
    import numpy as np
    from songyan_omni.spoken_spelling import SpellingFrame
    from train_spoken_spelling import label

    # Acoustic candidates only allow a change at the second position.
    item = SpellingFrame(np.array([1,2,3,4,5,6,7,8,9,10]), np.array([2,7]),
                         np.array([[3,11],[8,12]]), np.zeros((2,2)), np.zeros((2,2)))
    assert label(item,"天气晴朗今天出门","天汽晴朗今天初门",{"汽":11,"初":13})
    assert item.targets.tolist()==[1,-100]


def test_oral_mandarin_uses_context_even_if_the_conversation_expert_is_active():
    from eval_acoustic_spelling import eligible

    utterance = "不要把我的手机放在桌上"
    assert eligible(utterance,[1.,0.,0.,0.])
    assert not eligible(utterance,[.05,0.,.01,.94])
    assert not eligible("手机",[0.,1.,0.,0.])

