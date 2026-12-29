"""Punctuation quality on native dictation transcripts."""

from eval_editor_punctuation import counts, summary, unmark


def test_remove_marks_keeps_numbers_identifiers_and_word_boundaries():
    assert unmark("版本 1.2.3，下载 1,024 MB。") == "版本 1.2.3下载 1,024 MB"
    assert unmark("Use a.b@example.com?Yes,please!") == "Use a.b@example.com Yes please"


def test_comma_replaced_by_period_is_not_a_new_phrase_break():
    report = summary(counts("好，马上发给你。", "好。马上发给你。", "cmn"))
    assert report["wrong_internal_stops"] == 1
    assert report["unmarked_internal_stops"] == 0
    assert report["stop"]["hits"] == 1


def test_substitution_and_omitted_word_preserve_matching_boundaries():
    report = summary(counts("Can I go? Yes, you can.", "Can I leave? Yes, can.", "en"))
    assert report["question"]["hits"] == 1
    assert report["all_marks"]["f1"] == 100


def test_spurious_period_inside_a_phrase():
    report = summary(counts("Can you help me?", "Can you. Help me?", "en"))
    assert report["wrong_internal_stops"] == report["unmarked_internal_stops"] == 1
    assert report["question"]["hits"] == 1
