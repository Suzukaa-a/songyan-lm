"""Keep the language change inside a single speaker's transcribed turn."""
from mine_dialogue_turns import candidate_spans, parse_dialogue


def selected(text):
    tokens, turns, edges = parse_dialogue(text)
    cuts = {i: (i * 6200, .01) for i in range(len(tokens) + 1)}
    return [(group, tokens[a:b]) for group, a, b in candidate_spans(tokens, turns, edges, cuts)]


def test_replies_in_different_languages_are_not_intra_speaker_switches():
    clips = selected("<Speaker1>: 现在可以出发了。 <Speaker2>: Just a minute please.")
    assert clips == [("en", ["just", "a", "minute", "please"])]


def test_speaker_labels_and_neighboring_reply_stay_out_of_mixed_turn():
    clips = selected("<Speaker1>: 好的。<Speaker2>: Send me the 地址。 <Speaker1>: 好。")
    assert clips == [("csw", ["send", "me", "the", "地", "址"])]


def test_discourse_particle_alone_is_not_the_english_target():
    assert not selected("<Speaker1>: 你还好吧 [lah]。")
    assert not selected("<Speaker1>: 你还好吧。 <Speaker2>: Hi வணக்கம்.")

def test_quiet_dips_inside_phrases_do_not_end_a_transcript():
    from pack_dialogue_training import complete_phrase

    speech = "<Speaker1>: Then 我就问他，他是一个 Malay girl。<Speaker2>: My hobby 还是追星。"
    assert not complete_phrase(speech, "他是一个 malay")
    assert not complete_phrase(speech, "my hobby 还是追")
    assert complete_phrase(speech, "my hobby 还是追星")
    assert complete_phrase(speech, "then 我就问他")
    assert not complete_phrase(speech, "他是一个 Malay girl my hobby 还是追星")


def test_candidate_keeps_original_words_and_uses_original_positions():
    from prepare_verbatim_speech import candidate
    ref = ["我", "们", "在", "看", "computer", "里", "面", "的", "资", "料",
           "我", "觉", "得", "很", "有", "意", "思"]
    alt, changes = candidate(ref, dict(edits=2, dropped=0, added=[[2, ["嗯"]], [14, ["有"]]]))
    assert alt == "我们嗯在看 computer 里面的资料我觉得很有有意思"
    assert [k for _, _, k in changes] == ["hesitation", "repeat"]
    assert len(ref) == 17


def test_candidate_cannot_replace_words_add_facts_or_duplicate_negation():
    from prepare_verbatim_speech import candidate
    ref = ["我", "不", "想", "改", "wifi", "密", "码"]
    for place, tokens in [(0, ["啊"]), (7, ["嗯"]), (1, ["不"]), (2, ["去"]), (3, ["三"]), (4, ["wifi"])]:
        assert candidate(ref, dict(edits=1, dropped=0, added=[[place, tokens]])) is None
    assert candidate(ref, dict(edits=1, dropped=1, added=[[3, ["嗯"]]])) is None


def test_decoder_agreement_preserves_multi_character_order_and_requires_anchors():
    from audit_verbatim_training import inspect
    _, places = inspect("用 tablet 打字", "用那个 tablet 打字", "用那个 tablet 打字")
    assert places == [[1, ["那", "个"]]]
    _, mismatch = inspect("用 tablet 打字", "用那个 tablet 打字", "用这个 tablet 打字")
    assert not mismatch
    _, no_anchor = inspect("用 tablet 打字", "用那个 laptop 打字", "用那个 laptop 打字")
    assert not no_anchor



def test_spontaneous_subsets_distinguish_inter_speaker_changes_and_overlaps():
    from songyan_omni.eval_isolator import EvalIsolator
    from validate_spontaneous_switches import exposure_groups
    heard = EvalIsolator()
    heard.add_sample("a longer expression")
    def check(answer):
        words, turns, _ = parse_dialogue(answer)
        return exposure_groups(" ".join(words), words, turns, heard, ["alongerexpression"])
    assert check("<Speaker1>: 吃饭了吗 <Speaker2>: yes I have") == (False, False, True, True)
    assert check("<Speaker1>: 今天吃饭 I am hungry") == (True, True, True, True)
    assert check("<Speaker1>: 我会说 a longer expression now") == (True, True, False, False)
    assert check("<Speaker1>: 我会说 this longer expression tonight") == (True, True, True, False)


def test_paired_scores_omit_outliers_on_both_sides_only_for_sensitivity():
    import numpy as np
    from validate_spontaneous_switches import paired_metrics
    first = np.array([[10, 2, 0, 2, 1], [20, 4, 0, 1, 1], [10, 25, 1, 2, 1]])
    second = np.array([[10, 3, 0, 2, 0], [20, 54, 1, 1, 0], [10, 5, 0, 2, 1]])
    result = dict(paired_metrics(first, second))
    assert result["all"]["n"] == 3
    assert result["all"]["model_ref"] == [96.667, 116.667]
    assert result["no_runaways"]["n"] == 1
    assert result["no_runaways"]["model_ref"] == [20., 30.]


def test_reply_keeps_punctuation_boundaries_and_does_not_cut_a_foreign_word():
    from mine_short_replies import short_spans, tokenize

    tokens, edges = tokenize("嗯。Notebook 还行，不过有点重。")
    cuts = {0: (0, 0.), 1: (8400, .01), 4: (27400, .02), 9: (62400, 0.)}
    assert sorted(short_spans(tokens, edges, cuts)) == [(0, 8400, "嗯"), (27400, 62400, "不过有点重")]


def test_reply_does_not_end_in_the_middle_of_an_audible_syllable():
    from mine_short_replies import short_spans, tokenize

    tokens, edges = tokenize("嗯，今天先这样。")
    assert not list(short_spans(tokens, edges, {0: (0, 0.), 1: (10000, .4), 6: (42000, 0.)}))


def test_short_replies_get_their_own_cuts_before_a_longer_span_can_consume_them():
    from mine_short_replies import short_spans, tokenize

    tokens, edges = tokenize("好吧。明天见。回头再说。")
    pauses = {0: (0, 0.), 2: (12000, .02), 5: (32000, .01), 9: (60800, 0.)}
    assert sorted(short_spans(tokens, edges, pauses, max_units=3)) == [
        (0, 12000, "好吧"), (12000, 32000, "明天见")
    ]


def test_short_switches_keep_word_boundaries_and_english_controls():
    from mine_short_replies import short_spans, tokenize

    tokens, edges = tokenize("打开 WiFi 设置。Take care。")
    cuts = {0: (0, 0.), 2: (12600, .01), 3: (20000, .005), 5: (36000, .01), 7: (68600, 0.)}
    assert sorted(short_spans(tokens, edges, cuts, switches=True)) == [
        (0, 36000, "打开 wifi 设置"), (36000, 68600, "take care")
    ]


def test_single_english_word_needs_quiet_boundaries_inside_a_phrase():
    from mine_short_replies import short_spans, tokenize

    tokens, edges = tokenize("we need more time")
    cuts = {1: (8200, .003), 2: (16400, .002), 3: (25800, .021)}
    assert list(short_spans(tokens, edges, cuts, english=True, max_units=1)) == [
        (8200, 16400, "need")
    ]
