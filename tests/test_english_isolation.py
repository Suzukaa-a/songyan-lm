"""Check the English-only training control without relaxing the default evaluation filter."""
from songyan_omni.english_isolation import EnglishSpeechControl
from songyan_omni.eval_isolator import EvalIsolator

SOURCE = "openslr/librispeech_asr:train.360"


def test_short_english_match_needs_three_distinct_training_speakers():
    held = EvalIsolator()
    held.add_sample("Recall the president briefly.", "answer")
    control = EnglishSpeechControl(held)
    text = "Yesterday the president spoke"
    examples = ["At noon the president visited", "Here the president stands", text]
    for i, sample in enumerate(examples):
        control.observe(sample, SOURCE, str(i), "same")
    assert control.decision(text, SOURCE, "3") == "ngram12_overlap"
    control.observe(examples[0], SOURCE, "4", "new")
    control.observe(examples[1], SOURCE, "5", "another")
    assert control.decision(text, SOURCE, "3") == "recurring_phrase"
    assert control.decision(text, SOURCE, "answer") == "audio_id_overlap"
    assert control.decision("Recall the PRESIDENT briefly!", SOURCE, "6") == "exact_text_overlap"
    assert control.decision(text, "contextasr-bench", "7") == "not_public_training"
    assert control.decision("今天 the president spoke", SOURCE, "8") == "ngram12_overlap"
    assert held.is_leaked(text)[0]


def test_keep_names_and_long_shared_passages_out():
    held = EvalIsolator()
    held.add_sample("At midnight in Philadelphia we met")
    held.add_sample("He was waiting for a train that afternoon")
    control = EnglishSpeechControl(held)
    for i in range(4):
        for text in ("Visited Philadelphia again", "Everyone was waiting for a train that morning"):
            control.observe(text, SOURCE, str(i), str(i))
    assert control.decision("Visited Philadelphia again", SOURCE, "5") == "ngram12_overlap"
    assert control.decision("Everyone was waiting for a train that morning", SOURCE, "6") == "ngram12_overlap"
    assert control.decision("An unrelated new message", SOURCE, "7") == "strict"
