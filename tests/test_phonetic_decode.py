"""Exercise the two pronunciation searches with a real keyboard index."""
import gzip
import json

from eval_phonetic_decode import WordIndex, read_rows, word_paths
from export_spelling import export


def test_word_arcs_preserve_the_original_and_cross_word_boundaries(tmp_path):
    lex = tmp_path / "words.tsv"
    lex.write_text("机\tji\t-8\n鸡\tji\t-9\n厅\tting\t-11\n机厅\tji ting\t-9\n"
                   "听\tting\t-7\n及\tji\t-3\n", encoding="utf8")
    dst = tmp_path / "test.sykl"
    export(lex, dst)
    words = WordIndex(dst)
    try:
        _, plain, joint = word_paths(words, "go 鸡听", [{}, {}, {}, {"机": .8}, {"厅": .6}], 4, 3, 8)
        assert plain[0][0] == "go 机厅"
        assert {"go 鸡听", "go 机厅"} <= {p[0] for p in joint}
        _, _, clipped = word_paths(words, "鸡听", [{"机": .1}, {"厅": .1}], 4, 3, 1)
        assert [p[0] for p in clipped] == ["鸡听"]
    finally:
        words.close()


def test_unlisted_surnames_can_follow_the_acoustic_path(tmp_path):
    lex = tmp_path / "words.tsv"
    lex.write_text("本\tben\t-9\n", encoding="utf8")
    dst = tmp_path / "test.sykl"
    export(lex, dst)
    words = WordIndex(dst)
    try:
        _, phone, joint = word_paths(words, "荀本", [{"寻": 1.}, {}], 3, 2, 4)
        assert phone[0][0] == "本"
        assert [p[0] for p in joint] == ["荀本", "寻本"]
    finally:
        words.close()


def test_load_existing_development_alternatives(tmp_path):
    target = tmp_path / "held.jsonl.gz"
    with gzip.open(target, "wt") as f:
        for group in ("cmn", "en"):
            print(json.dumps([group, "鸡听", "机厅", 1.5, "dev", [{"机": .8}, {"厅": .6}]]), file=f)
    assert read_rows(target) == [("cmn", 24000, "机厅", "鸡听", [{"机": .8}, {"厅": .6}])]
