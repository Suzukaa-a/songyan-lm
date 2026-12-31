from pathlib import Path

import pytest

from songyan_omni.mandarin import emission_path, keep_words, mandarin_units, usable
from songyan_omni.tokenizer import SongyanUnifiedTokenizer

TOKENIZER_V10 = Path(__file__).resolve().parents[1] / "artifacts" / "v10" / "tokenizer_v10.json"
requires_tokenizer_v10 = pytest.mark.skipif(
    not TOKENIZER_V10.exists(),
    reason="requires gitignored artifacts/v10/tokenizer_v10.json",
)


def test_unequal_microbatches_keep_the_full_gradient_of_reference_and_edit_losses():
    import torch
    from songyan_omni.sequence_risk import sequence_objectives
    from train_mandarin_reader import reader_slices

    # One short last utterance, different transcript lengths, several correct endings.
    class CharTokenizer:
        encode = staticmethod(list)

    texts = ["明天可以", "OK", "走"]
    lengths = [[5, 4, 6], [3, 5], [2, 2]]
    edits = [[0, 1, 0], [0, 2], [0, 1]]
    features = torch.linspace(.1, 2., sum(map(sum, lengths)), dtype=torch.float64)

    def gradient(size, conditional):
        w = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        start = 0
        for part, token_weight, utterance_weight in reader_slices(CharTokenizer, texts, size):
            lens = sum(lengths[part], [])
            owner = torch.arange(len(lens)).repeat_interleave(torch.tensor(lens))
            end = start + sum(lens)
            costs = torch.nn.functional.softplus(w * features[start:end])
            ce, risk, _ = sequence_objectives(costs, owner, list(map(len, lengths[part])),
                                               sum(edits[part], []), 1.5, equivalent=conditional,
                                               conditional=conditional)
            (ce * token_weight + risk * utterance_weight).backward()
            start = end
        return w.grad

    for conditional in (False, True):
        for size in (1, 2):
            torch.testing.assert_close(gradient(size, conditional), gradient(None, conditional))


def test_pruned_targets_keep_words_and_allow_partial_utf8_around_a_name():
    from songyan_omni.mandarin import split_removed_piece
    table = {bytes([b]): b for b in range(256)}
    table.update({"航".encode(): 256, "班".encode(): 257, "航班".encode(): 258,
                  b" check": 259, b"in": 260, b" ch": 261, b"eckin": 262})
    assert split_removed_piece("航班".encode(), table) == (258,)
    assert split_removed_piece(b" checkin", table) == (259, 260)
    prefix = "𠮷".encode()[:2]
    assert split_removed_piece("航班".encode()+prefix, table) == (258, *prefix)


def test_reader_references_exclude_relabels_and_unverified_captions():
    from train_mandarin_reader import reference_recordings

    voice = dict(source="fsicoli/common_voice_22_0:zh-CN", text="把门关上")
    book = dict(source="google/fleurs:cmn_hans_cn/train", text="声音有点小")
    transcripts = [voice, dict(voice, label_source="Qwen3-ASR"), dict(book, is_synth=True),
                   dict(book, val_bucket="held"), dict(source="captions", text="有点小"), book]
    rows = [(2., [(Path("."), item)]) for item in transcripts]
    assert reference_recordings(rows) == [rows[0], rows[-1]]


def test_spoken_screen_requires_complete_transcript_and_independent_timing_support():
    from select_spoken_turns import consistent

    assert consistent("我想去公园", "我想去公园。", "我想去公元")
    assert not consistent("我想去公园", "我想去公园。", "我去公园")
    assert not consistent("我想去公园", "我我想去公园", "我想去公园")
    assert not consistent("我想去公园", "我想去公园", "我想去的公园")
    assert consistent("可以", "可以。", "可以")
    assert not consistent("对", "对", "退")
    assert not consistent("没去过", "没去过", "没见过")


def test_two_spoken_turns_from_one_parent_get_their_own_hypotheses(tmp_path):
    import gzip
    import json
    from songyan_omni.sequence_risk import ReaderChoices
    from train_mandarin_reader import spoken_turns

    parent = dict(id="a", source="talk", duration=7., recording_duration=17.,
                  text="听见了吗，马上到家。", lang="cmn", is_csw=False,
                  is_regional=False, span=[160000, 272000])
    with gzip.open(tmp_path/"turns.gz", "wt") as f:
        for start, words in [(0, "听见了吗"), (48000, "马上到家")]:
            print(json.dumps(dict(source="talk", id="a", text=words, start=start, end=start+32000)), file=f)
    rows = spoken_turns([(7., [(tmp_path, parent)])], tmp_path/"turns.gz")
    (tmp_path/"config.json").write_text(json.dumps({"reader": "bank", "selection": {}}))
    with gzip.open(tmp_path/"train_0000.jsonl.gz", "wt") as f:
        print(json.dumps(["talk", ["a", 208000, 240000], [[[873], 2]]]), file=f)
        print(json.dumps(["talk", ["a", 160000, 192000], [[[999], 1]]]), file=f)
    options = ReaderChoices(tmp_path, Path("bank"), {})
    assert [options.lookup(clips) for _, clips in rows] == [[[[999], 1]], [[[873], 2]]]


@requires_tokenizer_v10
def test_reader_risk_counts_insertion_deletion_and_homophone_against_written_labels():
    from prepare_mandarin_risk import risk_examples

    root = Path(__file__).resolve().parents[1]
    tok = SongyanUnifiedTokenizer.load(root/"artifacts/v10/tokenizer_v10.json")
    sentences = ["打开导航。", "打开导航", "打导航", "打开导航啊", "打凯导航"]
    # Search order deliberately disagrees with the ground truth.
    paths = [(tok.encode(sentences[i]), score) for score, i in enumerate([2, 3, 4, 0, 1])]
    result = risk_examples(tok, "打开导航", paths)
    assert [(tok.decode(ids), edits) for ids, edits in result] == [
        ("打导航", 1), ("打开导航啊", 1), ("打凯导航", 1), ("打开导航。", 0),
    ]


@requires_tokenizer_v10
def test_rare_names_survive_split_utf8_inside_a_speech_unit():
    root = Path(__file__).resolve().parents[1]
    tok = SongyanUnifiedTokenizer.load(root/"artifacts/v10/tokenizer_v10.json")
    name = "在广州𠮷田路用 Wi-Fi。"
    b = name.encode()
    i = b.index("𠮷".encode()) + 2
    items = [b[:i-2],b[i-2:i],b[i:i+2],b[i+2:]]
    assert tok.decode([k for item in items for k in emission_path(item,tok)]) == name


def test_preserve_a_loanword_when_both_surrounding_clauses_need_correction():
    draft = "她开车道了机场，在 Terminal B 等我，我们再起去酒店。"
    new = "她开车到了机场，在特米诺比等我，我们再一起去酒店。"
    assert keep_words(draft,new) == "她开车到了机场，在 Terminal B 等我，我们再一起去酒店。"


def test_protect_product_names_even_at_sentence_boundaries():
    draft = "iPhone 可以直接用码表，还是要选 USB-C"
    new = "爱疯可以直接用秒表，还是要选优艾斯比。"
    assert keep_words(draft,new) == "iPhone 可以直接用秒表，还是要选 USB-C"
    assert keep_words(draft,"我今天不打算去公园散步了。") == draft
    assert not usable(draft,"东西坏了")
    assert not usable(draft,"可以直接使用码表，但需要替换\ufffd")


def test_byte_ids_stay_aligned_when_chinese_phrases_are_pruned():
    table = {i:bytes([255-i]) for i in range(256)}
    table.update({256:"航".encode(),257:"航班".encode(),258:"航线".encode()})
    from collections import Counter
    chosen = mandarin_units(table,Counter({256:2,257:7,258:1}),258)
    assert b"".join(table[k] for k in chosen[:256]) == bytes(range(256))
    assert set(chosen[256:]) == {256,257}



def test_common_switch_words_displace_unseen_han_phrases_before_seen_characters():
    from collections import Counter
    table = {i:bytes([i]) for i in range(256)}
    table.update({256:"航".encode(),257:"班机".encode(),258:b" flight"})
    chosen = mandarin_units(table,Counter({256:1}),258,switches=Counter({258:12}))
    assert set(chosen[256:]) == {256,258}


def test_expansion_preserves_every_existing_acoustic_index():
    from extend_mandarin_reader import extend

    rows = [9,3,4,8]
    enlarged = extend(rows,{9:7,3:4,14:5,0:20,6:1},6)
    assert enlarged == [9,3,4,8,0,14]


def test_bilingual_reader_keeps_mandarin_prefix_and_subword_boundaries():
    from songyan_omni.mandarin import bilingual_units

    table = {5:"说".encode(), 2:b" travel", 4:b"er's", 1:b" ", 8:b" today",
             7:"冷".encode(), 9:b"x"*33}
    rows = bilingual_units([5,1,2],table)
    assert rows[:3] == [5,1,2]
    assert b"".join(table[i] for i in rows[2:]) == b" traveler's today"

def test_short_reply_stays_with_its_recording_and_uses_absolute_samples(tmp_path):
    import gzip
    import json
    from train_mandarin_reader import indexed_replies

    parent = dict(id="a", source="talk", duration=5., recording_duration=20.,
                  text="Take care，谢谢你", lang="cmn", is_csw=True,
                  is_regional=False, span=[128000, 208000])
    index = tmp_path / "turns.jsonl.gz"
    with gzip.open(index, "wt") as f:
        print(json.dumps(dict(source="talk", id="a", text="谢谢你", start=48000, end=76000)), file=f)
    (duration, [(folder, clip)]), = indexed_replies([(5., [(tmp_path, parent)])], index)
    assert (folder, clip["turn"], duration) == (tmp_path, [176000, 204000], 1.75)
    assert clip["text"] == "谢谢你" and not clip["is_csw"]
    assert parent["text"] == "Take care，谢谢你"



def test_same_tone_contrast_ignores_script_variants_foreign_words_and_split_bytes():
    import pytest
    import torch
    pytest.importorskip("pypinyin")
    from songyan_omni.mandarin import homophone_choices, homophone_loss
    from songyan_omni.tokenizer import BYTE_OFFSET, EOS_ID

    pieces = [s.encode() for s in ("试", "事", "诗", "試", "事实", "适时", "song")] + [b"\xe4"]
    table = homophone_choices(pieces)
    logits = torch.zeros((5, len(table)), requires_grad=True)
    targets = torch.tensor([BYTE_OFFSET, BYTE_OFFSET+4, BYTE_OFFSET+6, BYTE_OFFSET+7, EOS_ID])
    loss = homophone_loss(logits, targets, table)
    loss.backward()
    # Only 事 competes with 试. 事实 and 适时 are competing two-syllable words.
    assert torch.allclose(loss, torch.log(torch.tensor(2.))*2/5)
    grad = logits.grad[:, BYTE_OFFSET:]
    assert grad[0, 1] > 0 > grad[0, 0] and grad[1, 5] > 0 > grad[1, 4]
    assert torch.count_nonzero(logits.grad) == 4



def test_teacher_can_align_acoustic_rows_in_the_keyboards_phonetic_range():
    from types import SimpleNamespace

    from songyan_omni.cross_tokenizer import PrefixMap
    from songyan_omni.tokenizer import PHONETIC_START

    # The same index is a pronunciation in the keyboard and text in the speech inventory.
    rows = [b""] * PHONETIC_START + ["松烟".encode(), "输入法".encode()]
    vocabulary = SimpleNamespace(id_to_bytes=rows)
    words = ["松", "烟", "输入", "法"]
    student = [PHONETIC_START, PHONETIC_START+1]
    speech = PrefixMap(vocabulary, words, "cpu", text_end=len(rows))
    keys = PrefixMap(vocabulary, words, "cpu")
    assert list(speech.align(student, [0,1,2,3])) == [(0,0),(1,2)]
    assert not list(keys.align(student, [0,1,2,3]))

def test_short_switches_keep_complete_english_words_and_route_by_the_crop(tmp_path):
    import gzip
    import json
    from train_mandarin_reader import indexed_replies
    from songyan_omni.unified_batches import bucket

    parent = dict(id="s", source="talk", duration=6., text="打开 wifi 设置。Take care。",
                  lang="cmn", is_csw=True, is_regional=False, turn=[4000, 100000])
    index = tmp_path / "switches.jsonl.gz"
    with gzip.open(index, "wt") as f:
        for text, start in [("打开 wifi 设置", 0), ("take care", 64000)]:
            print(json.dumps(dict(source="talk", id="s", text=text, start=start, end=start+30000)), file=f)
    rows = indexed_replies([(6., [(tmp_path, parent)])], index, switches=True)
    assert [(x["turn"], x["text"], bucket(x)) for _, [(_, x)] in rows] == [
        ([4000, 34000], "打开 wifi 设置", "csw"), ([68000, 98000], "take care", "en")
    ]

def test_cut_alignment_does_not_merge_initials_across_pauses():
    from songyan_omni.mandarin import caption_units

    assert caption_units("选 A，B 在后面。")[0] == ["选", "a", "b", "在", "后", "面"]


def test_aligned_turns_keep_full_utterances_and_never_train_a_crop_twice(tmp_path):
    import gzip
    import json
    import pytest
    from train_mandarin_reader import adaptation_batches

    sample = dict(lang="cmn", is_csw=False, is_regional=False, duration=6., source="conversation",
                  text="去地铁站，在门口等我一下。")
    rows = [(6., [(tmp_path,dict(sample,id=i))]) for i in range(10)]
    index = tmp_path/"turns.jsonl.gz"
    with gzip.open(index,"wt") as f:
        for i in range(4):
            for text,begin in [("去地铁站",0),("在门口等我一下",32000)]:
                print(json.dumps(dict(source="conversation",id=i,start=begin,end=begin+30000,text=text)),file=f)
    batches = adaptation_batches(rows,None,47,2,4,aligned_turns=index,min_turn_units=7)
    full = [r for group in batches for _,[(_,r)] in group if "turn" not in r]
    short = [r for group in batches for _,[(_,r)] in group if "turn" in r]
    assert len(full)==len(short)==4 and all(r["text"]==sample["text"] for r in full)
    assert {(r["id"],r["text"]) for r in short} == {(i,"在门口等我一下") for i in range(4)}
    with pytest.raises(ValueError):
        adaptation_batches(rows,None,47,2,4,aligned_turns=index,min_turn_units=8)


def test_written_numbers_preserve_replay_size_and_only_use_training_labels(tmp_path):
    import json
    import pytest
    from train_mandarin_reader import adaptation_batches

    clip = dict(lang="cmn", is_csw=False, is_regional=False, duration=3.)
    source = [(3., [(tmp_path, dict(clip, id=i, text="原句"))]) for i in range(64)]
    numbers = [dict(clip, text=f"今年是{2010+i}年", id=i,
                    source="google/fleurs:cmn_hans_cn/train") for i in range(5)]
    index = tmp_path/"train.jsonl"
    index.write_text("".join(json.dumps(r)+"\n" for r in numbers))
    control = adaptation_batches(source,None,9,2,32)
    treatment = adaptation_batches(source,None,9,2,32,numbers=tmp_path)
    assert [len(b) for b in treatment] == [len(b) for b in control]
    changed = [b for a,b in zip(control,treatment) if a!=b]
    assert len(changed) == 4
    assert all(row in numbers for b in changed for _,[(_,row)] in b)
    numbers[0]["val_bucket"] = "dev"
    index.write_text("".join(json.dumps(r)+"\n" for r in numbers))
    with pytest.raises(ValueError):
        adaptation_batches(source,None,9,2,32,numbers=tmp_path)



def test_written_readings_preserve_original_digits_and_exclude_speech_duplicates(tmp_path):
    import io
    import tarfile
    from collections import Counter
    from pack_reading_audio import selected
    from songyan_omni.eval_isolator import EvalIsolator

    texts = ["比赛有21名选手参加", "比赛有三位选手参加", "这条公路全长800公里", "学校有20个班"]
    lines = [f"{i}\t{i}.wav\t{text}\t{text}\t-\t48000\t-" for i,text in enumerate(texts)]
    (tmp_path/"train.tsv").write_text("\n".join(lines))
    with tarfile.open(tmp_path/"train.tar.gz","w:gz") as src:
        for i in range(len(lines)):
            entry = tarfile.TarInfo(f"{i}.wav")
            entry.size = 1
            src.addfile(entry,io.BytesIO(bytes([i])))
    held = EvalIsolator()
    held.add_sample(texts[2])
    records = list(selected(tmp_path,"cmn_hans_cn",{0,1,2},held,set(),Counter(),numbers=True))
    assert [(r["text"],b) for r,b in records] == [(texts[0],b"\x00")]


def test_sequence_risk_uses_a_real_alternative_and_stops_at_the_utterance_boundary():
    import torch
    from songyan_omni.mandarin import han_alternatives, sequence_spelling_loss
    from songyan_omni.tokenizer import BYTE_OFFSET, EOS_ID

    table = han_alternatives([c.encode() for c in ("试", "試", "事", "事实", "A")]+[b"\xe4"])
    gold, variant, rival, phrase, english, fragment = range(BYTE_OFFSET, BYTE_OFFSET+6)

    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(len(table), len(table))
            self.text_rows = torch.ones(len(table), dtype=torch.bool)
            with torch.no_grad():
                self.embed.weight.zero_()
                self.embed.weight[gold, EOS_ID] = 3.
                self.embed.weight[rival, EOS_ID] = -1.

        def supervised(self, x, pos):
            return x.flatten(0, 1)[pos]

    net = Reader()
    # A script variant, another tokenization, Latin text and an incomplete
    # byte all outrank the true competing Han token in the first recording.
    labels = torch.tensor([gold, EOS_ID, english, EOS_ID])
    pos = torch.tensor([1, 2, 5, 6])
    x = torch.zeros(2, 4, len(table))
    x[0, 1, [gold, variant, rival, phrase, english, fragment]] = torch.tensor([8., 9., 7., 9., 9., 9.])
    x[0, 2, EOS_ID] = 3.
    x.requires_grad_()
    risk, count = sequence_spelling_loss(net, x, pos, net.supervised(x, pos), labels, table)
    z = torch.tensor(len(table)-1.)
    log_good = 3.-torch.log(z+torch.exp(torch.tensor(3.)))
    log_bad = -1.-torch.log(z+torch.exp(torch.tensor(-1.)))
    expected = torch.sigmoid((-1.+log_bad-log_good)/1.5)/2
    assert count == 1
    torch.testing.assert_close(risk, expected)
    risk.backward()
    assert x.grad[0, 1, rival] > 0 > x.grad[0, 1, gold]
    assert not x.grad[1].any()
    assert net.embed.weight.grad[rival, EOS_ID] > 0


def test_omission_compares_the_same_suffix_without_moving_audio_or_following_recording():
    import torch
    from songyan_omni.mandarin import han_alternatives, omission_loss
    from songyan_omni.tokenizer import BYTE_OFFSET, EOS_ID

    table = han_alternatives(["的".encode(), "杭州".encode(), b"voice", b"\xe4"])
    word, city, english, fragment = range(BYTE_OFFSET, BYTE_OFFSET+4)

    class Reader:
        text_rows = torch.ones(len(table), dtype=torch.bool)

        def supervised(self, x, positions):
            return x.cumsum(1).flatten(0, 1)[positions]

    # The two histories are [audio, 的, 杭州] and [audio, 杭州].
    net = Reader()
    x = torch.zeros(2, 6, len(table))
    x[0, 0, word] = 3.
    x[0, 1, city] = 2.
    x[0, 2, city] = 1.
    x[0, 3, EOS_ID] = 4.
    x.requires_grad_()
    labels = torch.tensor([word, city, EOS_ID, english, fragment, EOS_ID])
    pos = torch.tensor([1, 2, 3, 8, 9, 10])
    scores = net.supervised(x, pos)
    risk, count = omission_loss(net, x, pos, scores, labels, table)
    intact = torch.nn.functional.cross_entropy(scores[:3], labels[:3], reduction="sum")
    alternate = x[0, [0, 1, 3]].cumsum(0)[1:]
    skipped = torch.nn.functional.cross_entropy(alternate, labels[1:3], reduction="sum")
    assert count == 1
    torch.testing.assert_close(risk, torch.sigmoid((intact-skipped)/1.5)/2)
    risk.backward()
    assert not x.grad[1].any()
    assert x.grad[0, 1, word] < 0

    # A one-character answer can disappear entirely, leaving EOS as the suffix.
    end = torch.tensor([word, EOS_ID])
    risk, count = omission_loss(net, x[:1], pos[:2], scores[:2], end, table)
    intact = torch.nn.functional.cross_entropy(scores[:2], end, reduction="sum")
    empty = torch.nn.functional.cross_entropy(scores[:1], end[1:])
    assert count == 1
    torch.testing.assert_close(risk, torch.sigmoid((intact-empty)/1.5))

