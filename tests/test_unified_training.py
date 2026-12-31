"""Behavioural regressions for the unified model's inputs and evaluation."""

from pathlib import Path

import pytest
import torch

from songyan_omni.aligned import speech_answer, supported_text_rows
from songyan_omni.eval_isolator import EvalIsolator, uses_qwen_asr_transcript
from songyan_omni.golden import Clip, score
from songyan_omni.qwen3_unified_teacher import build_24k_embedding_from_qwen3
from songyan_omni.tokenizer import BYTE_OFFSET, EOS_ID, SongyanUnifiedTokenizer
from songyan_omni.unified_batches import collate_text, keyboard_prompt

TOKENIZER = Path(__file__).parents[1] / "artifacts" / "v10" / "tokenizer_v10.json"
requires_tokenizer_v10 = pytest.mark.skipif(
    not TOKENIZER.exists(),
    reason="requires gitignored artifacts/v10/tokenizer_v10.json",
)


def test_offset_overlap_and_unlicensed_cantonese():
    guard = EvalIsolator()
    guard.add_sample("甲中国山川秀美人民幸福安康乙")
    assert guard.is_leaked("中国山川秀美人民幸福安康丙")[0]
    assert guard.is_leaked("广东话", "youtube_cantonese_emilia")[0]
    assert guard.is_leaked("广东话", "Scicom-intl/YouTube-Cantonese-Emilia")[0]
    assert not guard.is_leaked("广东话", "TTS-AGI/Emilia-YODAS:CMN")[0]


def test_score_counts_overlong_and_silence_outputs():
    clips = [Clip("ascend_zh", "a", Path("a"), "cmn", 1., "好"),
             Clip("halluc_silence", "b", Path("b"), "cmn", 1., "")]
    result = score(clips, ["好好好好", "啊"])["splits"]
    assert result["ascend_zh"]["mer_pct"] == 300.
    assert result["halluc_silence"]["nonempty"] == 1


def test_speech_metrics_distinguish_split_utterance_and_token_weighting():
    clips = [Clip("ascend_zh", "a", Path("a"), "cmn", 1., "好"),
             Clip("contextasr_cmn", "b", Path("b"), "cmn", 1., "今天"),
             Clip("contextasr_cmn", "c", Path("c"), "cmn", 1., "下雨了")]
    cmn = score(clips, ["早", "今天", "下雨了"])["aggregates"]["cmn"]
    assert cmn["equal_split_mer_pct"] == 50
    assert cmn["equal_utterance_mer_pct"] == 100/3
    assert cmn["pooled_token_mer_pct"] == 100/6


@requires_tokenizer_v10
def test_keystrokes_have_no_clean_hint_or_prompt_loss():
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    prompts = [keyboard_prompt(tok, layout, "nhao") for layout in ("full_pinyin", "flypy")]
    assert prompts[0] != prompts[1]
    answer = tok.encode("你好", add_eos=True)
    rows = [(p + answer, len(p)) for p in prompts]
    rows.append(([1, 300, 301, EOS_ID], 1))
    x, ix, y = collate_text(rows, "cpu")
    assert y.tolist() == answer * 2 + [300, 301, EOS_ID]
    assert x.flatten()[ix].tolist() == [prompts[0][-1], *answer[:-1]] * 2 + [1, 300, 301]
    assert tok.decode(speech_answer(tok, "yue", "買嘢")) == "買嘢"


@requires_tokenizer_v10
def test_pruning_preserves_invalid_utf8_fragments_as_distinct_byte_tokens():
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)

    class ByteBPE:
        def get_vocab(self):
            return {"ð": 3, "©": 4}

        def encode(self, piece, **kwargs):
            return [1]

    src = torch.arange(30, dtype=torch.float32).reshape(6, 5)
    dest, _ = build_24k_embedding_from_qwen3(src, ByteBPE(), tok)
    assert torch.equal(dest[BYTE_OFFSET + 0xf0], src[3])
    assert torch.equal(dest[BYTE_OFFSET + 0xa9], src[4])
    valid = supported_text_rows(tok)
    assert valid[tok.encode("十二月，記得買 API 🐎")].all()
    assert not valid[tok.pinyin_to_id["mai"]]


def test_later_asr_check_cannot_clear_previous_relabelling():
    checked = {"teacher": "FireRedTeam/FireRedASR2-AED", "qwen_mer": .2}
    assert uses_qwen_asr_transcript(dict(checked, relabelled_by="qwen3_asr_1.7b"))
    assert uses_qwen_asr_transcript({"teacher": "Qwen/Qwen3-ASR-0.6B"})
    assert not uses_qwen_asr_transcript(checked)
    assert not uses_qwen_asr_transcript({"teacher": "nvidia/canary-qwen-2.5b"})

def _small_model(audio=True):
    from songyan_omni.unified_moe import SongyanUnifiedMoE, UnifiedMoEConfig

    cfg = UnifiedMoEConfig(d_model=64, n_layers=3, n_heads=4, n_kv_heads=2,
                           shared_ffn_dim=64, expert_ffn_dim=32, audio_in_dim=32,
                           audio_fusion_layers=(0, 1), cross_stride=2)
    return SongyanUnifiedMoE(cfg, with_audio=audio)


def test_keyboard_alone_matches_combined_model_with_cache_and_left_padding():
    torch.manual_seed(55)
    m, keyboard = _small_model().eval(), _small_model(False).eval()
    keys = {k: v for k, v in m.state_dict().items() if not k.startswith("audio_frontend.")}
    keyboard.load_state_dict(keys, strict=True)
    ids = torch.tensor([[1, 121, 1021, 401, 777]])
    padded = torch.nn.functional.pad(ids, (3, 0))
    with torch.no_grad():
        expected = m(ids)["logits"]
        out = keyboard(padded[:, :-2], key_mask=padded[:, :-2].ne(0))
        rest = keyboard(padded[:, -2:], kv_caches=out["kv_caches"], key_mask=padded.ne(0))
    torch.testing.assert_close(out["logits"][:, 3:], expected[:, :-2], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(rest["logits"], expected[:, -2:], atol=1e-5, rtol=1e-4)


def test_speech_cross_attention_ignores_padding_and_propagates_acoustic_gradients():
    torch.manual_seed(101)
    m = _small_model()
    m.grad_checkpointing = True
    ids = torch.tensor([[1, 6, 700]])
    taps = [torch.randn(1, 7, 32, requires_grad=True) for _ in range(2)]

    def forward(taps):
        y, ctc = m.audio_frontend(taps, m.embed_tokens.weight, compute_aux_ctc=True)
        memory = m.audio_frontend.memory(y, [5])
        return m(ids, audio_memory=memory)["logits"], ctc

    pred, ctc = forward(taps)
    assert ctc.shape == (1, 14, m.cfg.vocab_size)
    pred[0, -1, 322].backward()
    for tap in taps:
        assert tap.grad[:, :5].abs().sum() > 0
        assert tap.grad[:, 5:].count_nonzero() == 0
    with torch.no_grad():
        perturbed, _ = forward([torch.cat((t[:, :5], -t[:, 5:]), dim=1) for t in taps])
        torch.testing.assert_close(pred, perturbed)
        assert not torch.allclose(m(ids)["logits"], pred)


def test_balancing_and_distillation_ignore_padding():
    from songyan_omni.unified_moe import compute_ratio_gated_distill_loss

    torch.manual_seed(112)
    m = _small_model(False)
    ids = torch.tensor([[1, 13, 401, 222]])
    padded = torch.nn.functional.pad(ids, (0, 9))
    actual = m(padded, valid=padded.ne(0))
    ref = m(ids)
    torch.testing.assert_close(actual["aux_loss"], ref["aux_loss"])
    s, t = torch.randn(2, 12, requires_grad=True), torch.randn(2, 12)
    targets = torch.tensor([1, -100])
    loss = compute_ratio_gated_distill_loss(s, t, targets)[0]
    torch.testing.assert_close(loss, compute_ratio_gated_distill_loss(s[:1], t[:1], targets[:1])[0])
    loss.backward()
    assert s.grad[1].count_nonzero() == 0


@requires_tokenizer_v10
def test_pronunciation_targets_share_ime_units_keep_latin_and_train_on_silence(tmp_path):
    import gzip

    from songyan_omni.pronunciation import Pronunciation
    from songyan_omni.mobile import speech_targets

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    for name, entry in (("v9_word_py", "部署\tbu shu\t-1\n不署\tbu shu\t-2\n"),
                        ("jyutping_lexicon", "你\tnei\t-1\n")):
        with gzip.open(tmp_path / (name + ".tsv.gz"), "wt") as f:
            f.write(entry)
    phonetic = Pronunciation(tok, tmp_path)
    prepared = phonetic.encode("部署 API。", "cmn")
    assert prepared == phonetic.encode("不署api", "cmn")
    assert [phonetic.rows[i] for i in prepared] == [
        tok.pinyin_to_id["bu"], tok.pinyin_to_id["shu"], *(tok.encode(c)[0] for c in "api")]
    assert [phonetic.rows[i] for i in phonetic.encode("你", "yue")] == [tok.jyutping_to_id["nei"]]
    _, _, tokens = speech_targets(tok, ["部署", ""], ["干扰词", ""], "cpu")
    assert tokens.tolist() == [*tok.encode("部署"), EOS_ID, EOS_ID]
    logits = torch.randn(3, 12, len(phonetic.rows), requires_grad=True)
    loss, skipped = phonetic.loss(logits, [5, 4, 1], ["部署 API", "", "aa"], ["cmn", "silence", "en"])
    assert skipped == 1
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad[1, :8, 0].sum() < 0
    assert logits.grad[1, 8:].count_nonzero() == logits.grad[2].count_nonzero() == 0
    short = phonetic.loss(logits.new_zeros((1, 4, 3)), [2], [""], ["silence"])[0]
    long = phonetic.loss(logits.new_zeros((1, 40, 3)), [20], [""], ["silence"])[0]
    torch.testing.assert_close(short, long)



def test_review_only_changes_presentation_of_public_training_text(tmp_path, monkeypatch):
    import json
    monkeypatch.syspath_prepend(str(TOKENIZER.parents[2] / "scripts"))
    from clean_unified_text import apply_review, eligible, parse_batch, validate

    base = dict(tar="clips.tar", source="emilia_yodas_real_csw", group="cmn", lang="cmn", is_csw=True)
    rows = [dict(base, member=str(i), text=s) for i, s in enumerate(
        ("你会写python吗", "我用C++", "早上好 Alex", "玩玩游戏用 PS", "开个 Zoom"))]
    assert eligible(rows[0])
    assert not eligible(dict(rows[0], group="val"))
    assert not eligible(dict(rows[0], text="请拨打 151-0000-0000 找 Amy"))
    assert not eligible(dict(rows[0], source="input_history"))
    assert validate("价格是 3.5 USD", "format", "价格是 3 5 USD。") == ("rejected", "")
    result = parse_batch(rows, json.dumps([[3, "review", ""], [1, "format", "我用 C。"],
                                          [2, "format", "早上好 Alice"], [0, "format", "你会写 Python 吗？"],
                                          [4, "drop", ""]]))
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw/"real_shards").mkdir()
    (raw/"speech.json").write_text("{}")
    (raw/"val.jsonl").write_text("reserved")
    (raw/"train.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text("".join(json.dumps(r)+"\n" for r in result))
    dest = tmp_path / "filtered"
    assert apply_review(raw, decisions, dest)["format"] == 1
    after = [json.loads(s)["text"] for s in (dest/"train.jsonl").read_text().splitlines()]
    assert after == ["你会写 Python 吗？", *(r["text"] for r in rows[1:])]
    assert (dest/"val.jsonl").read_text() == "reserved"



def test_correction_prefers_nearby_keys_and_receives_no_typo_hint(monkeypatch):
    monkeypatch.syspath_prepend(str(TOKENIZER.parents[2] / "scripts"))
    from eval_unified_correction import key_distance, select

    assert key_distance("zongh", "zongh") == 0
    assert key_distance("zhogn", "zhong") == 1
    assert key_distance("nong", "bong") < key_distance("nong", "qong")
    a = dict(text="你好", distance=0, rank=0, lm=-7., conditional=-4., only_direct=False)
    b = dict(text="拟好", distance=0, rank=1, lm=-12., conditional=-9., only_direct=False)
    c = dict(text="你们好", distance=3, rank=1, lm=-4., conditional=-4., only_direct=True)
    assert select("nihao", [c, b, a], use_direct=True) == "你好"
    assert select("nihao", [c], use_direct=False) == ""



@requires_tokenizer_v10
def test_beam_reuses_the_correct_prefix_with_mixed_lengths_and_audio():
    from songyan_omni.beam import CachedBeam, beam_search
    from songyan_omni.mobile import MobileModel

    torch.manual_seed(94)
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    model = MobileModel(_small_model().cfg, tok)
    model.net = _small_model()
    model.eval()
    prompts = [[1, 20], [1, 288, 20]]
    ids = torch.tensor([[0, 1, 20], prompts[1]])
    frames = torch.randn(2, 6, model.net.cfg.d_model)
    lengths = [3, 6]
    with torch.inference_mode():
        memory = model.net.audio_frontend.memory(frames, lengths)
        greedy = model.generate(model.embed(ids), ids.ne(0), max_new=5, memory=memory)
        paths = beam_search(model, prompts, max_new=5, beam=1, memory=memory)
        assert [p[0][0] for p in paths] == greedy
        batch = beam_search(model, prompts, max_new=5, beam=3, memory=memory)
        search = CachedBeam(model, batch=2, beam=3, max_new=5, max_audio=8, guard=False)
        fast = search.search(prompts, memory)
        for i, prompt in enumerate(prompts):
            single = model.net.audio_frontend.memory(frames[i:i+1], [lengths[i]])
            result = beam_search(model, [prompt], max_new=5, beam=3, memory=single)[0]
            assert [t for t, _ in result] == [t for t, _ in batch[i]]
            replay = search.search([prompt], single)[0]
            for actual in (fast[i], replay):
                unique = {}
                for text, value, length in actual:
                    unique.setdefault(text, value)
                assert list(unique) == [t for t, _ in result]
                torch.testing.assert_close(torch.tensor(list(unique.values())), torch.tensor([s for t, s in result]))


def test_ctc_keeps_repeated_syllables_separated_by_blanks(monkeypatch):
    monkeypatch.syspath_prepend(str(TOKENIZER.parents[2] / "scripts"))
    from eval_unified_ctc import collapse

    assert collapse([0, 20, 20, 0, 20, 81, 81, 0]) == [20, 20, 81]



@requires_tokenizer_v10
def test_independent_spelling_head_learns_without_updating_the_keyboard():
    from songyan_omni.mobile import MobileModel

    torch.manual_seed(9161)
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    model = MobileModel(_small_model().cfg, tok)
    model.net = _small_model().eval()
    ids = torch.tensor([[1, 128, 2202]])
    with torch.no_grad():
        expected = model.net(ids)["logits"]
    model.add_phone_head(32)
    audio = model.net.audio_frontend
    _, scores = audio([torch.randn(1, 6, 32) for _ in range(2)], model.embed.weight, compute_aux_ctc=True)
    assert scores.shape == (1, 12, 32)
    scores.sum().backward()
    assert model.embed.weight.grad is None
    assert audio.phone_head.weight.grad.abs().sum() > 0
    torch.testing.assert_close(expected, model.net(ids)["logits"])



@requires_tokenizer_v10
def test_fixed_cache_reuses_storage_across_recordings_and_different_batch_sizes():
    from songyan_omni.greedy import CachedGreedy
    from songyan_omni.mobile import MobileModel

    torch.manual_seed(1624)
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    model = MobileModel(_small_model().cfg, tok)
    model.net = _small_model().eval()
    cached = CachedGreedy(model, 3, max_new=7, max_prompt=5, max_audio=15)
    for prompts, width in (([[1, 8], [1, 9, 10], [1]], 12), ([[1, 4]], 7), ([[1], [1, 5]], 11)):
        n = len(prompts)
        frames = torch.randn(n, width, model.net.cfg.d_model)
        memory = model.net.audio_frontend.memory(frames, [width-i for i in range(n)])
        ids = torch.tensor([[0]*(max(map(len, prompts))-len(p))+p for p in prompts])
        greedy = model.generate(model.embed(ids), ids.ne(0), max_new=7, memory=memory)
        assert cached.generate(prompts, memory) == greedy


def test_utterance_cuts_preserve_samples_and_reassemble_in_order():
    import numpy as np
    from songyan_omni.utterance import split_wave, transcribe_batch

    wave = np.ones(16_000*22, dtype="f")
    wave[9*16000:10*16000] = 0
    left, right = split_wave(wave, 12)
    assert 9*16000 < len(left) < 10*16000
    np.testing.assert_array_equal(np.concatenate([left, right]), wave)

    def decode(pieces, hints):
        return ["好" if h == "cn" else ("one" if len(w) < 11*16000 else "two") for h, w in zip(hints, pieces)]
    assert transcribe_batch(decode, [wave, wave[:4000]], ["en", "cn"], 12) == ["one two", "好"]


def test_overlapping_captions_do_not_duplicate_the_second_sentence(monkeypatch):
    monkeypatch.syspath_prepend(str(TOKENIZER.parents[2] / "scripts"))
    from prepare_yodas_yue import segments

    rows = [dict(start=0, duration=14000, text="我 哋 今 日 傾"),
            dict(start=8100, duration=4100, text="<b>吓 Microsoft Teams 咁 樣</b>")]
    assert list(segments(rows)) == [(0, 8100, "我哋今日傾"), (8100, 12200, "吓Microsoft Teams咁樣")]


def test_spliced_speech_uses_cut_audio_matched_to_train_and_keeps_the_mandarin_label(tmp_path):
    import io
    import json
    import random

    import numpy as np
    import soundfile as sf

    from songyan_omni.unified_batches import _unpack, load_phrases, splice, stratify_sources

    def pack(name, lang, text, source):
        samples = np.zeros(16000, dtype=np.float32)
        samples[4000:12000] = .25 if lang == "en" else -.25
        buf = io.BytesIO()
        sf.write(buf, samples, 16000, format="WAV")
        (tmp_path / "real_shards" / name).write_bytes(buf.getvalue())
        return dict(source=source, member=name, size=len(buf.getvalue()), offset=0, tar=name, duration=1.,
                    lang=lang, text=text, is_regional=False, is_csw=False)

    (tmp_path / "real_shards").mkdir()
    cmn = pack("zh.wav", "cmn", "我想看看", "mandarin")
    en = pack("en.wav", "en", "Find the station.", "fsicoli/common_voice_22_0:en")
    # One decoded sample can fall past the rounded manifest duration.
    en["duration"] = .99994
    bank = tmp_path / "phrases.jsonl"
    bank.write_text("".join(json.dumps(dict(member=m, start=4000, end=16000, text="station")) + "\n"
                            for m in ("en.wav", "val.wav")))
    groups, probs = stratify_sources({"both": [en, cmn]}, {"both": 1.}, {"en": .4, "cmn": .6})
    assert {key[1]: p for key, p in zip(groups, probs)} == {"cmn": .6, "en": .4}
    phrases = load_phrases(bank, groups)
    assert len(phrases) == 1
    parts = [cmn, cmn]
    assert splice(parts, 2.42, phrases, random.Random(7), 3.) == 2.42
    splice(parts, 2.42, phrases, random.Random(7), 4.)
    waves, labels, languages = _unpack((tmp_path, [parts], 79, 0.))
    assert labels == ["我想看看station我想看看"] and languages == ["cmn"]
    assert 44000 < len(waves[0]) < 57440
    assert np.count_nonzero(waves[0] > .2) == 8000
    assert np.count_nonzero(waves[0] < -.2) == 16000


def test_acoustic_decode_preserves_repetitions_and_allows_an_exit_from_a_loop():
    from songyan_omni.speech_decode import SpeechGuard

    guard = SpeechGuard("cpu")
    # A repeated prompt must not count as speech. A longer recording can keep talking.
    rows = torch.tensor([[5]*10, [6, 7]*5, [5]*9+[6], [6]*6+[5]*4])
    logits = torch.zeros((4, 10))
    logits[:, 5] = 3.
    logits[:, 6] = 2.
    logits[:, 8] = 1.
    scores = guard.apply(logits, rows, torch.tensor([9]), torch.tensor([10]), torch.tensor([14, 14, 10, 14]))
    assert scores.argmax(1).tolist() == [6, 5, EOS_ID, 5]
    assert scores[1, 6].isneginf()
    assert scores[0, EOS_ID].isfinite()
    early = guard.apply(torch.zeros_like(logits), rows, torch.tensor([9]), torch.tensor([4]), torch.full((4,), 12))
    assert early[0, 5].isfinite()


def test_mixed_input_spells_english_literally_in_both_layouts(monkeypatch):
    monkeypatch.syspath_prepend(str(TOKENIZER.parents[2] / "scripts"))
    from extend_unified_typing import encode_keys, mixed_spans

    class Words:
        def convert(self, text):
            return {"我用": ("wo", "yong"), "开会": ("kai", "hui")}.get(text)

    fly = {"wo": "wo", "yong": "ys", "kai": "kd", "hui": "hv"}
    target, = mixed_spans("好。我用 Zoom 开会！")
    assert encode_keys(target, Words(), fly, "full_pinyin") == "woyongzoomkaihui"
    assert encode_keys(target, Words(), fly, "flypy") == "woyszoomkdhv"


def test_spelling_cost_can_restore_a_second_ranked_candidate_without_a_language_hint():
    from songyan_omni.pronunciation import score_transcripts, rescore

    class Phones:
        def encode(self, text, lang):
            return {("好", "cmn"): [1], ("好", "yue"): [2], ("开", "cmn"): [3], ("开", "yue"): [4]}[text, lang]

    beam = [("开", -1., 2), ("好", -1.2, 2)]
    logits = torch.tensor([[[0., -1., 8., -1., -1.], [8., -1., -1., -1., -1.]]])
    costs, = score_transcripts(Phones(), logits, [1], [beam])
    assert rescore(beam, costs, 0.) == "开"
    assert rescore(beam, costs, .1) == "好"
    assert rescore(beam, [float("inf"), float("inf")], .1) == "开"


@requires_tokenizer_v10
def test_reference_alignment_distinguishes_recurrence_and_keeps_ctc_blank_rule():
    import itertools
    from songyan_omni.acoustic_alignment import align_frames, symbol_ranges

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    spans = list(symbol_ranges(tok, "嗯，OK！部署 API。"))
    assert [j for _, a, b in spans for j in range(a, b+1)] == list(range(8))
    torch.manual_seed(392)
    x = torch.randn(2, 6, 3, requires_grad=True)
    labels = [[1, 2, 1], [1, 1, 2]]
    centers = align_frames(x, [5, 6], labels)
    assert not centers.requires_grad
    # Exact expectation over all short alignments, including repeated letters and padding.
    for i, n in enumerate([5, 6]):
        pos = torch.zeros(3)
        denom = torch.zeros(3)
        for path in itertools.product(range(3), repeat=n):
            if [k for k, _ in itertools.groupby(path) if k] != labels[i]:
                continue
            probability = float(x.detach()[i, range(n), path].sum().exp())
            run = -1
            for t, symbol in enumerate(path):
                if symbol:
                    if not t or path[t-1] != symbol:
                        run += 1
                    for j in ([0, 1] if i == 1 and run < 2 else [run]):
                        pos[j] += t * probability
                        denom[j] += probability
        torch.testing.assert_close(centers[i], pos/denom, rtol=1.e-4, atol=1.e-4)


@requires_tokenizer_v10
def test_shared_wordpieces_keep_typed_keys_and_speech_lossless(tmp_path):
    from songyan_omni.tokenizer import CHAR_START, PHONETIC_START
    from songyan_omni.unified_batches import recode_example

    original = SongyanUnifiedTokenizer.load(TOKENIZER)
    vocab = original.id_to_bytes.copy()
    vocab[CHAR_START:PHONETIC_START] = [f"piece{i}".encode() for i in range(PHONETIC_START-CHAR_START)]
    vocab[CHAR_START:CHAR_START+5] = ["今天".encode(), b"test", b"ting", b"\xe6\x9d", b"\xb1\xf0"]
    compact = SongyanUnifiedTokenizer(vocab, piece_costs=[10]*(PHONETIC_START-BYTE_OFFSET))
    compact.save(tmp_path/"vocab.json")
    tok = SongyanUnifiedTokenizer.load(tmp_path/"vocab.json")
    text = "今天 test，東🌧️"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert ids[0] == CHAR_START
    assert supported_text_rows(tok)[ids].all()
    for layout in ("flypy", "full_pinyin"):
        keys = "jitingtest"
        old = keyboard_prompt(original, layout, keys)
        converted, start = recode_example(old + original.encode(text, add_eos=True), len(old), original, tok)
        assert converted[:start] == keyboard_prompt(tok, layout, keys)
        assert converted[start:] == tok.encode(text, add_eos=True)
        assert tok.decode(converted[4:start-1]) == keys
    syllables = ["jin", "tian"]
    row = original.encode_ime_pinyin("test", syllables, "今天")
    seq, begin = recode_example(row, len(row)-len(original.encode("今天"))-1, original, tok)
    assert seq == tok.encode_ime_pinyin("test", syllables, "今天")
    assert tok.decode(seq[begin:]) == "今天"


def test_pruned_projection_keeps_correlated_evidence():
    from songyan_omni.structured import compensate, retained_groups

    # The removed pair carries the same signal at half scale.
    x = torch.tensor([[1., 0., .5, 0.], [0., 1., 0., .5], [1., 1., .5, .5]])
    w = torch.tensor([[2., -1., 1., -.5], [.5, 1., 1., 1.]])
    gram = x.T @ x
    keep = retained_groups(gram, w, 2, 1)
    compressed = compensate(gram, w, keep, 1.e-5)
    torch.testing.assert_close(x[:, keep] @ compressed.T, x @ w.T, atol=3.e-5, rtol=1.e-5)


def test_sparse_upcycling_preserves_dense_start_and_selected_experts():
    from torch import nn
    from songyan_omni.aligned_experts import AlignedExperts

    layer = nn.Module()
    layer.gate_proj = nn.Linear(16, 24, bias=False)
    layer.up_proj = nn.Linear(16, 24, bias=False)
    layer.down_proj = nn.Linear(24, 16, bias=False)
    moe = AlignedExperts(16, shared=8, width=4, experts=4, active=2)
    order = torch.randperm(24)
    moe.initialize(layer, order[:8], order[8:].reshape(4, 4), torch.randn(4, 16)*.1)
    x = torch.randn(2, 5, 16)
    expected = layer.down_proj(torch.nn.functional.silu(layer.gate_proj(x))*layer.up_proj(x))
    moe.sparsity = 0.
    torch.testing.assert_close(moe(x), expected)
    moe.sparsity = .5
    transition = moe(x)
    moe.sparsity = 1.
    sparse = moe(x)
    torch.testing.assert_close(transition, (expected+sparse)/2)
    (sparse.square().mean()+.01*moe.balance).backward()
    assert moe.router.weight.grad.abs().sum() > 0
    torch.testing.assert_close(moe.eval()(x), sparse)


@requires_tokenizer_v10
def test_missing_speech_piece_recovers_boundaries_without_changing_transcript():
    from songyan_omni.resegmentation import PieceRecovery
    from songyan_omni.tokenizer import CHAR_START, PHONETIC_START

    class OriginalPieces:
        def tokenize(self, text):
            return ["it", "Ġworks", "!", "?"]

    table = SongyanUnifiedTokenizer.load(TOKENIZER).id_to_bytes.copy()
    table[CHAR_START:PHONETIC_START] = [f"t{i}".encode() for i in range(PHONETIC_START - CHAR_START)]
    table[CHAR_START:CHAR_START+4] = [b"it", b" work", b"works!", b"it work"]
    tok = SongyanUnifiedTokenizer(table, piece_costs=[10] * (PHONETIC_START - BYTE_OFFSET))
    recovery = PieceRecovery(OriginalPieces(), tok, .1)
    answer, w = recovery.answer("en", "it works!?")
    assert tok.decode(answer) == "it works!?"
    assert answer[2:5] == [CHAR_START, CHAR_START+1, BYTE_OFFSET+ord("s")]
    assert w == [.1, .1, .1, 1., 1., 1., .1, .1]



def test_frequent_and_specialized_neurons_share_computation_without_overlap():
    from songyan_omni.aligned_experts import partition_channels
    from songyan_omni.structured import live_positions

    # Both routes need the first column. The remainder have disjoint support.
    energy = torch.tensor([[2., 7., 0.], [3., 0., 6.], [2., 4., 0.]])
    shared, routed, kept = partition_channels(energy, torch.tensor([[0], [1], [0]]), 1, 2)
    assert shared.tolist() == [0]
    assert routed.tolist() == [[1], [2]]
    assert kept == 1
    active = live_positions(torch.zeros(2, 4, 3), torch.tensor([1, 2, 5]))
    assert active.tolist() == [[True, True, True, False], [True, True, False, False]]



def test_speech_prefill_stays_fixed_while_both_modalities_learn_text():
    from types import SimpleNamespace
    from torch import nn
    from songyan_omni.aligned import LANG_CMN_ID, LANG_YUE_ID, TRANSCRIPT, YUE_SUFFIX
    from songyan_omni.response import ResponseBranch, freeze_speech_rows

    torch.manual_seed(381)
    core = nn.Linear(16, 16, bias=False).requires_grad_(False)
    x = torch.randn(2, 5, 16)
    baseline = core(x)
    branch = ResponseBranch(SimpleNamespace(config=SimpleNamespace(hidden_size=16),
                                            layers=[SimpleNamespace(mlp=core)]), 12)
    # Plain speech has one language piece, Cantonese has two.
    labels = torch.tensor([LANG_CMN_ID, TRANSCRIPT, 412, EOS_ID, LANG_YUE_ID, YUE_SUFFIX,
                           TRANSCRIPT, 602, EOS_ID])
    branch.supervise(torch.tensor([0, 1, 2, 3, 5, 6, 7, 8, 9]), labels)
    torch.testing.assert_close(core(x), baseline)
    optimizer = torch.optim.SGD(branch.parameters(), .4)
    core(x).square().sum().backward()
    optimizer.step()
    adapted = core(x)
    torch.testing.assert_close(adapted[0, :2], baseline[0, :2])
    torch.testing.assert_close(adapted[1, :3], baseline[1, :3])
    assert not torch.equal(adapted[0, 2], baseline[0, 2])
    for i in range(4):
        branch.decode(True, i, torch.tensor([False, True]))
        torch.testing.assert_close(core(x[:, i:i+1]), adapted[:, i:i+1])
    branch.decode(False, 0, None)
    assert not torch.equal(core(x)[0, 0], baseline[0, 0])

    g = torch.ones((24576, 4))
    freeze_speech_rows(g)
    assert not g[[2, 6, 7, 9, 10, 11, 28, 29, 32, 128, 410, 22087]].any()
    assert g[[1, 16, 17, 20, 30, 31, 22088]].all()


def test_spelling_learns_omitted_pieces_without_training_on_speech_headers():
    from songyan_omni.resegmentation import SpellingAdapter, spelling_loss

    torch.manual_seed(842)
    adapter = SpellingAdapter(12, 20)
    h = torch.randn(4, 12)
    head = torch.randn(12, 50) * .2
    labels = torch.tensor([9, 33, 34, EOS_ID])
    scales = torch.tensor([.12, 1., 1., .12])
    valid = torch.zeros(50, dtype=torch.bool)
    valid[[EOS_ID, 33, 34]] = True
    before, gate = adapter(h)
    torch.testing.assert_close(before, h)
    opt = torch.optim.AdamW(adapter.parameters(), .03)
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        output, weights = adapter(h)
        scores = output @ head
        loss = spelling_loss(scores, labels, scales, weights, valid)
        loss.backward()
        opt.step()
    assert (weights[1:3] > weights[3]).all()
    assert scores[1:3].masked_fill(~valid, -torch.inf).argmax(-1).tolist() == [33, 34]
    scores[0] = float("nan")
    torch.testing.assert_close(loss, spelling_loss(scores, labels, scales, weights, valid))


@requires_tokenizer_v10
def test_repeated_prefix_is_context_only_and_keeps_utf8_and_the_next_label():
    import random
    from songyan_omni.resegmentation import PieceRecovery

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    recovery = PieceRecovery(None, tok, .12)
    original = [9, 26, *[BYTE_OFFSET+b for b in "我用 Zoom".encode()], EOS_ID]
    for seed in range(15):
        seq, weights = original.copy(), [.12]*len(original)
        recovery.corrupt_prefix(seq, weights, 2, random.Random(seed))
        assert [k for k, w in zip(seq, weights) if w] == original
        inserted = [k for k, w in zip(seq, weights) if not w]
        assert bytes(k - BYTE_OFFSET for k in inserted).decode()
        assert weights[weights.index(0.) + len(inserted)] == 1.



@requires_tokenizer_v10
def test_retiring_pieces_preserves_transcripts_and_reaches_the_static_tokenizer():
    from types import SimpleNamespace

    from songyan_omni.resegmentation import PieceRecovery
    from songyan_omni.tokenizer import CHAR_START, PHONETIC_START, VOCAB_SIZE
    from songyan_omni.vocabulary_curriculum import VocabularyCurriculum, InterimVocabulary, leaf_order

    class Source:
        def tokenize(self, text):
            return ["abc", "ab", "!"]

    table = SongyanUnifiedTokenizer.load(TOKENIZER).id_to_bytes.copy()
    table[CHAR_START:PHONETIC_START] = [f"t{i}".encode() for i in range(PHONETIC_START - CHAR_START)]
    tok = SongyanUnifiedTokenizer(table, piece_costs=[10] * (PHONETIC_START - BYTE_OFFSET))
    rows = {c: BYTE_OFFSET + ord(c) for c in "abc!"}
    rows.update(ab=VOCAB_SIZE, abc=VOCAB_SIZE+1)
    parts = {rows["abc"]: (rows["ab"], rows["c"]), rows["ab"]: (rows["a"], rows["b"])}
    order = leaf_order(parts, set(parts), {rows["abc"]: 100, rows["ab"]: 1})
    assert order == [rows["abc"], rows["ab"]]
    schedule = VocabularyCurriculum(Source(), tok, .1, (order[::-1], rows, parts, [b"ab", b"abc"]),
                                    [(10, VOCAB_SIZE+1), (20, VOCAB_SIZE)], 42)
    model = SimpleNamespace(spec={"decoder": {}}, embed=torch.nn.Embedding(VOCAB_SIZE+2, 2))
    model.decoder = SimpleNamespace()
    text = "abcab!"
    for step in range(1, 22):
        schedule.begin_step(step)
        answer, weights = schedule.answer("en", text)
        assert max(answer) < model.embed.num_embeddings
        vocab = InterimVocabulary(tok, [part.hex() for part in schedule.remaining])
        assert vocab.decode(answer) == text
        if schedule.finish_step(model, step):
            model.embed = model.decoder.embed_tokens
            assert max(answer) < model.embed.num_embeddings
    assert model.embed.num_embeddings == VOCAB_SIZE
    assert (answer, weights) == PieceRecovery(Source(), tok, .1).answer("en", text)



def test_ffn_mask_protects_a_rare_task_and_ignores_padding():
    from torch import nn

    from songyan_omni.structured import TaskSensitivity, protected_channels

    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.down_proj = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        layer.mlp.down_proj.weight.copy_(torch.tensor([[1., 1., 0.], [0., 0., 1.]]))
    scores = TaskSensitivity([layer])
    energy, sensitivity = [], []
    try:
        for active in ([100., 10., 0.], [0., .1, 1.]):
            x = torch.tensor([[active, [0., 999., 0.]]], requires_grad=True)
            scores.batch(x, torch.tensor([0]))
            layer.mlp.down_proj(x).sum().backward()
            e, g = scores.finish_task()
            energy.append(e)
            sensitivity.append(g)
    finally:
        scores.close()
    for values in (energy, sensitivity):
        importance = torch.stack(values)
        assert importance.sum(0).topk(2).indices.tolist() == [[0, 1]]
        assert protected_channels(importance).topk(2).indices.sort().values.tolist() == [[0, 2]]



def test_asr_loss_ignores_duplicate_phonetic_and_format_rows():
    from songyan_omni.aligned import LANGUAGES, TRANSCRIPT, constrain_speech_logits

    languages = torch.tensor([v[0] for v in LANGUAGES.values()])
    lang = LANGUAGES["cmn"][0]
    text = torch.zeros(BYTE_OFFSET+4, dtype=torch.bool)
    text[[EOS_ID, BYTE_OFFSET, BYTE_OFFSET+1]] = True
    raw = torch.zeros(4, len(text)+1, requires_grad=True)
    with torch.no_grad():
        raw[0, BYTE_OFFSET] = raw[2, BYTE_OFFSET+2] = 100.
    logits = raw.clone()
    labels = torch.tensor([lang, TRANSCRIPT, BYTE_OFFSET, len(text)])
    trained = constrain_speech_logits(logits, labels, text, languages)
    assert trained.tolist() == [True, False, True, True]
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    torch.testing.assert_close(ce, torch.tensor([4., 1., 4., 4.]).log())
    ce.sum().backward()
    assert raw.grad[0, BYTE_OFFSET] == raw.grad[2, BYTE_OFFSET+2] == 0
    assert raw.grad[2, BYTE_OFFSET] < 0 and raw.grad[3, -1] < 0



def test_different_tokenizers_share_only_confirmed_lexical_boundaries():
    from songyan_omni.cross_tokenizer import canonical, common_starts

    words = ["看", "，", " Open", "AI", "吗", "？"]
    other = ["看", "▁", "OP", "EN", "AI", "吗"]
    left = [canonical(s) for s in words]
    right = [canonical(s) for s in other]
    assert list(common_starts(left, right)) == [(0, 0), (2, 2), (3, 4), (4, 5)]
    assert list(common_starts(left, ["看", None, "ai", "吗"])) == [(0, 0)]
    assert list(common_starts(left, ["看", "other", "吗"])) == [(0, 0), (2, 1)]


def test_wrong_teacher_and_nonmatching_positions_keep_the_label_gradient():
    from songyan_omni.cross_tokenizer import SpeechTargets, class_mass

    labels = torch.tensor([1, 2, 3])
    groups = torch.tensor([0, 1, 1, 2])
    raw = torch.zeros(3, 4, requires_grad=True)
    mass = class_mass(raw, groups, 3, 1.)
    torch.testing.assert_close(mass[0], torch.tensor([.25, .5, .25]))
    teacher = torch.tensor([[0., .9, .1], [0., 1., 0.]])
    soft = SpeechTargets(torch.tensor([0, 2]), teacher, groups, torch.tensor([1, 2]), 1.)
    base = torch.nn.functional.cross_entropy(raw, labels)
    ref, = torch.autograd.grad(base, raw)
    loss, ce, _, _ = soft.loss(raw, labels, .4)
    torch.testing.assert_close(ce, base.detach())
    loss.backward()
    torch.testing.assert_close(raw.grad[1:], ref[1:])
    assert raw.grad[0, 2] < ref[0, 2] and torch.isfinite(raw.grad).all()



@requires_tokenizer_v10
def test_language_routing_uses_both_sides_of_a_switch_and_never_crosses_rows():
    from songyan_omni.language_routing import language_targets, token_languages

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    types = token_languages(tok, "cpu")
    y = torch.tensor(tok.encode("看，a") + tok.encode("佢") + [EOS_ID])
    ix = torch.tensor([1, 2, 3, 7, 8])
    kinds, switches, soft = language_targets(types, ["cmn", "yue"], 5, ix, y)
    assert kinds.tolist() == [0, -1, 1, 2, -1]
    assert switches.tolist() == [False, False, True, False, False]
    assert soft.tolist() == [[1., 0., 0.], [0., 0., 0.], [.5, .5, 0.], [0., 0., 1.], [0., 0., 0.]]


@requires_tokenizer_v10
def test_specialized_pairs_learn_without_exposing_the_next_token_to_inference():
    from songyan_omni.language_routing import LanguageRouting, assign_pairs
    from songyan_omni.unified_moe import FineGrainedMoE

    loads = torch.tensor([[.5, 0, 0, .5, 0, 0, 0, 0], [0, .6, 0, 0, .4, 0, 0, 0],
                          [0, 0, .3, 0, 0, 0, .7, 0]])
    pairs = assign_pairs(loads)
    assert pairs == [0, 1, 2, 0, 1, 3, 2, 3]
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    guide = LanguageRouting(tok, [pairs], "cpu")
    labels = guide.targets(["en"], 3, torch.tensor([0]), torch.tensor(tok.encode("a")))
    layer = FineGrainedMoE(8, 8, 8, 8, 2).eval()
    x = torch.randn((1, 3, 8))
    a, _, _ = layer(x)
    b, _, loss = layer(x, router_group_targets=labels[0])
    torch.testing.assert_close(a, b)
    loss.backward()
    assert layer.router.weight.grad.abs().sum() > 0



@requires_tokenizer_v10
def test_shared_sound_forecast_handles_word_boundaries_and_contextual_pronunciation():
    from songyan_omni.forecast import PronunciationForecast
    from songyan_omni.pronunciation import Pronunciation

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    phones = Pronunciation(tok, TOKENIZER.parent)
    head = PronunciationForecast(phones, 8)
    row = tok.encode("银行")
    spelling = [*tok.encode(" "), *tok.encode("me"), *tok.encode("et")]
    examples = [([1, *row, *spelling, EOS_ID], 1), ([1, *tok.encode("你"), EOS_ID], 1)]
    ids, ix, labels = collate_text(examples, "cpu")
    y = head.targets(["cmn", "yue"], ids.size(1), ix, labels)
    assert y[1, 0] == phones.lookup[tok.pinyin_to_id["hang"]]
    assert y[2].tolist() == y[3].tolist() == [phones.lookup[phones.spelling["m"]], 5, 5, 20]
    assert y[-2, 0] == phones.lookup[tok.jyutping_to_id["nei"]]
    assert (y[-1] == -100).all() and (y[-3] == -100).all()
    states = torch.randn(len(labels), 8, requires_grad=True)
    sound, spelling_loss = head(states, y)
    (sound+spelling_loss).backward()
    assert torch.isfinite(states.grad).all() and states.grad[3].norm() > 0
    assert not states.grad[-1].count_nonzero()
    blank = head.targets(["silence"], 1, torch.tensor([0]), torch.tensor([EOS_ID]))
    assert sum(head(states[:1], blank)) == 0



def test_dual_readout_preserves_same_letter_distinctions_and_never_trains_the_teacher():
    from songyan_omni.cross_tokenizer import DualReadout, MatchedStates, class_mass

    # Two same-initial words had identical probability mass in the original interface.
    states = torch.tensor([[4., -4.], [-4., 4.]])
    coarse = class_mass(states, torch.tensor([1, 1]), 2, 1.)
    torch.testing.assert_close(coarse[0], coarse[1])
    head_t = torch.eye(2).requires_grad_()
    head_s = torch.tensor([[1., 0.], [0., 1.], [-1., -1.]], requires_grad=True)
    dual = DualReadout(2, 2)
    x = torch.tensor([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    dual.calibrate(x, x, .001)
    student = torch.zeros(3, 2, requires_grad=True)
    classes = torch.tensor([0, 1, 2])
    raw = torch.zeros(3, 3, requires_grad=True)
    matched = MatchedStates(torch.tensor([0, 1]), states, classes[:2])
    loss, ce, kl, weight = dual.loss(student, raw, classes, matched, head_s, head_t, .25, 1.)
    assert kl > 0 and loss > ce and torch.isclose(weight, torch.tensor(2./3))
    loss.backward()
    assert student.grad[0, 0] < 0 < student.grad[1, 0]
    assert student.grad[2].count_nonzero() == 0
    assert head_t.grad is None and head_s.grad is None
    assert dual.to_student.weight.grad.norm() > 0 and dual.to_teacher.bias.grad is not None



def test_wrong_reverse_readout_learns_without_overriding_a_valid_student_label():
    from songyan_omni.cross_tokenizer import DualReadout, MatchedStates

    dual = DualReadout(2, 2)
    with torch.no_grad():
        dual.to_student.weight.copy_(-torch.eye(2))
        dual.to_student.bias.zero_()
    matched = MatchedStates(torch.tensor([0]), torch.tensor([[1., -1.]]), torch.tensor([0]))
    raw = torch.tensor([[2., 0.]], requires_grad=True)
    loss, _, _, _ = dual.loss(torch.zeros_like(raw), raw, torch.tensor([0]), matched,
                              torch.eye(2), torch.eye(2), .4, 1.)
    loss.backward()
    torch.testing.assert_close(raw.grad, raw.detach().softmax(-1) - torch.tensor([[1., 0.]]))
    assert dual.to_student.bias.grad[0] < 0



def test_joint_expert_balance_matches_a_single_batch_in_both_orders():
    import copy

    torch.manual_seed(706)
    model = _small_model(False).train()
    speech = torch.tensor([[1, 6, 7, 8, 20, 311, 312, 313]])
    typing = torch.tensor([[1, 17, 101, 20, 580, 0, 0, 0], [1, 401, 311, 580, 0, 0, 0, 0]])

    @torch.no_grad()
    def train_step(batches):
        net = copy.deepcopy(model)
        for batch in batches:
            net(batch, valid=batch.ne(0), return_logits=False)
        net.update_moe_balance_biases()
        return torch.stack([layer.moe.expert_bias for layer in net.layers])

    expected = train_step([torch.cat((speech, typing))])
    assert expected.abs().sum() > 0
    torch.testing.assert_close(train_step([speech, typing]), expected)
    torch.testing.assert_close(train_step([typing, speech]), expected)


@requires_tokenizer_v10
def test_adaptive_gate_is_neutral_at_insertion_and_uses_no_reference_when_decoding():
    from songyan_omni.language_routing import LanguageSupervision

    torch.manual_seed(308)
    net = _small_model(False).eval()
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    ids = torch.tensor([[1, 20, *tok.encode("看a")]])
    expected = net(ids)["logits"].detach()
    net.add_language_gates(2)
    labels = LanguageSupervision(tok, "cpu").targets(
        ["cmn"], ids.size(1), torch.tensor([1, 2]), ids[0, 2:])
    out = net(ids, router_group_targets=labels)
    torch.testing.assert_close(out["logits"], expected)
    loss = out["router_prior_loss"] + out["logits"][0, -1, 110]
    opt = torch.optim.AdamW([layer.moe.language_gate.weight for layer in net.layers[-2:]], lr=.002)
    loss.backward()
    opt.step()
    with torch.no_grad():
        updated = net(ids, router_group_targets=labels)["logits"]
        assert not torch.allclose(updated, expected)
        cached = net(ids[:, :-1])["kv_caches"]
        last = net(ids[:, -1:], kv_caches=cached)["logits"]
        torch.testing.assert_close(last, updated[:, -1:], atol=1e-5, rtol=1e-4)



def test_gradual_depth_reduction_preserves_acoustic_taps_and_exported_audio():
    from types import SimpleNamespace
    from songyan_omni.encoder_depth import EncoderDepth

    torch.manual_seed(2026)
    model = SimpleNamespace(net=_small_model(), spec={"indices": [0, 3, 6, 7, 9]})
    model.net.cfg.audio_fusion_layers = (0, 2, 4)
    model.encoder = torch.nn.Module()
    model.encoder.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(5)])
    x = torch.randn(3, 4, 8)

    def run():
        state = x
        taps = []
        for i, layer in enumerate(model.encoder.layers):
            state = layer(state)
            if i in model.net.cfg.audio_fusion_layers:
                taps.append(state)
        return torch.stack(taps)

    full = run()
    transition = EncoderDepth(model, [3, 7])
    torch.testing.assert_close(run(), full)
    transition.set_progress(1, 2)
    middle = run()
    assert not torch.allclose(middle, full)
    transition.set_progress(2, 2)
    reduced = run()
    assert not torch.allclose(middle, reduced)
    transition.finish()
    assert model.spec["indices"] == [0, 6, 9]
    torch.testing.assert_close(run(), reduced)



def test_alternate_voices_preserve_sentence_source_and_duration_limit(tmp_path):
    import json
    from songyan_omni.unified_batches import AlternateReadings

    anchor = dict(source="cv:yue", text="你聽日得唔得閒呀", duration=2.5, member="anchor", lang="yue")
    other = dict(anchor, member="another", duration=3.5)
    readings = tmp_path/"voices.jsonl"
    readings.write_text(json.dumps(other))
    variants = AlternateReadings(readings, seed=42)
    segments = [dict(anchor, source="other"), dict(anchor, text="佢聽日得唔得閒呀"), anchor]
    variants.replace(segments, 9.5)
    assert [s["member"] for s in segments] == ["anchor", "anchor", "another"]
    assert [s["text"] for s in segments] == [anchor["text"], "佢聽日得唔得閒呀", anchor["text"]]
    again = [anchor]
    variants.replace(again, 5.)
    assert again == [anchor]
    variants.replace(again, 3.)
    assert again == [anchor]


def test_supplement_respects_language_and_recording_budget(tmp_path):
    import json
    from songyan_omni.unified_batches import MixedSpeechSupplement, csw_profile

    manifest = tmp_path/"accepted.jsonl"
    manifest.write_text(json.dumps(dict(text="看看新来的 manager", is_synth=True, is_csw=True,
                                        lang="cmn", duration=3.6)))
    pick = MixedSpeechSupplement(manifest, 1., seed=8)
    original = dict(text="换个 filter", lang="cmn", duration=3.1, is_csw=True, mix=csw_profile("换个 filter"))
    yue = dict(original, text="呢个 filter", lang="yue")
    pure = dict(original, text="换个滤镜", is_csw=False)
    segments = [yue, pure, original]
    dense = "那你看一下这个 pull request 什么时候能合进来"
    long_switch = [dict(original, text=dense, mix=csw_profile(dense))]
    pick.replace(long_switch, 11.)
    assert long_switch[0]["text"] == dense
    pick.replace(segments, 10.2)
    assert segments == [yue, pure, original]
    pick.replace(segments, 11.)
    assert [r["text"] for r in segments] == ["呢个 filter", "换个滤镜", "看看新来的 manager"]


def test_dialogue_events_are_not_recognized_english_words():
    from songyan_omni.golden import dialogue_transcript
    from songyan_omni.data_utils import tokenize_for_mer

    text = dialogue_transcript("先<FIL/>去<SPK/>图书馆<NON/>**<NPS/>")
    assert tokenize_for_mer(text) == list("先去图书馆")
    assert dialogue_transcript("go<FIL/>home") == "go home"
    assert dialogue_transcript("FIL 和 SPK") == "FIL 和 SPK"


def test_switch_panel_excludes_matching_keyboard_phrases_even_with_spacing_changes():
    from scripts.prepare_switch_panel import blocked_by_training

    clips = [dict(id="seen", text="做完 homework 一起去食堂吧"),
             dict(id="other", text="今天下午去食堂吃饭还是去书店")]
    exact, related, _ = blocked_by_training(clips, (), ["做完 Homework 一起去操场吧"])
    assert not exact
    assert related == {"seen"}


def test_ctc_frames_ignore_silence_and_padding_and_allow_a_switch_in_one_acoustic_state():
    from songyan_omni.acoustic_alignment import frame_languages, frame_language_loss

    # At 25 Hz the first phone is Mandarin, the second English. Both fall in
    # the same 80 ms state. The third state in the second row is only padding.
    labels = [[1, 2, 3], [3, 3], [], [1, 1, 1]]
    spikes = torch.tensor([[1, 2, 0, 0, 3, 0], [3, 0, 3, 0, 2, 1],
                           [0, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0]])
    ctc = (torch.nn.functional.one_hot(spikes, 4)*20.).requires_grad_()
    weights = frame_languages(ctc, [3, 2, 3, 2], labels, [-1, 0, 1, 2])
    expected = torch.tensor([[[1., 1., 0.], [0., 0., 0.], [0., 0., 1.]],
                             [[0., 0., 1.], [0., 0., 1.], [0., 0., 0.]]])
    torch.testing.assert_close(weights[:2], expected, atol=1.e-5, rtol=1.e-5)
    assert not weights[2:].any()
    scores = torch.zeros_like(weights, requires_grad=True)
    frame_language_loss(scores, weights).backward()
    assert ctc.grad is None and scores.grad[0, 0, 1] < 0 and scores.grad[0, 0, 2] > 0


def test_acoustic_experts_start_neutral_and_do_not_change_standalone_keyboard():
    from songyan_omni.unified_moe import AcousticExperts

    torch.manual_seed(41)
    net = _small_model().eval()
    taps = [torch.randn(1, 7, 32) for _ in range(2)]
    ids = torch.tensor([[1, 200, 701]])

    def read_audio():
        features, _ = net.audio_frontend(taps, net.embed_tokens.weight)
        return net(ids, audio_memory=net.audio_frontend.memory(features, [7]))["logits"]

    text = net(ids)["logits"].detach()
    speech = read_audio().detach()
    net.audio_frontend.experts = AcousticExperts(32, 8, net.cfg.d_model)
    value = read_audio()
    torch.testing.assert_close(value, speech)
    opt = torch.optim.AdamW(net.audio_frontend.experts.parameters(), lr=.01)
    (-value[0, -1, 302]).backward()
    opt.step()
    assert not torch.allclose(read_audio(), speech)
    torch.testing.assert_close(net(ids)["logits"], text)


@requires_tokenizer_v10
def test_shared_homophones_follow_the_input_language_and_skip_ambiguous_readings(tmp_path):
    import gzip
    from songyan_omni.pronunciation import HomophoneLoss, Pronunciation

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    for lexicon, rows in [
        ("v9_word_py", ["师\tshi", "十\tshi", "思\tsi", "行\txing", "形\txing", "银行\tyin hang"]),
        ("jyutping_lexicon", ["师\tsi", "思\tsi", "十\tsap"]),
    ]:
        with gzip.open(tmp_path / (lexicon + ".tsv.gz"), "wt") as out:
            out.writelines(line + "\t-1\n" for line in rows)
    objective = HomophoneLoss(Pronunciation(tok, tmp_path), "cpu")
    shi, ten, si, xing = tok.encode("师十思行")
    scores = torch.zeros(5, tok.vocab_size, requires_grad=True)
    with torch.no_grad():
        scores[:, [ten, shi, si]] = torch.tensor([3., 2., 1.])
    loss, hits, n = objective(scores, torch.tensor([shi, xing, EOS_ID, shi, shi]),
                              torch.tensor([2, 3, 4, 8, 16]), 7, ["cmn", "jp", "yue"])
    loss.backward()
    assert n == 3 and hits == 2
    assert scores.grad[0, ten] > 0 and scores.grad[0, si] == 0
    assert scores.grad[3, si] > 0 and scores.grad[3, ten] == 0
    assert scores.grad[1:3].count_nonzero() == 0
    empty, _, n = objective(scores[:1], torch.tensor([EOS_ID]), torch.tensor([3]), 4, ["en"])
    assert n == empty == 0



def test_distillation_stays_aligned_across_one_second_chunks_and_skips_padding():
    from songyan_omni.acoustic_transfer import AcousticTransfer, frame_pairs

    row, step, phase, t = frame_pairs([390, 14], torch.tensor([750, 26]), 0)
    assert t[row == 0].tolist() == list(range(750))
    assert t[row == 1].tolist() == list(range(26))
    assert step[:750:25].tolist() == [13*i for i in range(30)]
    assert phase[24:28].tolist() == [0, 0, 1, 0]
    _, step, phase, t = frame_pairs([27], torch.tensor([51]), -1)
    assert step[:2].tolist() == [0, 1] and phase[:2].tolist() == [1, 0]
    assert t.tolist() == list(range(51))
    frames = torch.randn(2, 30, 6, requires_grad=True)
    targets = torch.randn(2, 55, 8, requires_grad=True)
    head = torch.nn.Linear(8, 9)
    bridge = AcousticTransfer(6, 8, 0)
    loss, sim = bridge(frames, [27, 1], (targets, torch.tensor([51, 1])), head)
    loss.backward()
    assert torch.isfinite(sim) and frames.grad[0, 26].abs().sum() > 0
    assert frames.grad[0, 27:].count_nonzero() == frames.grad[1, 1:].count_nonzero() == 0
    assert targets.grad is None and head.weight.grad is None



def test_sequence_risk_uses_eos_and_reference_only_ce():
    from songyan_omni.sequence_risk import sequence_objectives

    # The reference and the alternative have identical total NLL only if EOS is counted.
    nll = torch.tensor([.1, .5, .2, .2, .2, .1, .7, .3, .5, .1, .7], requires_grad=True)
    path = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4])
    ce, risk, probability = sequence_objectives(nll, path, [2, 3], [0., .2, 0., .3, .6], 1.)
    torch.testing.assert_close(ce, torch.tensor(.35))
    torch.testing.assert_close(probability, torch.tensor((.5+1/3)/2))
    torch.testing.assert_close(risk, torch.tensor(.2))
    risk.backward()
    # Minimizing error pushes down the NLL of both references and raises it for worse paths.
    assert nll.grad[0] > 0 and nll.grad[5] > 0
    assert nll.grad[2] < 0 and nll.grad[9] < 0


def test_transcript_likelihood_sums_equivalent_endings_before_risk_temperature():
    from songyan_omni.sequence_risk import sequence_objectives

    # "好", "好。" and "号" have masses .1, .3 and .2. The second
    # recording has a single valid answer with probability .5.
    nll = -torch.tensor([.5, .2, .5, .6, .2, .5]).log()
    nll.requires_grad_()
    paths = torch.tensor([0, 0, 1, 1, 2, 3])
    ce, risk, match = sequence_objectives(nll, paths, [3, 1], [0, 0, 1, 0], 2., equivalent=True)
    torch.testing.assert_close(ce, -torch.tensor(.4*.5).log()/3)
    bad = torch.tensor(.2).sqrt()/torch.tensor([.1, .3, .2]).sqrt().sum()
    torch.testing.assert_close(risk, bad/2)
    torch.testing.assert_close(match, 1-bad/2)
    ce.backward()
    torch.testing.assert_close(nll.grad, torch.tensor([.25, .25, .75, .75, 0., 1.])/3)


def test_confident_wrong_transcript_still_gets_a_corrective_gradient():
    from songyan_omni.sequence_risk import sequence_objectives

    # Two valid endings compete with one confident error. The other
    # utterance has no lexical alternative and should contribute nothing.
    nll = torch.tensor([100., 100., 0., 4.], requires_grad=True)
    _, conditional, _ = sequence_objectives(nll, torch.arange(4), [3, 1], [0, 0, 1, 0], 1.,
                                             equivalent=True, conditional=True)
    conditional.backward()
    assert torch.isfinite(conditional)
    torch.testing.assert_close(nll.grad, torch.tensor([.25, .25, -.5, 0.]))


def test_speech_competitors_drop_equivalent_and_duplicate_spellings():
    from scripts.prepare_speech_competitors import competitors

    record = dict(lang="cmn", text="帮我试一下 API。")
    paths = [("幫我試一下 a p i", -1., 8), ("帮我试一下 APP！", -2., 8),
             ("帮我试一下 app", -3., 8), ("", -4., 0)]
    assert competitors(record, paths) == [("帮我试一下 APP！", 1/6)]


@requires_tokenizer_v10
def test_paired_keyboard_keeps_whole_transcripts_and_covers_final_and_double_typos():
    from scripts.build_typo_benchmark import QWERTY_NEIGHBORS, syllable_to_flypy
    from songyan_omni.paired_keys import PairedKeys
    from songyan_omni.pronunciation import Pronunciation

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    phones = Pronunciation(tok, TOKENIZER.parent)
    paired = PairedKeys(phones, syllable_to_flypy, QWERTY_NEIGHBORS, 807)
    record = dict(text="明天去银行。", lang="cmn", is_synth=False, is_csw=False)
    dropped = [dict(record, **extra) for extra in
               (dict(span=(0, 5)), dict(text_review="review"), dict(is_synth=True),
                dict(lang="yue"), dict(is_csw=True))]
    assert paired.batch([dropped], "cpu") is None
    rows, layouts = paired.examples([[record]] * 512)
    valid = {"full_pinyin": "mingtianquyinhang", "flypy": "mktmquybhh"}
    changed_end, double = set(), set()
    for (ids, start), layout in zip(rows, layouts, strict=True):
        assert ids[start:] == tok.encode("明天去银行", add_eos=True)
        raw = tok.decode(ids[4:start-1])
        clean = valid[layout]
        if len(raw) == len(clean):
            diffs = [i for i, (a, b) in enumerate(zip(raw, clean)) if a != b]
            if diffs == [len(clean)-1]:
                changed_end.add(layout)
            if len(diffs) == 2 and all(raw[i] in dict(QWERTY_NEIGHBORS[clean[i]]) for i in diffs):
                double.add(layout)
    assert changed_end == double == set(valid)


def test_augmented_boundaries_never_trim_a_spoken_sample_or_exceed_the_batch_limit():
    import random
    import numpy as np
    from songyan_omni.unified_batches import vary_boundaries

    wave = np.full(16000, .1, dtype=np.float32)
    rng = random.Random(810)
    placements = set()
    for _ in range(64):
        out = vary_boundaries(wave, .8, 1.125, rng)
        start = np.flatnonzero(out)[0]
        assert len(out) <= 18000
        np.testing.assert_array_equal(out[start:start+len(wave)], wave)
        placements.add((bool(start), len(out) > start+len(wave)))
    assert len(placements) == 4
    np.testing.assert_array_equal(vary_boundaries(wave, .8, 1., rng), wave)


def test_english_phone_ctc_separates_acronyms_and_skips_monolingual_chinese(tmp_path):
    from songyan_omni.sound_ctc import EnglishCTC

    dictionary = tmp_path / "cmudict.dict"
    dictionary.write_text("night N AY1 T\nknight N AY1 T\nus AH1 S\n")
    sound, letters = EnglishCTC(16, dictionary), EnglishCTC(16)
    assert sound.targets("今晚 night") == sound.targets("今晚 knight")
    assert letters.targets("今晚 night") != letters.targets("今晚 knight")
    assert sound.targets("US") != sound.targets("us")
    assert sound.targets("xyzo") == letters.targets("xyzo")
    frames = torch.randn(3, 8, 16, requires_grad=True)
    loss, n, skipped = sound(frames, [6, 4, 1], ["今晚 night", "明天见", "aaaaa"])
    assert (n, skipped) == (1, 1)
    loss.backward()
    assert torch.isfinite(frames.grad).all() and frames.grad[0, :6].norm() > 0
    assert not frames.grad[1:].count_nonzero() and not frames.grad[0, 6:].count_nonzero()


def test_attention_updates_fold_into_the_same_keyboard_and_audio_predictions():
    from songyan_omni.attention_adaptation import AttentionAdapters

    def read(m):
        ids = torch.tensor([[1, 43, 803, 661]])
        states = m.net.audio_frontend.memory(frames, [5])
        return torch.stack([m.net(ids, audio_memory=mem, return_logits=False)["hidden"] for mem in (None, states)])

    torch.manual_seed(93)
    frames = torch.randn(1, 5, 64)
    for bayes in (False, True):
        model, exported = torch.nn.Module(), torch.nn.Module()
        model.net, exported.net = _small_model().eval(), _small_model().eval()
        before = read(model).detach()
        updates = AttentionAdapters(model, 4, bayes)
        optimizer = torch.optim.AdamW(updates.parameters(), lr=.005)
        h = read(model)
        cost = h[..., 0].mean() + (.5*updates.divergence() if bayes else 0.)
        cost.backward()
        optimizer.step()
        updates.eval()
        after = read(model)
        assert all((a-b).norm() > 0 for a, b in zip(before, after))
        exported.load_state_dict(updates.merged(model))
        torch.testing.assert_close(read(exported), after, rtol=1e-4, atol=1e-5)


@requires_tokenizer_v10
def test_unfinished_byte_sequences_do_not_displace_real_keyboard_candidates(tmp_path):
    import gzip
    from scripts.eval_unified_correction import add_proposals, assemble
    from songyan_omni.data_utils import VerifiedPhoneticViterbi

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    bad = tok.decode([BYTE_OFFSET + 0xff] * 47)
    path = tmp_path / "lexicon.gz"
    with gzip.open(path, "wt") as f:
        f.write("快递\tkuai di\t-1\n")
    lex = VerifiedPhoneticViterbi.from_tsv(path, frozenset(tok.pinyin_to_id))
    record = dict(keys="kuaidi", layout="full_pinyin", id="a", candidates=["快递"])
    row = assemble(record, record)
    row.update(direct=bad, beam=[bad, "坏"+bad, "会计"])
    add_proposals(row, lex, {})
    assert [p["text"] for p in row["proposals"]] == ["快递", "会计"]


@requires_tokenizer_v10
def test_acoustic_word_does_not_change_how_ime_keys_are_split(tmp_path):
    from songyan_omni.acoustic_vocabulary import collapse_path, fit_vocabulary, readout_rows, source_pieces

    old = SongyanUnifiedTokenizer.load(TOKENIZER)
    labels = ["<unk>", "▁review", "gan", "改", "<|Speech|>"]
    pieces = source_pieces(labels)
    uses = [1] * old.vocab_size
    for i in old.encode_keys("gan"):
        uses[i] += 20
    counts = dict(typing=uses, speech=[0, 400, 10, 40, 0])
    new = fit_vocabulary(old, pieces, counts, 1., mixed=True, cover=True)
    path = tmp_path / "mixed.json"
    new.save(path)
    new = SongyanUnifiedTokenizer.load(path)
    assert new.encode_keys("gan") == old.encode_keys("gan")
    assert len(new.encode("gan")) == 1
    slots = [i for _, i in readout_rows(new, pieces)]
    assert new.decode(collapse_path([0, 3, 3, 0, 3, 1, 1], slots)) == "改改 review"
    assert new.decode(new.encode("改改 review")) == "改改 review"


@requires_tokenizer_v10
def test_speech_refinement_keeps_original_logits_until_trained_and_learns_a_switch():
    from songyan_omni.ctc_refinement import SpeechRefiner, correction_loss, frame_targets
    from songyan_omni.mobile import MobileModel

    torch.manual_seed(19)
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    keyboard = MobileModel(_small_model(False).cfg, tok).eval()
    refiner = SpeechRefiner(64, acoustic=16, rank=8)
    ids = torch.tensor([15, *tok.encode("请"), *tok.encode("go"), *tok.encode("好")])
    weights = torch.randn(len(ids), 16)
    frames, queries = torch.randn(2, 6, 16), torch.randn(2, 4, 16)
    sizes = [5, 4]
    raw = frames @ weights.T
    adjusted, voiced, language, _ = refiner(keyboard, frames, queries, sizes, ids, raw)
    torch.testing.assert_close(adjusted, frames)
    labels = [[1, 2], []]
    lookup = torch.tensor([-1, 0, 1, 0])
    targets = frame_targets(raw, sizes, labels, lookup, ["yue", "silence"])
    assert targets[0, :, 2].sum() > .9 and targets[0, :, 1].sum() > .9
    assert targets[0, 5:].sum() == 0 and targets[1].sum() == 0
    loss = correction_loss(adjusted @ weights.T, labels, sizes)
    opt = torch.optim.AdamW(refiner.parameters(), lr=1.e-4)
    loss.backward()
    opt.step()
    new, _, _, _ = refiner(keyboard, frames, queries, sizes, ids, raw)
    assert correction_loss(new @ weights.T, labels, sizes) < loss.detach()


def test_ctc_prefix_scores_sum_each_repeated_alignment_once():
    import math
    from collections import defaultdict
    from itertools import product, groupby

    from songyan_omni.ctc_beam import prefix_beam

    frames = [[.1, .8, .1], [.6, .3, .1], [.1, .7, .2]]
    expected = defaultdict(float)
    for path in product(range(3), repeat=3):
        text = tuple(k for k, _ in groupby(path) if k)
        expected[text] += math.prod(row[i] for row, i in zip(frames, path, strict=True))
    sparse = [(math.log(a), [(1, math.log(b)), (2, math.log(c))]) for a, b, c in frames]
    found = prefix_beam(sparse, 32)
    assert [k for k, _ in found][0] == max(expected, key=expected.get)
    assert len(found) == len(expected)
    for text, value in found:
        assert math.isclose(math.exp(value), expected[text])


def test_standalone_word_boundary_is_not_a_ctc_blank():
    from songyan_omni.ctc_equivalence import EquivalentCTC, spelling
    from songyan_omni.acoustic_deliberation import edit_targets

    parts = ["", "a", " ", "way", "."]
    aliases = EquivalentCTC(parts, "cpu")
    assert aliases.targets([1, 2, 3, 4]) != aliases.targets([1, 3])
    scores = aliases.merge(torch.eye(len(parts)) * 20)
    assert scores.argmax(-1).tolist() == [0, *aliases.targets([1, 2, 3]), 0]
    actions, words = edit_targets([1, 3], [1, 2, 3], list(map(spelling, parts)))
    assert actions[1][1] == 2 and words[1][1] == 2


def test_cantonese_and_english_can_keep_their_surface_forms_during_ctc_training():
    from songyan_omni.ctc_equivalence import EquivalentCTC
    from songyan_omni.ctc_refinement import correction_loss

    aliases = EquivalentCTC(["", "聽", "听", " or", " Or", "or", "。"], "cpu")
    seq = aliases.targets([1, 4, 6])
    assert seq == aliases.targets([2, 3])
    assert seq != aliases.targets([2, 5])
    torch.manual_seed(54)
    logits = torch.randn(2, 2, 7, requires_grad=True)
    loss = correction_loss(logits, [seq, []], [2, 2], aliases)
    p = logits.softmax(-1)
    expected = p[0, 0, [1, 2]].sum() * p[0, 1, [3, 4]].sum() * p[1, :, 0].prod()
    torch.testing.assert_close(loss, -expected.log()/8)
    loss.backward()
    assert logits.grad[0, 0, 1] < 0 and logits.grad[0, 0, 2] < 0
    assert logits.grad[1, :, 6].min() > 0



def test_utterance_prompt_ignores_padded_frames_and_allows_in_sentence_switches():
    from songyan_omni.prompt_router import PromptRouter, route_label

    model = PromptRouter(8, 12)
    x = torch.randn(2, 11, 8)
    lengths = torch.tensor([5, 11])
    labels = torch.tensor([route_label("我用 Android", "cmn"), route_label("我哋聽日見", "yue")])
    assert labels.tolist() == [0, 3]
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    loss = torch.nn.functional.cross_entropy(model(x, lengths), labels)
    loss.backward()
    opt.step()
    trained = model(x, lengths)
    assert torch.nn.functional.cross_entropy(trained, labels) < loss.detach()
    torch.testing.assert_close(trained[:1], model(x[:1, :5], lengths[:1]))



def test_frame_teacher_ignores_blank_and_an_incorrect_teacher_choice():
    from songyan_omni.ctc_teacher import conditional_kl

    acoustic = torch.tensor([[46., 1., 2., 1.], [-10., 4., 0., 2.]], requires_grad=True)
    pmf = torch.tensor([[0., .9, .1], [0., 0., 1.]])
    # Two different pieces have the same first letter. Blank is not a competing letter.
    loss, trust = conditional_kl(acoustic, pmf, torch.tensor([0, 1, 2, 1]), torch.tensor([1, 1]), 1.)
    assert trust.item() == .5
    loss.backward()
    assert acoustic.grad[0, 0] == 0 and acoustic.grad[0, 1] < 0 and acoustic.grad[0, 3] < 0
    assert acoustic.grad[0, 2] > 0 and torch.count_nonzero(acoustic.grad[1]) == 0



def test_ctc_edit_choices_compare_words_after_repeat_collapse_and_keep_confident_audio():
    from songyan_omni.ctc_choices import constrain, edit_choices, minimum_edit_loss

    words = ["", " major", "or", "我", " majorly", "好"]
    choices = [[0, 1], [0, 2, 1]]
    scores = [[-20., 8.], [3., 3.3, 2.7]]
    # "major" + blank and a repeated "major" both decode to "major".
    assert list(edit_choices("major", words, choices, scores)) == [(1, [True]*3, [True, False, True])]
    source = torch.tensor([[[-20., 8., -6., -7., -8., -9.], [3., 2.7, 3.3, -5., -6., -7.]]])
    train = source.clone().requires_grad_()
    loss = minimum_edit_loss(source, train, words, ["major"], [2])
    loss.backward()
    assert train.grad[0, 1, 2] > 0 and train.grad[0, 1, 0] < 0
    changed = source.clone()
    changed[0, :, 5] += 200
    changed[0, 1, 2] -= 4
    assert constrain(source, changed).argmax(-1).tolist() == [[1, 0]]



def test_pause_search_keeps_repeats_and_word_spaces():
    from songyan_omni.ctc_beam import block_candidates
    from eval_ctc_blocks import windows

    piece = ["", "go", " home"]
    emit = (-6., [(1, 0.)])
    blank = (9., [(1, 0.)])
    end = (-6., [(2, 0.)])
    rows = block_candidates([emit, blank, emit, end], lambda ids: "".join(piece[i] for i in ids), 1, 1)
    assert len(rows) == 2
    assert [row[0][2] for row in windows(rows, 20)] == ["gogo home", "gogo home"]
    together = block_candidates([emit, emit, emit, end], lambda ids: "".join(piece[i] for i in ids), 1, 1)
    assert len(together) == 1
    assert list(together[0]) == ["go home"]


def test_acoustic_retry_leaves_ambiguous_and_english_clips_on_auto():
    from songyan_omni.acoustic_prompt import dominant_language

    observed = torch.zeros(5, 5, 2)
    observed[:, 0] = torch.tensor([[1., 0.], [.4, .51], [0., .1], [0., .1], [0., .9]])
    observed[:, 4] = torch.tensor([[0., 0.], [0., 0.], [1., 0.], [0., .7], [0., 0.]])
    probe = torch.cat([torch.eye(4), torch.zeros(1, 4)])
    assert dominant_language(observed, probe).tolist() == [0, 0, 0, 3, 1]


def test_ctc_block_training_uses_reference_edits_and_ignores_ties():
    from prepare_ctc_ranking import preferences

    blocks = [{"请登录": 0., "请登入": -.5}, {" easy": 0., " EZ": -.4, " ez": -.6}]
    pairs = list(preferences("请登录 EZ", blocks, 18))
    assert pairs[0][0][2] == 0 and pairs[0][1][2] == 1
    assert [cost for _, _, cost in pairs[1]] == [1, 0, 0]
    assert not list(preferences("ok", [{"OK": 0., "ok": -1.}], 18))


def test_ctc_duplicate_paths_can_change_which_word_needs_correction():
    from prepare_ctc_ranking import mobile_blocks, preferences

    # Two segmentations of the same English word together beat the previous winner.
    pieces = {1: "小", 2: "米", 3: " me", 4: " m", 5: "e"}
    choices = [[([1, 2], 0.), ([1, 3], -.2), ([1, 4, 5], -.4)]]
    blocks = list(mobile_blocks(choices, lambda ids: "".join(pieces[i] for i in ids)))
    pairs = list(preferences("小米", blocks, 18))
    assert [(word, cost) for word, _, cost in pairs[0]] == [("小 me", 1), ("小米", 0)]


@requires_tokenizer_v10
def test_ctc_shared_update_matches_folded_keyboard_without_audio():
    from songyan_omni.ctc_ranking import merge_keyboard, shared_updates
    from songyan_omni.mobile import MobileModel

    torch.manual_seed(411)
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    cfg = _small_model(False).cfg
    active = MobileModel(cfg, tok).eval()
    frozen = MobileModel(cfg, tok).eval()
    frozen.load_state_dict(active.state_dict())
    params = shared_updates(active, 4)
    seq = torch.tensor([[1, 13, 701, 102, 15], [1, 121, 43, 900, 33]])
    initial = frozen.net(seq)["logits"]
    torch.testing.assert_close(active.net(seq)["logits"], initial)
    optimizer = torch.optim.SGD(params.parameters(), lr=.05)
    active.net(seq)["logits"][..., 123].mean().backward()
    optimizer.step()
    with torch.no_grad():
        updated = active.net(seq)["logits"]
        assert not torch.allclose(initial, updated)
        saved = dict(spec=frozen.spec, model=frozen.state_dict())
        merge_keyboard(saved, dict(spec=params.spec, model=params.state_dict()))
        frozen.load_state_dict(saved["model"])
        torch.testing.assert_close(updated, frozen.net(seq)["logits"], atol=2e-5, rtol=2e-4)


def test_ctc_ranking_learns_all_equally_good_paths_without_penalizing_token_splits():
    from songyan_omni.ctc_ranking import list_loss

    values = torch.tensor([-4., -1., -3., -4., -3., -3.], requires_grad=True)
    positions = torch.tensor([0, 1, 1, 2, 3, 4])
    loss = list_loss(values, positions, [3, 2], [0.]*5, [0, 0, 1, 1, 0], .2, 0.)
    loss.backward()
    assert values.grad[0] < 0 and values.grad[3] > 0
    torch.testing.assert_close(values.grad[0], values.grad[1])
    torch.testing.assert_close(values.grad[1], values.grad[2])
    assert values.grad[4] > 0 and values.grad[5] < 0


def test_calibration_excludes_sentences_too_long_for_the_recording():
    from prepare_speech_validation import usable_duration

    assert usable_duration("帮我开灯", "cmn", 1.8)
    assert usable_duration("open the door", "en", 1.8)
    assert not usable_duration("周末如果不下雨我们一起去看看家附近新开的那家书店吧", "cmn", 1.8)


@requires_tokenizer_v10
def test_audio_verifier_starts_at_keyboard_score_and_does_not_learn_from_wrong_teacher():
    import numpy as np
    from eval_unified_typing import rank
    from songyan_omni.mobile import MobileModel
    from songyan_omni.segment_choices import window_tokens
    from songyan_omni.segment_ranker import SegmentRanker, collate, evidence, objective

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    keyboard = MobileModel(_small_model().cfg, tok).eval()
    variants = []
    texts = []
    for i, part in enumerate((" API", " APP", "")):
        ids, start, end = window_tokens(tok, "用", part, " 登录")
        texts.append(("", "用"+part+" 登录"))
        variants.append(dict(tokens=ids, lo=start, hi=end, score=-float(i),
                             teacher=40. if i == 1 else 0., cost=int(i != 0)))
    data = collate([("csw", np.ones((3, 512)), variants)], torch.device("cpu"))
    seen = evidence(keyboard, data, .1, 8.)
    change, _, _ = SegmentRanker(keyboard.net.cfg.d_model)(data, seen)
    original, _, _ = rank(keyboard, tok, texts, 3)
    expected = torch.tensor([r["score"] + .1*(v+8*len(r["tokens"])) for r, v in zip(variants, original)])
    torch.testing.assert_close(seen["base"] + change, expected)
    scores = torch.zeros(3, requires_grad=True)
    objective(scores, data, kd=1.)[0].backward()
    assert scores.grad[0] < 0 < scores.grad[1]


@requires_tokenizer_v10
def test_segment_boundaries_match_repeated_words_and_blank_paths():
    from songyan_omni.segment_choices import spans

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    word = tok.encode("好")
    assert len(word) == 1
    frames = [(-6., [(word[0], 0.)]), (9., [(word[0], 0.)]), (-6., [(word[0], 0.)])]
    groups = list(spans(tok, frames, minimum=1))
    assert [indices for indices, _ in groups] == [[0], [2]]
    assert [row[0][1] for _, row in groups] == ["好好", "好好"]
    assert all(any(not word for word, _, _ in row) for _, row in groups)
    assert all(len(v["tokens"]) >= v["hi"] >= v["lo"] for _, row in groups for _, _, v in row)


def test_keyboard_ranking_does_not_replace_a_whole_phrase_with_its_first_word():
    from fit_ime_ranker import features, predict

    from eval_unified_correction import key_distance

    keys = "mwciwoddduuu"
    row = dict(keys=keys, exact=[], fuzzy=[], direct="", initial="每次", proposals=[
        dict(text="每次", distance=key_distance(keys, "mwci"), rank=0, lm=-9.),
        dict(text="每次我都读书", distance=0., rank=1, lm=-22.),
    ])
    params = dict.fromkeys(features(row, row["proposals"][0]), 0.)
    params.update(language_sum=10., edit=-2.)
    assert predict(row, params) == "每次我都读书"

def test_acoustic_language_routing_preserves_timing_and_punctuation():
    from songyan_omni.frame_route import alternatives, choose

    labels = torch.tensor([-1, 0, 1, -1])
    # A near homophone, silence, punctuation and a clear Han syllable.
    acoustic = torch.tensor([[[0., 5., 4.75, 0.], [5., 1., 0., 1.],
                              [0., 1., 2., 4.], [0., 10., .5, 0.]]])
    candidates = alternatives(acoustic, labels)
    en = torch.tensor([0., 8., 0.]).expand(1, 4, 3)
    assert choose(candidates, en, scale=0.).tolist() == [[1, 0, 3, 1]]
    assert choose(candidates, en, scale=.5, threshold=1.).tolist() == [[2, 0, 3, 1]]
    yue = torch.tensor([0., 0., 8.]).expand(1, 4, 3)
    assert choose(candidates, yue, scale=.5, threshold=1.).tolist() == [[1, 0, 3, 1]]


def test_language_predictions_ignore_padding_on_short_utterances():
    from songyan_omni.frame_route import FrameRoute

    model = FrameRoute((12,), width=8).eval()
    x = torch.randn(2, 11, 512)
    single = model({12:x[:1, :4]}, [4])
    batch = model({12:x}, [4,11])
    torch.testing.assert_close(single[0], batch[0, :4], atol=1.e-5, rtol=0.)


def test_replace_a_whole_ctc_event_without_inserting_the_old_word():
    from songyan_omni.spike_ranker import contextual_path, events

    ids = torch.tensor([[0,1,1,0,1,2,0]])
    raw = torch.nn.functional.one_hot(ids,3).float()
    row,t,prefix,words = events(raw,[7])
    assert (words.tolist(), prefix.tolist()) == ([1,1,2], [0,1,2])
    data = dict(row=row[:1], time=t[:1], ids=torch.tensor([[1,2]]), scores=torch.tensor([[0.,-.2]]))
    assert contextual_path(raw,data,torch.tensor([[0.,1.]])).tolist() == [[0,2,2,0,1,2,0]]


def test_context_terms_follow_sound_and_do_not_invent_absent_words():
    from songyan_omni.context_words import Readings, apply
    matcher = Readings({"松":"song","送":"song","烟":"yan","盐":"yan"}, {})
    text = "用送盐写字，切回 Python。"
    names = ["松烟", "Python", "人工智能"]
    assert apply(text, matcher.matches(text, names), .24) == "用松烟写字，切回 Python。"
    assert apply(text, matcher.matches(text, names[1:]), .24) == text



def test_folded_acoustic_updates_match_live_projections_and_leave_unselected_layers_alone():
    from copy import deepcopy
    from songyan_omni.attention_adaptation import AttentionAdapters, acoustic_layers, fold_acoustic

    def block():
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.linear_q_k_v = torch.nn.Linear(6, 18)
        layer.self_attn.linear_out = torch.nn.Linear(6, 6)
        return layer

    def read(encoder):
        outputs = []
        for group in (encoder.encoders0, encoder.encoders, encoder.tp_encoders):
            for layer in group:
                attn = layer.self_attn
                heads = attn.linear_q_k_v(x).unflatten(-1, (3, 6))
                outputs.append(attn.linear_out(heads.sum(-2)))
        return torch.stack(outputs)

    torch.manual_seed(242)
    base = torch.nn.Module()
    base.encoder = torch.nn.Module()
    base.encoder.encoders0 = torch.nn.ModuleList([block()])
    base.encoder.encoders = torch.nn.ModuleList([block(), block()])
    base.encoder.tp_encoders = torch.nn.ModuleList([block()])
    saved = deepcopy(base)
    x = torch.randn(4, 8, 6)
    initial = read(base.encoder)
    updates = AttentionAdapters(base.encoder, 2, False, paths=acoustic_layers(base.encoder, [2, 4]))
    torch.testing.assert_close(read(base.encoder), initial)
    optimizer = torch.optim.AdamW(updates.parameters(), lr=.02)
    read(base.encoder).square().mean().backward()
    optimizer.step()
    fold_acoustic(saved.state_dict(), dict(adapter=updates.state_dict(), paths=updates.paths), prefix="encoder.")
    after = read(saved.encoder)
    torch.testing.assert_close(read(base.encoder), after)
    torch.testing.assert_close(after[::2], initial[::2])
    assert ((after[1::2]-initial[1::2]).flatten(1).norm(dim=1) > 0).all()


def test_bilingual_passages_keep_the_original_context_and_only_redistribute_frame_weight():
    from songyan_omni.frame_route import focus_passages
    from songyan_omni.unified_batches import switch_window

    row = dict(text="等一下我在开 team meeting 晚点回来", member="r1", duration=5., is_csw=True)
    meta = dict(member="r1", start=32000, end=48000, samples=80000,
                left=row["text"].index("开"), right=row["text"].index("晚"))
    period = switch_window(row, meta)
    assert period["text"] == row["text"] and period["duration"] == row["duration"]
    assert period["focus_mix"][:2] == (3, 2)
    target = torch.zeros(2, 5, 3)
    target[:, :, 0] = 1
    target[:, 2, :] = torch.tensor([0., 1., 0.])
    changed = focus_passages(target, [period["focus"], None], [5, 5], [80000,80000])
    torch.testing.assert_close(target.sum((1,2)), changed.sum((1,2)))
    torch.testing.assert_close(changed[1], target[1])
    assert changed[0, 2, 1] > 4. and changed[0, 0, 0] > 0


def test_switch_boundaries_never_split_an_english_word_or_silently_skip_an_unknown():
    from prepare_switch_windows import boundaries
    text = "今天做 code review 了吗"
    units, cuts = boundaries(text, ["今","天","做","co","de","re","view","了","吗"])
    assert [u.group() for u in units[3:5]] == ["code", "review"]
    assert cuts[3:6] == [3, 5, 7]
    assert boundaries(text, ["今","天","做","code","了","吗"]) == ([], [])


def test_spoken_word_starts_preserve_english_phrases_and_acronyms():
    from songyan_omni.ctc_equivalence import spoken_word_starts
    from songyan_omni.data_utils import tokenize_for_mer

    mixed = "帮我用Zoom开会，OpenAI 说it's time。再看一下 Wi-Fi 和3D"
    heard = spoken_word_starts(mixed)
    assert heard == "帮我用 zoom开会， openai 说 it's time。再看一下 wi-fi 和3d"
    assert tokenize_for_mer(heard) == tokenize_for_mer(mixed)



def test_different_word_boundaries_keep_shared_suffix_and_zero_width_deletions():
    from songyan_omni.contrast_features import differing_bounds

    # The first group replaces one symbol with two, the second drops the first word.
    symbols = torch.tensor([[5, 6, 7, 0], [5, 8, 9, 7], [8, 9, 9, 0], [9, 9, 0, 0]])
    left, right = differing_bounds(symbols, torch.tensor([3, 4, 3, 2]), torch.tensor([0, 0, 2, 2]))
    assert left.tolist() == [3, 1, 3, 0]
    assert right.tolist() == [3, 3, 3, 0]



def test_two_recordings_can_score_the_same_ctc_choices_with_repeats_and_silence():
    from songyan_omni.ctc_beam import path_likelihoods

    x = torch.randn(2, 8, 13, generator=torch.Generator().manual_seed(207))
    paths = [(9, 3, 9), (5, 5), (), (3, 9, 3, 3)]
    owners, sizes = [1, 0, 1, 0], [7, 8]
    actual = path_likelihoods(x, sizes, owners, paths)
    for n, (k, p) in enumerate(zip(owners, paths, strict=True)):
        ref = torch.nn.functional.ctc_loss(x[k].log_softmax(-1), torch.tensor(p, dtype=torch.long),
                                           torch.tensor(sizes[k]), torch.tensor(len(p)), reduction="sum")
        torch.testing.assert_close(actual[n], -ref)



def test_calibrated_projection_preserves_correlated_speech_features_across_blocks():
    from songyan_omni.acoustic_quant import calibrated_rows

    rng = torch.Generator().manual_seed(7645)
    weights = torch.randn(2, 24, 85, generator=rng)
    inputs = torch.randn(2, 85, 256, generator=rng)
    # The second block can compensate for rounding channels from the first.
    inputs[:, :16] += 4 * inputs[:, 69:85]
    scale = weights.abs().amax(-1, keepdim=True) / 31
    rounded = torch.round(weights / scale) * scale
    gram = inputs @ inputs.transpose(1, 2)
    calibrated = calibrated_rows(weights, gram, bits=6)
    error = (calibrated - weights) @ inputs
    assert error.square().mean() < ((rounded - weights) @ inputs).square().mean()
    torch.testing.assert_close((calibrated / scale).round() * scale, calibrated)


def test_teacher_alignment_interpolates_frame_centers_without_reading_padding():
    from train_long_speech import teacher_pairs

    teacher = torch.tensor([[0., 1., 2.], [5., 6., float("nan")]])
    row, frame, left, right, alpha = teacher_pairs([5, 2], torch.tensor([3, 2]))
    transfer = torch.lerp(teacher[row, left], teacher[row, right], alpha.flatten())
    student = torch.full((2, 5), float("nan"))
    student[row, frame] = transfer
    torch.testing.assert_close(student[0], torch.tensor([0., .625, 1.375, 2., 2.]))
    torch.testing.assert_close(student[1, :2], torch.tensor([5., 5.625]))
    assert student[1, 2:].isnan().all()


def test_speech_edits_can_restore_two_leading_words_and_remove_a_duplicate():
    from songyan_omni.acoustic_deliberation import apply_edits, edit_targets

    source, reference = [1, 2, 2, 3], [4, 5, 1, 2, 3]
    actions, targets = edit_targets(source, reference, ["", "市", "中", "心", "到", "达"])
    confidence = [[float(k > 0) for k in row] for row in actions]
    words = [[max(0, word) for word in row] for row in targets]
    assert apply_edits(source, confidence, words, .5) == reference


def test_homophone_choice_does_not_observe_the_current_spelling():
    from songyan_omni.phone_context import PhoneContext

    with torch.random.fork_rng():
        torch.manual_seed(853)
        model = PhoneContext(torch.randn(13, 16), width=8, depth=2)
    lines = torch.tensor([[1, 5, 7, 8, 4], [1, 5, 9, 8, 4]])
    readings = torch.tensor([[1, 5, 6, 8, 4]]).expand_as(lines)
    choices = torch.tensor([7, 9]).expand(2, 5, 2)
    score = model(lines, readings, choices)
    torch.testing.assert_close(score[0, 2], score[1, 2])
    assert not torch.allclose(score[0, 1], score[1, 1])
    assert not torch.allclose(score[0, 3], score[1, 3])


def test_transfer_to_slower_speech_decoder_keeps_short_clip_boundaries():
    from songyan_omni.speech_bridge import at_decoder_rate, frame_transfer

    frames = torch.tensor([[0., 3., 6., 9., 12.], [0., 3., 6., float("nan"), float("nan")]])
    actual = at_decoder_rate(frames.unsqueeze(-1), [5, 3], 4).squeeze(-1)
    torch.testing.assert_close(actual, torch.tensor([[0., 4., 8., 12.], [0., 4., 6., 6.]]))
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    truth = torch.tensor([[0., 4., 8., 12.], [0., 4., -2., -3.]])
    assert frame_transfer(actual[..., None], truth[..., None], mask) == 0


def test_restored_training_audio_uses_real_offsets_after_reencoding(tmp_path):
    import io
    import tarfile
    import numpy as np
    import pytest
    import soundfile as sf
    from recover_speech_offsets import restore_archive
    from songyan_omni.unified_batches import read_record

    folder = tmp_path/"real_shards"
    folder.mkdir()
    path = folder/"sample.tar"
    wave = .1*np.sin(np.arange(16000)*.14)
    contents = io.BytesIO()
    sf.write(contents, wave, 16000, format="FLAC")
    with tarfile.open(path, "w") as pack:
        for name, blob in [("ignored.json", b"{}"), ("recording.flac", contents.getvalue())]:
            header = tarfile.TarInfo(name)
            header.size = len(blob)
            pack.addfile(header, io.BytesIO(blob))
    label = {"tar":path.name,"member":"recording.ogg","duration":1.,"offset":512,"size":123}
    restored, = restore_archive(path,[label])
    np.testing.assert_allclose(read_record(tmp_path,restored),wave,atol=2.e-5)
    with pytest.raises(ValueError):
        list(restore_archive(path,[dict(label,duration=2.)]))
    with pytest.raises(ValueError):
        list(restore_archive(path,[dict(label,member="absent.ogg")]))


def test_restore_training_narration_keeps_the_original_validation_set(tmp_path):
    import io
    import json
    import tarfile
    from types import SimpleNamespace

    import numpy as np
    import soundfile as sf
    from index_narration import index

    base, audio, out = [tmp_path/name for name in ("base", "audio", "out")]
    (base/"real_shards").mkdir(parents=True)
    (base/"speech.json").write_text(json.dumps(dict(groups={}, hours={}, counts={}, shards={},
                                                    dev={"en": 1}, weights={"en": .4, "cmn": .6})))
    (base/"train.jsonl").write_text("")
    (base/"dev.jsonl").write_text('{"text":"a different line"}\n')
    audio.mkdir()
    sample = io.BytesIO()
    sf.write(sample, np.sin(np.arange(16000)*.11), 16000, format="FLAC")
    path = audio/"train_00.tar"
    with tarfile.open(path, "w") as pack:
        rows = []
        for lang, text in [("en", "new article"), ("cmn", "第一篇文章")]:
            header = tarfile.TarInfo(lang+".flac")
            header.size = len(sample.getvalue())
            rows.append(dict(tar=path.name, member=header.name, size=header.size, offset=pack.offset+512,
                             text=text, lang=lang, source="reading", edition=lang, id=1, voice=lang, duration=1.))
            pack.addfile(header, io.BytesIO(sample.getvalue()))
        data = "\n".join(map(json.dumps, rows)).encode()
        header = tarfile.TarInfo("rows.jsonl")
        header.size = len(data)
        pack.addfile(header, io.BytesIO(data))
    index(SimpleNamespace(base=base, audio=audio, out=out, fraction=.5, train_only=True))
    assert (out/"dev.jsonl").read_text() == (base/"dev.jsonl").read_text()
    assert [json.loads(x)["text"] for x in (out/"train.jsonl").read_text().splitlines()] == ["new article", "第一篇文章"]
    assert json.loads((out/"speech.json").read_text())["weights"] == {
        "en": .2, "cmn": .3, "narrated_en": .2, "narrated_cmn": .3}


@requires_tokenizer_v10
def test_speech_alphabet_preserves_word_boundaries_and_key_ids(tmp_path):
    import numpy as np
    from songyan_omni.aed_transfer import printable_symbols, union_table
    from songyan_omni.tokenizer import CHAR_START

    pieces = SongyanUnifiedTokenizer.load(TOKENIZER).id_to_bytes.copy()
    pieces[CHAR_START:CHAR_START+3] = [b"zhong", b" former", b" latter"]
    original = SongyanUnifiedTokenizer(pieces, mixed_text=True, text_only_ascii=[CHAR_START+1,CHAR_START+2])
    path = tmp_path / "dict.txt"
    path.write_text("<eos> 4\n▁OUTPUTNEW 5\nZHONG 6\n<sil> 7\n")
    counts = np.zeros(len(pieces), dtype=np.int64)
    counts[CHAR_START+1] = 17
    tok, _, ids, _ = union_table(original, printable_symbols(path), counts)
    assert tok.decode(ids[3:]) == " outputnewzhong"
    assert tok.encode(" former") == original.encode(" former")
    assert tok.encode_keys("zhongoutputnew") == original.encode_keys("zhongoutputnew")


@requires_tokenizer_v10
def test_acoustic_transfer_reads_the_past_without_a_teacher_at_inference():
    from songyan_omni.aed_transfer import AedStudent, Timing, time_distribution
    from songyan_omni.mobile import MobileModel

    torch.manual_seed(821)
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    keyboard = MobileModel(_small_model(False).cfg, tok).eval()
    ids = torch.tensor([[1, 125, 182, 640]])
    before = keyboard.net(ids)["logits"].detach()
    student = AedStudent(keyboard, [3,1,4,5,6], [6,3,2,125,182], [(1,4)], [[2]], memory_width=32, rank=8)
    interface = student.speech
    table = interface.table(keyboard.embed.weight)
    audio = torch.randn(1,5,32)
    mask = torch.tensor([[[1,1,1,0,0]]],dtype=torch.bool)
    x = torch.tensor([[0,3,4,3]])
    distribution = time_distribution(torch.randn(1,1,4,64), torch.randn(1,1,5,64),mask)
    guide = Timing(distribution, torch.ones_like(x,dtype=torch.bool))
    logits, _ = student.step(x,table,interface.memory(audio,mask,{1:guide}))
    guide.loss.backward()
    assert torch.isfinite(guide.loss)
    altered = audio.clone()
    altered[:,3:] += 40
    cache = None
    steps = []
    memory = interface.memory(altered,mask)
    for col in x.split(1,dim=1):
        z, out = student.step(col,table,memory,cache=cache)
        steps.append(z)
        cache = out["kv_caches"]
    torch.testing.assert_close(torch.cat(steps,dim=1),logits,rtol=2.e-4,atol=2.e-5)
    torch.testing.assert_close(keyboard.net(ids)["logits"],before)

    from eval_aed_transfer import SpeechCache
    with torch.inference_mode():
        cached = SpeechCache(student.eval(),2,8,6)
        for frames in (audio, -audio, altered):
            assert cached.decode(frames,mask) == student.recognize(frames,mask,cap=8)



@requires_tokenizer_v10
def test_projected_speech_preserves_typed_output_and_incremental_audio_logits():
    from songyan_omni.mobile import MobileModel
    from songyan_omni.speech_projection import ReducedDecoder
    from songyan_omni.unified_moe import StaticKV

    torch.manual_seed(5367)
    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    keyboard = MobileModel(_small_model(False).cfg, tok).eval().requires_grad_(False)
    typed = torch.tensor([[1,252,63]])
    expected = keyboard.net(typed)["logits"]
    model = ReducedDecoder(64,32,5,3,2,72,6,capacity=8,dim=8)
    model.bind([3,1,4,5,6,7],[6,3,2,170,171,172])
    model.positions.normal_()
    x = torch.tensor([[0,3,4,3]])
    audio = torch.randn(1,7,32)
    mask = torch.tensor([[[[1,1,1,1,1,0,0]]]],dtype=torch.bool)
    tables = model.table(keyboard.embed.weight)
    z,_,_,_ = model(keyboard,x,tables,model.memory(audio),mask)
    z.square().mean().backward()
    assert torch.isfinite(model.layers[1].moe_in.weight.grad).all()
    assert model.layers[1].moe_in.weight.grad.abs().sum() > 0
    with torch.inference_mode():
        audio[:,5:] += 20
        memory = model.memory(audio)
        at = torch.zeros(1,dtype=torch.long)
        live = torch.zeros(1,1,1,8,dtype=torch.bool)
        caches = [StaticKV(torch.zeros(1,3,8,8),torch.zeros(1,3,8,8),at) for _ in model.layers]
        assembled=[]
        for i,piece in enumerate(x.split(1,dim=1)):
            at.fill_(i)
            live[:,:,:,i] = True
            a,_,_,_ = model(keyboard,piece,tables,memory,mask,cache=caches,position=at,live=live)
            assembled.append(a)
        torch.testing.assert_close(torch.cat(assembled,dim=1),z,rtol=1.e-4,atol=1.e-5)
        torch.testing.assert_close(keyboard.net(typed)["logits"],expected)

        from eval_aed_transfer import ProjectedSpeech, SpeechCache
        for experts in [True,False]:
            speech = ProjectedSpeech(keyboard,model.eval(),experts)
            swift = SpeechCache(speech,2,8,8)
            expected_hyp = speech.recognize(audio,mask.squeeze(1),cap=8)
            assert swift.decode(audio,mask.squeeze(1)) == expected_hyp



def test_relative_audio_attention_uses_signed_distances_and_excludes_padding():
    from songyan_omni.projected_audio import FrameAttention, relative_indices

    torch.manual_seed(65)
    for length in (1,3,17):
        raw = torch.randn(2,3,length,2*length-1)
        i = torch.arange(length)
        expected = raw[:,:,i[:,None],length-1-i[:,None]+i[None,:]]
        torch.testing.assert_close(relative_indices(raw),expected)
    layer = FrameAttention(32,3,48,dim=8)
    x = torch.randn(2,8,32)
    positions = torch.randn(1,15,48)
    valid = torch.arange(8)[None,None,:] < torch.tensor([5,8])[:,None,None]
    output = layer(x,positions,valid)
    expected = layer(x[:1,:5],positions[:,3:-3],valid[:1,:,:5])
    torch.testing.assert_close(output[:1,:5],expected,rtol=2.e-4,atol=1.e-6)



def test_joint_prefix_sums_all_alignments_and_requires_a_blank_between_repeats():
    import itertools
    from songyan_omni.ctc_prefix import FramePrefix

    torch.manual_seed(34)
    logp = torch.randn(2,5,3).log_softmax(-1)
    prefix = FramePrefix(logp,torch.tensor([5,3]))
    candidates = torch.tensor([[1,2],[1,2]])
    for already in [(),(1,),(1,1),(1,1,2)]:
        if already:
            prefix.advance(torch.tensor([already[-1],already[-1]]))
        probabilities,end = prefix.scores(candidates)
        for b,t in enumerate([5,3]):
            exact,next_token = 0.,[0.,0.]
            for path in itertools.product(range(3),repeat=t):
                word = tuple(s for s,_ in itertools.groupby(path) if s)
                p = logp[b,range(t),list(path)].sum().exp().item()
                if word == already:
                    exact += p
                if word[:len(already)] == already and len(word)>len(already):
                    next_token[word[len(already)]-1] += p
            torch.testing.assert_close(end[b,0].exp(),torch.tensor(exact),rtol=1.e-4,atol=1.e-7)
            torch.testing.assert_close(probabilities[b].exp(),torch.tensor(next_token),rtol=1.e-4,atol=1.e-7)



def test_joint_prefix_treats_explicit_silence_as_nonprinting():
    from songyan_omni.ctc_prefix import FramePrefix,lexical_frames

    # Three frames can either stay empty or emit a repeated word separated by silence.
    probs=torch.tensor([[[.05,.85,.10],[.01,.01,.98],[.10,.8,.1]]])
    prefix=FramePrefix(lexical_frames(probs.log(),2),torch.tensor([3]))
    first,end=prefix.scores(torch.tensor([[1]]))
    torch.testing.assert_close(end.exp(),torch.tensor([[.15*.99*.20]]))
    torch.testing.assert_close(first.exp()+end.exp(),torch.ones_like(end))
    prefix.advance(torch.tensor([1]))
    again,_=prefix.scores(torch.tensor([[1]]))
    torch.testing.assert_close(again.exp(),torch.tensor([[.85*.99*.80]]))


def test_audiobooks_preserve_samples_and_break_at_excluded_sentences(tmp_path):
    import gzip
    import io
    import json
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from prepare_read_speech import add_readings
    from songyan_omni.unified_batches import read_record

    folder=tmp_path/"clean"/"train.100"
    folder.mkdir(parents=True)
    dst=tmp_path/"real_shards"
    dst.mkdir()
    rows=[]
    audio=[]
    for i in range(4):
        wave=np.random.default_rng(i).integers(-4000,4000,16000,dtype=np.int16)
        audio.append(wave)
        f=io.BytesIO()
        sf.write(f,wave,16000,format="FLAC",subtype="PCM_16")
        rows.append(dict(id=f"31-44-{i:04d}",text=f"passage {i}",audio={"bytes":f.getvalue()}))
    pq.write_table(pa.Table.from_pylist(rows),folder/"0000.parquet")
    recipe=dict(repository="openslr/librispeech_asr",subset="clean/train.100",
                selection={"31-44-0000":0,"31-44-0001":1,"31-44-0003":1})
    (tmp_path/"book_train_100.json.gz").write_bytes(gzip.compress(json.dumps(recipe).encode()))
    report={k:{}for k in ("counts","groups","hours","shards")}
    with (tmp_path/"train.jsonl").open("w")as f:
        add_readings(tmp_path,dst,"100",set(),f,report)
    records=list(map(json.loads,(tmp_path/"train.jsonl").read_text().splitlines()))
    assert [r["text"]for r in records]==["passage 0 passage 1","passage 3"]
    for record,expected in zip(records,[np.concatenate(audio[:2]),audio[3]],strict=True):
        np.testing.assert_array_equal(read_record(tmp_path,record),expected/32768.)


@requires_tokenizer_v10
def test_intermediate_reading_marks_switches_without_changing_keyboard_labels(tmp_path):
    import gzip
    from songyan_omni.depth_training import SwitchPronunciation
    from songyan_omni.pronunciation import Pronunciation

    tok = SongyanUnifiedTokenizer.load(TOKENIZER)
    for name, entry in (("v9_word_py", "你\tni\t-1\n好\thao\t-1\n"),
                        ("jyutping_lexicon", "你\tnei\t-1\n好\thou\t-1\n")):
        with gzip.open(tmp_path/(name+".tsv.gz"), "wt") as f:
            f.write(entry)
    phones = Pronunciation(tok, tmp_path)
    head = SwitchPronunciation(phones, 8)
    for language in ("cmn", "yue"):
        original = phones.encode("你 WiFi 6 好", language)
        labels = head.targets("你 WiFi 6 好", language)
        assert [u for u in labels if u < len(phones.rows)] == original
        assert labels[1] == len(phones.rows)+1
        assert labels[-2] == len(phones.rows)
        assert len(labels) == len(original)+2
    assert head.targets("WiFi 6", "en") == phones.encode("WiFi 6", "en")
    signal = torch.randn(3, 16, 8, requires_grad=True)
    loss, skipped, switches = head(signal, [14, 11, 6], ["你 WiFi 好", "你好", ""], ["cmn", "yue", "silence"])
    assert skipped == 0 and switches == 2
    loss.backward()
    assert torch.isfinite(signal.grad).all() and signal.grad[0, :14].abs().sum() > 0
    assert signal.grad[0, 14:].count_nonzero() == 0



@requires_tokenizer_v10
def test_acoustic_replay_decodes_the_original_target_before_selecting_donors(tmp_path):
    import json
    import numpy as np
    from probe_acoustic_units import typing_text
    from prepare_unit_text import training_runs

    original = SongyanUnifiedTokenizer.load(TOKENIZER)
    text = "沿着小河走到村口"
    ids = original.encode("今天") + original.encode(text)
    np.array(ids, dtype="<u2").tofile(tmp_path/"ids.u16")
    np.array([[0,len(ids),len(original.encode("今天")),0]],dtype="<u4").tofile(tmp_path/"index.u32")
    (tmp_path/"typing.json").write_text(json.dumps({"groups":{"cmn":0}}))
    [(language,decoded)] = typing_text(tmp_path,TOKENIZER,37,20,languages=("cmn",))
    assert (language,decoded)==("cmn",text)
    # When there is no recorded example for 小, the two sides stay separate.
    glyphs = {c:101+i for i,c in enumerate(text) if c!="小"}
    runs = list(training_runs(decoded,glyphs,{101,102,104,105},minimum=2,limit=20))
    assert runs==[[101,102],[104,105,106,107,108]]
