import io
from pathlib import Path

import numpy as np
import pytest
import torch

from songyan_lm.export import quantize_group32_int4_packed
from songyan_omni.mobile_qat import TrainableGroups, cache8, row8

TOKENIZER_V10 = Path(__file__).resolve().parents[1] / "artifacts" / "v10" / "tokenizer_v10.json"
requires_tokenizer_v10 = pytest.mark.skipif(
    not TOKENIZER_V10.exists(),
    reason="requires gitignored artifacts/v10/tokenizer_v10.json",
)


def test_packed_cache_uses_independent_half_scales_and_keeps_zero_groups():
    x = torch.zeros(2, 128, requires_grad=True)
    with torch.no_grad():
        x[0, [0, 1, 32, 33]] = torch.tensor([7., 1., .031, -.012])
    y = cache8(x)
    for i, maximum in ((0, 7.), (32, .031)):
        step = torch.tensor(maximum / 127)
        expected = torch.round(x[0, i:i+2] / step) * step.half().float()
        torch.testing.assert_close(y[0, i:i+2], expected)
    assert not y[1].any()
    assert row8(x)[0, 33] == 0 and y[0, 33] != 0
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_training_scales_change_the_exported_int4_projection(tmp_path: Path):
    from export_mandarin_reader import CalibratedWriter

    layer = torch.nn.Linear(64, 4, bias=False)
    codes, scales = quantize_group32_int4_packed(layer.weight)
    packed = torch.from_numpy(codes)
    scale = torch.from_numpy(scales.reshape(4, 2)).half()
    op = TrainableGroups(layer, packed, scale)
    x = torch.linspace(-2, 3, 192).view(3, 64)
    ref = op(x).detach()
    optimizer = torch.optim.SGD([op.adjustment], lr=.01)
    ref_loss = op(x).square().mean()
    ref_loss.backward()
    optimizer.step()
    assert not torch.equal(ref, op(x))
    directory = tmp_path/"matrices"
    directory.mkdir()
    torch.save((packed, scale), directory/"encoder.layers.0.q_proj.pt")
    dest = io.BytesIO()
    weights = {"encoder.layers.0.q_proj.weight":layer.weight}
    update = {"scales.encoder_layers_0_q_proj":op.adjustment.detach()}
    CalibratedWriter(dest, weights, tmp_path, update).matrix("encoder.layers.0.q_proj.weight")
    data = dest.getvalue()
    low = np.frombuffer(data, dtype=np.uint8, count=128, offset=128).reshape(4, 2, 16)
    step = np.frombuffer(data, dtype="<f2", count=8, offset=256).reshape(4, 2, 1)
    assert np.array_equal(low.reshape(4, -1), codes)
    w = (np.concatenate((low & 15, low >> 4), -1).astype("f4") - 8.) * step
    torch.testing.assert_close(op(x), row8(x) @ torch.from_numpy(w.reshape(4, 64)).T)



def test_mixed_reader_uses_the_calibrated_encoder_and_preserves_decoder_precision(tmp_path):
    from calibrate_mandarin_reader import prepared
    from songyan_omni.acoustic_quant import pack_group32
    from torch import nn

    net = nn.Module()
    net.embed = nn.Embedding(64, 32)
    net.encoder = nn.Module()
    net.decoder = nn.Module()
    for branch in (net.encoder, net.decoder):
        branch.layers = nn.ModuleList([nn.Linear(32, 32, bias=False)])
    net.encoder.subsampler = nn.Module()
    for group, names in ((net.encoder.subsampler, ("conv2", "conv3", "out_proj")),
                         (net.encoder, ("proj1", "proj2"))):
        for name in names:
            setattr(group, name, nn.Linear(32, 32, bias=False))
    decoder = net.decoder.layers[0].weight.detach().clone()
    codes = torch.arange(32*32).reshape(32, 32) % 16 - 8
    scales = torch.full((32, 1), .0625)
    (tmp_path/"matrices").mkdir()
    torch.save((pack_group32(codes), scales), tmp_path/"matrices"/"encoder.layers.0.pt")
    prepared(net, tmp_path, encoder_bits=4, decoder_bits=8)
    x = torch.randn(2, 32)
    expected = x @ (codes*scales).T @ row8(decoder).T
    torch.testing.assert_close(net.decoder.layers[0](net.encoder.layers[0](x)), expected)


def test_joint_training_restores_both_projections_and_attention(tmp_path: Path):
    from songyan_omni.mobile_qat import MobileLinear, restore_scales, train_group_scales
    from torch import nn

    def reader():
        model = nn.Module()
        for branch in ("encoder", "decoder"):
            side = nn.Module()
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = MobileLinear(nn.Linear(64, 64, bias=False))
            side.layers = nn.ModuleList([layer])
            setattr(model, branch, side)
        return model

    def run(net, values):
        hidden = net.encoder.layers[0].self_attn.q_proj(values)
        return net.decoder.layers[0].self_attn.q_proj(hidden)

    net = reader()
    (tmp_path/"matrices").mkdir()
    for key, op in net.named_modules():
        if isinstance(op, MobileLinear):
            packed, scales = quantize_group32_int4_packed(op.weight)
            torch.save((torch.from_numpy(packed), torch.from_numpy(scales).view(64, 2).half()),
                       tmp_path/"matrices"/(key+".pt"))
    from songyan_omni.attention_adaptation import AttentionAdapters

    adjustments = train_group_scales(net, tmp_path, decoder=True)
    paths = ["decoder.layers.0.self_attn.q_proj"]
    delta = AttentionAdapters(net, 2, False, paths=paths)
    delta.scales = adjustments.requires_grad_(True)
    x = torch.randn(4, 64)
    baseline = run(net, x).detach()
    opt = torch.optim.AdamW(delta.parameters(), lr=.01)
    run(net, x).square().mean().backward()
    opt.step()
    expected = run(net, x).detach()
    saved = delta.state_dict()
    other = reader()
    restore_scales(other, tmp_path, saved, decoder=True)
    with_scales = run(other, x).detach()
    assert not torch.equal(with_scales, baseline)
    assert not torch.equal(with_scales, expected)
    update = AttentionAdapters(other, 2, False, paths=paths)
    update.load_state_dict({k:v for k,v in saved.items() if not k.startswith("scales.")})
    torch.testing.assert_close(run(other, x), expected)


def test_calibration_respects_training_ids_across_sources(tmp_path):
    import json
    import soundfile as sf
    from songyan_omni.unified_batches import SpeechStream

    folder = tmp_path/"real_shards"
    folder.mkdir()
    pcm = np.sin(np.arange(16000)*.1)*.2
    blob = io.BytesIO()
    sf.write(blob, pcm, 16000, format="FLAC")
    size = (folder/"samples").write_bytes(blob.getvalue())
    row = dict(tar="samples", offset=0, size=size, duration=1., group="speech",
               member="clip", is_csw=False, is_regional=False, lang="cmn")
    cases = [("a", "one", "训练语音"), ("a", "two", "留出语音"), ("b", "one", "其他录音")]
    (tmp_path/"train.jsonl").write_text("".join(
        json.dumps(dict(row, source=s, id=i, text=t))+"\n" for s,i,t in cases))
    (tmp_path/"speech.json").write_text(json.dumps(dict(weights={"speech":1.}, counts={"speech":3})))
    stream = SpeechStream(tmp_path, 3, workers=1, silence=0., hotwords=0., concat=0.,
                          speech_shares={"cmn":1.}, eligible={("a","one")})
    try:
        waves, labels, _, _ = stream.batch()
        assert labels == ["训练语音"]*3
        np.testing.assert_allclose(waves[0], pcm, atol=2e-5)
    finally:
        stream.close()

@requires_tokenizer_v10
def test_keyboard_gate_update_preserves_quantized_typing_and_speech_scores():
    from copy import deepcopy
    from songyan_omni.ctc_ranking import gate_updates, merge_keyboard
    from songyan_omni.mobile import MobileModel
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer
    from songyan_omni.unified_moe import UnifiedMoEConfig

    torch.manual_seed(612)
    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    cfg = UnifiedMoEConfig(d_model=128, n_layers=2, n_heads=2, n_kv_heads=2,
                           shared_ffn_dim=96, expert_ffn_dim=64)
    model = MobileModel(cfg, tok).eval()
    base = deepcopy(dict(spec=model.spec, model=model.state_dict()))
    model.add_language_gates(2)
    gates = gate_updates(model)
    words = [1, *tok.encode("下班去哪里", add_eos=False)]
    mixed = [1, *tok.encode("打开 browser", add_eos=False)]

    def predict(net):
        scores = []
        for ids in (words, mixed):
            prefix = torch.tensor([ids])
            scores.append(net.supervised(net.embed(prefix), torch.tensor([len(ids)-1])))
        return torch.cat(scores)

    before = predict(model)
    optimizer = torch.optim.AdamW(gates.parameters(), lr=.01)
    torch.nn.functional.cross_entropy(before, torch.tensor([words[-1], mixed[-1]])).backward()
    optimizer.step()
    expected = predict(model).detach()
    assert not torch.equal(before, expected)
    merge_keyboard(base, dict(spec=gates.spec, model=gates.state_dict()))
    rebuilt = MobileModel(UnifiedMoEConfig(**base["spec"]["decoder"]), tok).eval()
    rebuilt.load_state_dict(base["model"])
    gate_updates(rebuilt)
    torch.testing.assert_close(predict(rebuilt), expected)



@requires_tokenizer_v10
@pytest.mark.parametrize("objective", ["typing_choices", "typing_text"])
def test_typing_step_matches_reloaded_q8_keyboard_after_folding(objective):
    from copy import deepcopy
    from export_mobile import merge_typing_update
    from songyan_omni.ctc_ranking import shared_updates
    from songyan_omni.mobile import MobileModel
    from songyan_omni.mobile_qat import prepare_keyboard
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer
    from songyan_omni.unified_moe import UnifiedMoEConfig

    torch.manual_seed(927)
    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    cfg = UnifiedMoEConfig(d_model=128, n_layers=2, n_heads=2, n_kv_heads=2,
                           shared_ffn_dim=96, expert_ffn_dim=64)
    model = MobileModel(cfg, tok).eval()
    base = deepcopy(dict(spec=model.spec, model=model.state_dict()))
    # Existing keyboard packages predate the optional language layers.
    base["spec"]["decoder"].pop("language_layers")
    factors = shared_updates(model, 4, mobile=True)
    ids = torch.tensor([[1, *tok.encode("换成 WiFi 再试", add_eos=False)]])
    last = torch.tensor([ids.size(1)-1])

    def predict(net):
        return net.supervised(net.embed(ids), last)

    before = predict(model)
    optimizer = torch.optim.AdamW(factors.parameters(), lr=.01)
    torch.nn.functional.cross_entropy(before, ids[:, -1]).backward()
    optimizer.step()
    expected = predict(model).detach()
    assert not torch.equal(before, expected)
    base["step"] = 3000
    merge_typing_update(base, dict(spec=factors.spec, model=factors.state_dict(), step=1,
                                   schedule=dict(base_step=3000, objective=objective)))
    restored = MobileModel(cfg, tok).eval()
    restored.load_state_dict(base["model"])
    prepare_keyboard(restored)
    torch.testing.assert_close(predict(restored), expected)


def test_ctc_readout_ranking_survives_export_with_pruned_source_rows():
    from types import SimpleNamespace

    from export_acoustic_transfer import merge_readout
    from songyan_lm.export import quantize_per_row_int8
    from train_shared_qat import fit_readout

    torch.manual_seed(6718)
    full = torch.randn(83, 64)
    rows = [(0,0), (9,525), (34,712), (69,325)]
    keep = [i for i,_ in rows]
    speech = SimpleNamespace(weight=full[keep], bias=torch.randn(len(keep)))
    factors = fit_readout(speech, 4)
    frames = torch.randn(5,64)
    original = speech.logits(frames)
    optimizer = torch.optim.AdamW(factors.parameters(), lr=.1)
    torch.nn.functional.cross_entropy(original, torch.tensor([0,2,1,0,3])).backward()
    optimizer.step()
    expected = speech.logits(frames)
    assert not torch.equal(original, expected)
    packed = merge_readout(full, rows, factors.state_dict())
    codes, scales = quantize_per_row_int8(packed[keep])
    scores = torch.nn.functional.linear(row8(frames), torch.from_numpy(codes*scales[:,None]), speech.bias)
    torch.testing.assert_close(scores, expected)

def test_prefix_pruning_counts_unique_live_strings_and_retains_finished_scores():
    from songyan_omni.ctc_ranking import prefix_pruning_loss
    from songyan_omni.unified_batches import collate_text

    # At depth one all six strings share a prefix. At depth two the
    # reference has four distinct rivals, plus an already completed word.
    rows = [([1, 2, c, 4], prior) for c, prior in
            [(3, -5.), (4, -1.), (5, -2.), (6, -3.), (7, -4.), (4, -3.)]]
    rows.append(([1, 2], -2.))
    def evaluate(rows):
        x, pos, _ = collate_text([(ids, 1) for ids, _ in rows], "cpu")
        values = torch.full(pos.shape, -5., requires_grad=True)
        loss = prefix_pruning_loss(values, pos, x.size(1), [rows])
        loss.backward()
        return loss, values.grad
    loss, grad = evaluate(rows)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor(1.)))
    assert torch.isfinite(grad).all() and grad[1] < 0 and grad[2] == 0
    tied_loss, _ = evaluate(rows[:5])
    torch.testing.assert_close(loss, tied_loss)
    # A word completed a step ago can prune the target even with a free slot.
    rows[-1] = ([1, 2], 3.)
    stronger, grad = evaluate(rows)
    torch.testing.assert_close(stronger, torch.nn.functional.softplus(torch.tensor(2.)))
    assert grad[-1] > 0


@requires_tokenizer_v10
def test_text_training_scores_each_character_from_its_committed_prefix_only():
    from songyan_omni.mobile import MobileModel
    from songyan_omni.tokenizer import BOS_ID, SongyanUnifiedTokenizer
    from songyan_omni.unified_moe import UnifiedMoEConfig
    from train_typing_choices import prefix_scores

    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    cfg = UnifiedMoEConfig(d_model=128, n_layers=2, n_heads=2, n_kv_heads=2,
                           shared_ffn_dim=96, expert_ffn_dim=64)
    net = MobileModel(cfg, tok).eval()
    t, y, j = (tok.unicode_char_to_id[c] for c in "天雨今")
    glyphs = torch.tensor([[3, 1, 2], [3, 1, 0]])
    with torch.no_grad():
        logits, targets = prefix_scores(net, glyphs, torch.tensor([0, t, y, j]))
        assert targets.tolist() == [j, t, y, j, t]
        for i, prefix in enumerate(([BOS_ID], [BOS_ID, j], [BOS_ID, j, t], [BOS_ID], [BOS_ID, j])):
            context = net.embed(torch.tensor([prefix]))
            expected = net.supervised(context, torch.tensor([len(prefix)-1]))
            torch.testing.assert_close(logits[i], expected[0], atol=1e-5, rtol=1e-5)


@requires_tokenizer_v10
def test_keyboard_epoch_covers_all_rows_across_batch_boundary_and_resume(tmp_path):
    import json
    from songyan_omni.ctc_ranking import KeyRankingBatch
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer, LAYOUT_TOKEN

    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    words = "今天下雨了"
    rows = [[LAYOUT_TOKEN["full_pinyin"], 0, [(ch, -1.), ("你", -2.)]] for ch in words]
    (tmp_path/"groups.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    corpus = KeyRankingBatch(tmp_path, tok, 53, "cpu")
    batches = [corpus.shuffled_batch(i, 3) for i in range(1, 5)]
    ids = [paths[0][0][-1] for batch in batches for paths in batch]
    expected = sorted(tok.unicode_char_to_id[c] for c in words)
    assert sorted(ids[:5]) == sorted(ids[5:10]) == expected
    resumed = KeyRankingBatch(tmp_path, tok, 53, "cpu")
    assert resumed.shuffled_batch(2, 3) == batches[1]
    assert resumed.shuffled_batch(3, 3) == batches[2]


@requires_tokenizer_v10
def test_key_competition_uses_only_bos_and_the_visible_character_scores(tmp_path):
    import json

    from songyan_omni.ctc_ranking import KeyRankingBatch
    from songyan_omni.mobile import MobileModel
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer, BOS_ID, LAYOUT_TOKEN
    from songyan_omni.unified_moe import UnifiedMoEConfig

    torch.manual_seed(198)
    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    cfg = UnifiedMoEConfig(d_model=128, n_layers=2, n_heads=2, n_kv_heads=2,
                           shared_ffn_dim=96, expert_ffn_dim=64)
    model = MobileModel(cfg, tok).eval()
    paths = [("你好", -12.), ("你好啊", -13.), ("你号", -14.)]
    row = [LAYOUT_TOKEN["full_pinyin"], 20, paths]
    (tmp_path/"groups.jsonl").write_text(json.dumps(row)+"\n")
    batch = KeyRankingBatch(tmp_path, tok, 320, torch.device("cpu"))
    cost = batch.loss(model, step=1, batch=1, limit=4)
    scores = []
    for text, prior in paths:
        prefix = [BOS_ID]
        score = prior
        for ch in text:
            token = tok.unicode_char_to_id[ch]
            prob = model.net(torch.tensor([prefix]))["logits"][0, -1].log_softmax(0)[token]
            score = score + .6*(prob+5.)
            prefix.append(token)
        scores.append(score)
    torch.testing.assert_close(cost, -torch.stack(scores).log_softmax(0)[0], atol=1.e-5, rtol=2.e-5)
    wrong = batch.loss(model, step=1, batch=1, limit=4, risk=1.)
    torch.testing.assert_close(wrong, torch.stack(scores).softmax(0)[1:].sum(), atol=1.e-5, rtol=2.e-5)
    labelled = batch.loss(model, step=1, batch=1, limit=4, label_weight=.55)
    gold_nll = 5. - (scores[0] - paths[0][1]) / (.6 * len(paths[0][0]))
    torch.testing.assert_close(labelled, cost + .55*gold_nll, atol=1.e-5, rtol=2.e-5)
    cost.backward()
    assert torch.isfinite(model.embed.weight.grad).all()


def test_spelling_choices_keep_the_label_and_charge_for_a_swapped_key(tmp_path):
    import pytest

    from export_spelling import export
    from songyan_omni.tokenizer import LAYOUT_TOKEN

    ext = pytest.importorskip("ctc_training_search")
    if not hasattr(ext, "KeyChoices"):
        pytest.skip("Build the training search with --runtime")
    words = tmp_path/"lexicon.tsv"
    words.write_text("你好\tni hao\t-7\n你号\tni hao\t-6\n你\tni\t-3\n好\thao\t-3\n")
    file = tmp_path/"words.sykl"
    export(words, file, nine=True)
    keys = ext.KeyChoices(str(file))
    clean = keys.choose(LAYOUT_TOKEN["full_pinyin"], "nihao", "你好")
    swap = keys.choose(LAYOUT_TOKEN["full_pinyin"], "nihoa", "你好")
    assert clean[0][0] == swap[0][0] == "你好"
    assert len(clean) == len(swap) == 2
    assert clean[0][1] == -4.
    assert clean[0][1] - swap[0][1] == 8.
    numeric = keys.choose(32, "64426", "你好")
    assert {text for text, _, _ in numeric} == {"你好", "你号"}
    assert numeric[0] == clean[0]
    assert not keys.choose(LAYOUT_TOKEN["full_pinyin"], "nihao", "你们")



def test_acoustic_cutoff_teaches_best_surviving_text_when_optimum_is_unreachable():
    from songyan_omni.ctc_ranking import competing_paths

    options = [("今天去开会", -5., 3), ("今天的会议", -7., 1), ("今天的会意", -7.2, 0)]
    assert competing_paths(options, 2.) == [("今天去开会", -5., 2), ("今天的会议", -7., 0)]
    assert not competing_paths(options, 1.)
    assert not competing_paths([("AI", 0., 1), ("ai", -1., 1), ("爱", -4., 0)], 2.)



def test_hard_negatives_come_from_the_actual_keyboard(tmp_path):
    import os
    import pytest
    from export_spelling import export
    from eval_mobile_runtime import Session, Spelling
    from songyan_omni.tokenizer import BOS_ID, LAYOUT_TOKEN

    ext = pytest.importorskip("ctc_training_search")
    if not hasattr(ext, "KeyChoices"):
        pytest.skip("Build the training search with --runtime")
    if not all(os.getenv(k) for k in ("SONGYAN_MOBILE_LIB", "SONGYAN_MOBILE_KEYBOARD")):
        pytest.skip("Supply a mobile keyboard for end-to-end composition")
    lib = Path(os.environ["SONGYAN_MOBILE_LIB"])
    keyboard = Path(os.environ["SONGYAN_MOBILE_KEYBOARD"])
    source = tmp_path/"lexicon.tsv"
    labels = ["时代", "世代", "诗袋", "师带", "十代", "石袋", "试戴"]
    source.write_text("".join(f"{text}\tshi dai\t-6\n" for text in labels))
    spelling = tmp_path/"input.sykl"
    export(source, spelling)
    model, index = Session(lib, keyboard), Spelling(lib, spelling)
    try:
        model.forward([BOS_ID])
        shown = [text for text, _ in index.compose(model, "full_pinyin", "shidai")]
    finally:
        index.close()
        model.close()
    assert shown
    truth = next(text for text in labels if text not in shown)
    search = ext.KeyChoices(str(spelling), str(keyboard))
    competing = search.choose(LAYOUT_TOKEN["full_pinyin"], "shidai", truth)
    assert [text for text, _, _ in competing] == [truth, *shown]



@requires_tokenizer_v10
def test_mobile_ranking_can_use_the_complete_long_typing_prompt():
    from prepare_key_ranking import key_row
    from songyan_omni.tokenizer import LAYOUT_TOKEN, SongyanUnifiedTokenizer
    from songyan_omni.unified_batches import keyboard_prompt

    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    keys = "qingbangwokankanzhegeshuziduibudui"
    text = "请帮我看看这个数字对不对"
    prefix = keyboard_prompt(tok,"full_pinyin",keys)
    row = prefix + tok.encode(text,add_eos=True)
    assert key_row(row,len(prefix),tok,extended=True) == (LAYOUT_TOKEN["full_pinyin"],keys,text)
    too_long = keyboard_prompt(tok,"full_pinyin",keys*4)
    assert key_row(too_long + tok.encode(text),len(too_long),tok,extended=True) is None


@requires_tokenizer_v10
def test_competing_spellings_use_observed_keys_and_leave_ambiguous_rows_out():
    from train_prompt_ranking import observed_prompts, path_batch
    from songyan_omni.tokenizer import LAYOUT_TOKEN, SongyanUnifiedTokenizer
    from songyan_omni.unified_batches import collate_text, keyboard_prompt

    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    table, pieces = [], []
    for keys, answer in [("jtiing","机厅"), ("shidai","时代"), ("shidqi","时代")]:
        prompt = keyboard_prompt(tok, "full_pinyin", keys)
        seq = prompt + tok.encode(answer, add_eos=True)
        table.append([len(pieces), len(seq), len(prompt), 0])
        pieces.extend(seq)
    prompts = observed_prompts(np.array(table),np.array(pieces),{"full_pinyin":np.arange(3)},tok)
    layout = LAYOUT_TOKEN["full_pinyin"]
    assert prompts[layout,"时代"] is None
    prompt = prompts[layout,"机厅"]
    assert prompt == keyboard_prompt(tok,"full_pinyin","jtiing")
    paths = [([1,21,22], 0.), ([1,23,22], 1.)]
    rows, _, _, _, shifts = path_batch([(prompt,paths)], np.random.default_rng(1), 2, True)
    ids, pos, labels = collate_text(rows, "cpu")
    assert ids[:, :len(prompt)].tolist() == [prompt, prompt]
    assert labels.tolist() == [21,22,23,22]
    assert ((pos-torch.tensor(shifts)[pos//ids.size(1)])%ids.size(1)).tolist() == [0,1,0,1]


def test_prompt_ranking_export_preserves_initial_correction_and_new_update():
    from songyan_omni.ctc_ranking import merge_context_update
    from songyan_omni.unified_moe import UnifiedMoEConfig
    from dataclasses import asdict

    decoder = asdict(UnifiedMoEConfig())
    name = "net.layers.0.attn.v_proj.weight"
    weights = {name:torch.eye(2)}
    spec = {"decoder":decoder, "paths":[name]}
    update = dict(schedule=dict(initial="run/step_000500.pt",decoder=decoder,adapter=spec),
                  model={"updates.0.a":torch.tensor([[0.,2.]]),"updates.0.b":torch.tensor([[1.],[0.]])})
    merge_context_update(weights, decoder, "run/step_000500.pt", update)
    torch.testing.assert_close(weights[name]@torch.tensor([2.,4.]), torch.tensor([10.,4.]))


def test_late_speech_attention_matches_the_folded_int8_export(tmp_path):
    from argparse import Namespace
    from copy import deepcopy
    from types import SimpleNamespace

    from export_acoustic_transfer import apply_transfer_update
    from songyan_lm.export import quantize_per_row_int8
    from train_shared_qat import attach

    torch.manual_seed(1146)
    encoder = torch.nn.Module()
    late = torch.nn.Module()
    late.self_attn = torch.nn.Module()
    late.self_attn.linear_out = torch.nn.Linear(32, 32)
    encoder.tp_encoders = torch.nn.ModuleList([late])
    warm = deepcopy(encoder.state_dict())
    factors = attach(SimpleNamespace(encoder=encoder), {}, attention_rank=4)
    x = torch.randn(4, 9, 32)
    optimizer = torch.optim.AdamW(factors.parameters(), lr=.1)
    original = late.self_attn.linear_out(x)
    original.square().mean().backward()
    optimizer.step()
    trained = late.self_attn.linear_out(x).detach()
    assert not torch.equal(original, trained)
    spec = dict(transfer=(1,50,.25), rank=4, paths=factors.paths)
    path = tmp_path/"step.pt"
    torch.save(dict(spec=spec, model=factors.state_dict(), step=1), path)
    apply_transfer_update(warm, Namespace(update=path, range=(1,50), mix=.25, learned=None))
    weight = warm["tp_encoders.0.self_attn.linear_out.weight"]
    codes, scales = quantize_per_row_int8(weight)
    restored = torch.nn.functional.linear(row8(x), torch.from_numpy(codes*scales[:,None]),
                                           warm["tp_encoders.0.self_attn.linear_out.bias"])
    torch.testing.assert_close(trained, restored)

