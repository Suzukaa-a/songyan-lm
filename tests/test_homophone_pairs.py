"""Contextual decisions must survive merging the quantization-aware update."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from prepare_competing_readings import contextual_rivals
from prepare_homophone_pairs import contextual_codes, keyboard_phones, paired_windows
from songyan_omni.ctc_ranking import merge_context_update
from songyan_omni.mobile import MobileModel
from songyan_omni.mobile_qat import prepare_keyboard
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_moe import UnifiedMoEConfig
from train_homophone_pairs import context_pair, contrast, objective, paired_loss, tune

TOKENIZER_V10 = Path(__file__).parents[1] / "artifacts" / "v10" / "tokenizer_v10.json"
requires_tokenizer_v10 = pytest.mark.skipif(
    not TOKENIZER_V10.exists(),
    reason="requires gitignored artifacts/v10/tokenizer_v10.json",
)


def test_pairing_requires_matching_tone_distinct_glyph_and_distinct_context():
    rows = np.array([[10, 5, 11], [12, 6, 14], [10, 6, 11], [10, 7, 12], [13, 8, 11]], dtype=np.uint16)
    tone = np.full(15, 20, dtype=int)
    tone[[5, 6, 7, 8]] = [5, 5, 6, 7]
    data = paired_windows(rows, tone[rows])
    assert {frozenset(r) for r in data["edges"]} == {frozenset((1, 4))}
    # Reversing the common-word bias must not change the paired objective.
    torch.testing.assert_close(paired_loss(torch.tensor([3., -1.])), paired_loss(torch.tensor([1., 1.])))
    assert paired_loss(torch.tensor([1., 1.])) < paired_loss(torch.tensor([1., -1.]))
    assert contrast(torch.tensor([20., -1.])) > contrast(torch.tensor([10., 9.]))


def test_rivals_have_one_attested_neighbor_and_a_different_context():
    rows = np.array([[10, 5, 11], [10, 6, 12], [13, 7, 11], [10, 8, 11], [17, 9, 18]])
    ids = np.arange(1, rows.size, 3, dtype=np.int32)
    edges = np.column_stack([ids, ids[::-1]])
    pairs = contextual_rivals(rows, edges, np.array([5, 5, 5, 6, 5]))
    assert {tuple(pair) for pair in pairs} == {(1, 4), (1, 7)}


@requires_tokenizer_v10
def test_polyphones_depend_on_context_and_disputed_segments_are_skipped():
    tok = SongyanUnifiedTokenizer.load(Path(__file__).parents[1]/"artifacts/v10/tokenizer_v10.json")
    examples = ["银行职员办理贷款", "开始行走准备运动", "这趟航班晚上到达", "仔细看清窗外行人"]
    words = np.array([[tok.unicode_char_to_id[c] for c in text] for text in examples])
    codes = contextual_codes(words, tok)
    phones = keyboard_phones(codes)
    assert codes[0, 1] == codes[2, 2]
    assert phones[0, 1] == tok.pinyin_to_id["hang"]
    assert phones[1, 2] == tok.pinyin_to_id["xing"]
    assert phones[3, 6] == 0
    (seq, first), _, _ = context_pair(words[3].tolist(), 5, 301, phones[3].tolist(), True, 2)
    assert seq[first:] == words[3].tolist()


@requires_tokenizer_v10
def test_joint_qat_can_change_context_choices_and_export_the_same_logits():
    torch.manual_seed(834)
    tok = SongyanUnifiedTokenizer.load(Path(__file__).parents[1]/"artifacts/v10/tokenizer_v10.json")
    cfg = UnifiedMoEConfig(d_model=64, n_layers=2, n_heads=2, n_kv_heads=1,
                           shared_ffn_dim=64, expert_ffn_dim=32, n_routed_experts=4, top_k=2)
    model = MobileModel(cfg, tok).eval()
    exported = deepcopy(model)
    trainable = tune(model, 1)
    opt = torch.optim.AdamW(trainable.values(), lr=.002)
    rows, indices = [], []
    for text, other in (([300, 301, 302], 303), ([304, 303, 305], 301)):
        pos, neg, i = context_pair(text, 1, other, [22088, 22089, 22090], True, 1)
        assert pos[0][:i] == neg[0][:i] and pos[0][i+1:] == neg[0][i+1:]
        rows.extend([pos, neg])
        indices.append(i)
    rows.append(([1, 300, 301, 302, 2], 1))
    costs = []
    for _ in range(4):
        opt.zero_grad()
        loss, _ = objective(model, rows, indices, "cpu", .2)
        costs.append(loss.item())
        loss.backward()
        opt.step()
    assert costs[-1] < costs[0]
    updated = exported.state_dict()
    base = Path("aligned/step_001600.pt")
    config = dict(initial=str(base), decoder=model.spec["decoder"])
    merge_context_update(updated, exported.spec["decoder"], base, dict(model=trainable, schedule=config))
    exported.load_state_dict(updated)
    prepare_keyboard(exported)
    x = torch.as_tensor([s[:-1] for s, _ in rows[:-1]])
    with torch.no_grad():
        def scores(m):
            return m.logits(m.net(x, return_logits=False)["hidden"])
        torch.testing.assert_close(scores(model), scores(exported), rtol=1.e-4, atol=1.e-4)
