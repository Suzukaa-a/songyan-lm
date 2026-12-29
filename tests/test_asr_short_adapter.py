"""Behavior of variable-duration training and merged ASR adapters."""
from types import SimpleNamespace

import torch
from torch import nn

from train_asr_short_adapter import Update, collate, logits, schedule


def speech():
    rows = [
        (torch.tensor([[1.], [2.], [3.]]), torch.tensor([5, 6, 9]), "en", "", ""),
        (torch.tensor([[4.]]), torch.tensor([7, 8, 6, 5, 9]), "cmn", "", ""),
        (torch.tensor([[8.]]), torch.tensor([7, 9]), "cmn", "", ""),
    ]
    return rows, torch.tensor([11, 12]), torch.tensor([13, 14])


def test_mixed_lengths_predict_language_through_eos_without_padding():
    # A causal sum makes missing audio, misplaced prompts and future labels observable.
    class PrefixSum(nn.Module):
        def embed_tokens(self, tokens):
            return tokens.float().unsqueeze(-1)

        def forward(self, inputs_embeds, attention_mask, use_cache):
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(dim=1))

    model = SimpleNamespace(model=PrefixSum(), lm_head=nn.Identity(),
                            audio_tower=SimpleNamespace(proj1=nn.Identity(), act=nn.Identity(), proj2=nn.Identity()))
    batch = collate(speech(), [2, 0], {"cmn": 3., "en": 1.})
    scores = logits(model, batch)
    assert scores.flatten().tolist() == [58., 65., 56., 61., 67.]
    assert batch[-2].tolist() == [7, 9, 5, 6, 9]
    torch.testing.assert_close(batch[-1], torch.tensor([1.5, 1.5, 1/3, 1/3, 1/3]))


def test_duration_bucketing_keeps_each_clip_in_every_epoch():
    cfg = SimpleNamespace(seed=13, epochs=2, frames=32, batch=2, labels=6)
    bank = speech()
    batches = schedule(bank, cfg)
    seen = []
    for ids in batches:
        batch = collate(bank, ids, {"cmn": 1., "en": 1.})
        assert len(ids) <= cfg.batch
        assert batch[0].numel() <= cfg.frames
        assert batch[-2].numel() <= cfg.labels
        seen.extend(ids)
    assert sorted(seen[:3]) == sorted(seen[3:]) == [0, 1, 2]


def test_folding_adapter_keeps_predictions_after_training():
    layer = nn.Linear(5, 4).requires_grad_(False)
    adapted = Update(layer, 2)
    x = torch.arange(15).reshape(3, 5).float() / 10
    before = layer(x).detach()
    torch.testing.assert_close(adapted(x), before)
    optimizer = torch.optim.SGD(adapted.parameters(), lr=.1)
    adapted(x).square().mean().backward()
    optimizer.step()
    trained = adapted(x).detach()
    assert not torch.allclose(trained, before)
    torch.testing.assert_close(adapted.fold()(x), trained)
