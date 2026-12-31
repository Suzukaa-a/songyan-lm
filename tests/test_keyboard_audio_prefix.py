"""Keep the acoustic prefix aligned between training and incremental speech recognition."""
from pathlib import Path

import pytest
import torch

from songyan_omni.ctc_ranking import shared_updates
from songyan_omni.mobile import MobileModel
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_moe import UnifiedMoEConfig
from train_keyboard_audio_prefix import SpeechPrefix, embed_audio

TOKENIZER_V10 = Path(__file__).resolve().parents[1] / "artifacts" / "v10" / "tokenizer_v10.json"
requires_tokenizer_v10 = pytest.mark.skipif(
    not TOKENIZER_V10.exists(),
    reason="requires gitignored artifacts/v10/tokenizer_v10.json",
)


@requires_tokenizer_v10
def test_first_word_uses_only_the_live_audio_and_matches_training():
    torch.manual_seed(723)
    tok = SongyanUnifiedTokenizer.load(Path(__file__).resolve().parents[1]/"artifacts/v10/tokenizer_v10.json")
    cfg = UnifiedMoEConfig(d_model=128, n_layers=2, n_heads=2, n_kv_heads=2,
                           shared_ffn_dim=96, expert_ffn_dim=64)
    model = MobileModel(cfg, tok).eval()
    shared_updates(model, 4, mobile=True)
    prefix = SpeechPrefix(48, 128)
    scale = model.embed.weight.square().mean().sqrt()
    audio = torch.randn(2, 13, 48)
    lengths = [4, 13]
    answers = [tok.encode("去公园"), tok.encode("打开 browser")]
    training, pos, labels = embed_audio(model, prefix, scale, audio, lengths, answers)
    logits = model.supervised(training, pos)
    first = [0, len(answers[0])+1]
    assert labels[first].tolist() == [row[0] for row in answers]

    def live(clip):
        x, valid = embed_audio(model, prefix, scale, clip, lengths)
        result = model.net(inputs_embeds=x, key_mask=valid, return_logits=False)
        next_token = labels[first][:,None]
        second = model.net(next_token, key_mask=torch.nn.functional.pad(valid, (0,1), value=True),
                           kv_caches=result["kv_caches"], return_logits=False)
        return model.logits(torch.cat((result["hidden"][:, -1], second["hidden"][:, -1])))

    initial = live(audio)
    torch.testing.assert_close(logits[first+[i+1 for i in first]], initial, atol=2e-5, rtol=1e-4)
    audio[0, lengths[0]:] = 10.
    torch.testing.assert_close(live(audio), initial)
    audio[0, :lengths[0]] = audio[1, :lengths[0]]
    assert not torch.allclose(live(audio)[0], initial[0])

