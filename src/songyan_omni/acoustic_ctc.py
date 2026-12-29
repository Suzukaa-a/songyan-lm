"""Use an unmodified SenseVoiceSmall checkpoint as an independent acoustic reference."""

from pathlib import Path
import re

import torch
from torch.nn.utils.rnn import pad_sequence


class AcousticCTC:
    def __init__(self, directory, device):
        import yaml
        from funasr.frontends.wav_frontend import WavFrontend
        from funasr.models.sense_voice.model import SenseVoiceSmall
        from funasr.tokenizer.sentencepiece_tokenizer import SentencepiecesTokenizer

        directory = Path(directory)
        cfg = yaml.safe_load((directory / "config.yaml").read_text())
        frontend_cfg = dict(cfg["frontend_conf"], cmvn_file=str(directory / "am.mvn"), dither=0.)
        self.frontend = WavFrontend(**frontend_cfg)
        self.tokenizer = SentencepiecesTokenizer(directory / "chn_jpn_yue_eng_ko_spectok.bpe.model")
        weights = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        self.vocab = len(weights["ctc.ctc_lo.bias"])
        self.model = SenseVoiceSmall(encoder=cfg["encoder"], encoder_conf=cfg["encoder_conf"],
                                     input_size=self.frontend.output_size(), vocab_size=self.vocab,
                                     **cfg["model_conf"])
        self.model.load_state_dict(weights, strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.device = device

    def features(self, waves):
        x = pad_sequence([torch.as_tensor(w) for w in waves], batch_first=True)
        return self.frontend(x, torch.tensor(list(map(len, waves))))

    @torch.no_grad()
    def transcribe(self, waves, contexts):
        feats, sizes = self.features(waves)
        records, _ = self.model.inference(feats, data_lengths=sizes, key=list(map(str, range(len(waves)))),
                                          data_type="fbank", tokenizer=self.tokenizer, device=self.device,
                                          language="auto", use_itn=True)
        # Remove control tags only. In particular, leave words predicted on noise in the score.
        return [re.sub(r"<\|[^|<>]*\|>", "", r["text"]).strip() for r in records]
