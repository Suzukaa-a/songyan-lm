#!/usr/bin/env python3
"""Measure language decisions before any reference text reaches the decoder.

Usage: PYTHONPATH=src python scripts/diagnose_speech_language.py --model FILE --tokenizer FILE \
  --golden DIR --out FILE [--cantonese-counterfactual]
"""

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from songyan_omni.aligned import AlignedModel, LANGUAGES
from songyan_omni.golden import load_clips, score
from songyan_omni.tokenizer import LANG_YUE_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "tokenizer", "golden", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--cantonese-counterfactual", action="store_true",
                        help="Separately quantify errors if the decoder knows the Cantonese subset's language")
    args = parser.parse_args()
    clips = load_clips(args.golden)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    load = AlignedModel.from_source if args.model.is_dir() else AlignedModel.from_checkpoint
    model = load(args.model, tok).eval().bfloat16().cuda()
    if model.response is not None:
        model.response.decode(True, 0, None)
    mel = MelExtractor(torch.device("cuda"))
    labels = list(LANGUAGES)
    by_split = defaultdict(Counter)
    rows = []
    for start in range(0, len(clips), args.batch):
        group = clips[start:start+args.batch]
        features, lengths = model.features([c.load() for c in group], mel)
        x, mask = model.audio_inputs(features, lengths, [""] * len(group))
        positions = (mask.cumsum(-1) - 1).clamp_min_(0)
        hidden = model.decoder(inputs_embeds=x, attention_mask=mask, position_ids=positions,
                               use_cache=False).last_hidden_state[:, -1]
        logits = F.linear(hidden, model.embed.weight.index_select(0, model.lang_rows))
        for clip, prob in zip(group, logits.float().softmax(1).tolist(), strict=True):
            label = labels[prob.index(max(prob))]
            by_split[clip.split][label] += 1
            rows.append(dict(split=clip.split, id=clip.uid, predicted=label,
                             probabilities=dict(zip(labels, prob, strict=True))))
    result = dict(by_split=by_split, clips=rows)
    print(json.dumps(by_split), flush=True)
    if args.cantonese_counterfactual:
        yue = [c for c in clips if c.split == "wsyue_asr_eval"]
        model.lang_rows = model.lang_rows.new_tensor([LANG_YUE_ID])
        hypotheses = []
        for start in range(0, len(yue), args.batch):
            group = yue[start:start+args.batch]
            hypotheses.extend(model.transcribe([c.load() for c in group], [""] * len(group), mel))
        result["oracle_language_only"] = score(yue, hypotheses)
        print("Oracle language only", result["oracle_language_only"], flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
