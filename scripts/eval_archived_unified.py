#!/usr/bin/env python3
"""Re-evaluate archived unified ASR checkpoints without feeding evaluation labels to training.

Usage: PYTHONPATH=src python scripts/eval_archived_unified.py --model FILE --tokenizer FILE \
    --golden DIR --out DIR --reference FILE --replay FILE
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F

from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips, score
from songyan_omni.qwen3_unified_teacher import SongyanQwen3UnifiedTeacher
from songyan_omni.tokenizer import AUDIO_END_ID, EOS_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor, extract_encoder_taps


class ArchivedModel(nn.Module):
    def __init__(self, path, tok):
        super().__init__()
        from songyan_asr.config import TIER_PRESETS
        from songyan_asr.model import CausalAuTEncoder
        from transformers import AutoConfig, AutoModelForCausalLM

        r = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if r["arch"] != "qwen3_unified_teacher_24k":
            raise ValueError("Expected an archived unified checkpoint with 24,576 vocabulary rows")
        self.tok = tok
        self.step = r["step"]
        cfg = AutoConfig.from_pretrained(r["base_model_id"], local_files_only=True)
        cfg.vocab_size = tok.vocab_size
        decoder = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
        self.network = SongyanQwen3UnifiedTeacher(decoder)
        self.encoder = CausalAuTEncoder(TIER_PRESETS["L"])
        self.network.load_state_dict(r["teacher_state_dict"], strict=True, assign=True)
        self.encoder.load_state_dict(r["encoder_state_dict"], strict=True, assign=True)
        print("Loaded", path, self.step, r["base_model_id"], sum(p.numel() for p in self.parameters()))

    @property
    def embed(self):
        return self.network.embed_tokens

    def supervised(self, inputs, selected):
        hidden, _ = self.network.forward_hidden(inputs_embeds=inputs)
        return self.network.compute_logits(hidden.flatten(0, 1).index_select(0, selected))

    def transcribe(self, waves, contexts, mel, limit):
        features, valid = mel.batch_wavs_to_mels(waves, self.embed.weight.dtype)
        lengths = mel.compute_post_cnn_lens_cpu(waves)
        taps = extract_encoder_taps(self.encoder, features, valid, self.network.audio_fusion_layers, causal=False)
        audio, _ = self.network.audio_frontend(taps, self.embed.weight, compute_aux_ctc=False)
        prompts = [self.tok.encode_asr_prefix(ctx, "auto", "verbatim") for ctx in contexts]
        width = max(n+len(p)+1 for n, p in zip(lengths, prompts, strict=True))
        batch = len(waves)
        ids = torch.zeros(batch, width, device=audio.device, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for i, (n, prompt) in enumerate(zip(lengths, prompts, strict=True)):
            start = width - n - len(prompt) - 1
            ids[i, start:start+len(prompt)] = ids.new_tensor(prompt)
            mask[i, start:] = True
            ids[i, -1] = AUDIO_END_ID
        inputs = self.embed(ids)
        for i, n in enumerate(lengths):
            inputs[i, -n-1:-1] = audio[i, :n]
        state, emitted = None, []
        done = torch.zeros(batch, dtype=torch.bool, device=audio.device)
        positions = mask.long().cumsum(-1).sub_(1).clamp_min_(0)
        for step in range(limit):
            out = self.network.llm.model(inputs_embeds=inputs, attention_mask=mask, position_ids=positions,
                                         past_key_values=state, use_cache=True)
            state = out.past_key_values
            token = self.network.compute_logits(out.last_hidden_state[:, -1]).argmax(-1)
            token = token.masked_fill(done, EOS_ID)
            emitted.append(token)
            done |= token.eq(EOS_ID)
            if (step == 0 or step % 4 == 3) and done.all():
                break
            inputs = self.embed(token[:, None])
            mask = F.pad(mask, (0, 1), value=True)
            positions = positions[:, -1:] + 1
        sequences = torch.stack(emitted, dim=-1).tolist()
        return [(self.tok.decode(s[:s.index(EOS_ID)] if EOS_ID in s else s).strip(), EOS_ID not in s)
                for s in sequences]


@torch.inference_mode()
def evaluate(args):
    from eval_unified_typing import evaluate as typing
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    model = ArchivedModel(args.model, tok).to(device="cuda", dtype=torch.bfloat16).eval()
    mel = MelExtractor(torch.device("cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.reference and args.replay:
        typing(model, tok, args.replay, args.reference, args.out, args.batch, direct=False)
    clips = load_clips(args.golden)
    conditions = [("unprompted", clips, 512)]
    if args.control:
        # Recreate only the 400 privileged prompts for estimating the original scoring effect.
        hinted = [c for c in load_clips(args.golden, context=True) if c.entities]
        conditions.append(("positive_only", hinted, 256))
    for condition, rows, limit in conditions:
        output = args.out if condition == "unprompted" else args.out/condition
        output.mkdir(parents=True, exist_ok=True)
        hyps = []
        capped = 0
        start = monotonic()
        with (output/"predictions.jsonl").open("w") as f:
            for offset in range(0, len(rows), args.batch):
                batch = rows[offset:offset+args.batch]
                res = model.transcribe([c.load() for c in batch], [", ".join(c.entities) for c in batch], mel, limit)
                for clip, (hyp, hit) in zip(batch, res, strict=True):
                    print(json.dumps(dict(split=clip.split, id=clip.uid, hyp=hyp, capped=hit),
                                     ensure_ascii=False), file=f)
                    hyps.append(hyp)
                    capped += hit
                f.flush()
                print(condition, len(hyps), "/", len(rows), round(monotonic()-start, 1), "limit", capped)
        stats = score(rows, hyps)
        stats.update(step=model.step, model=str(args.model), context=condition, seconds=monotonic()-start,
                     capped=capped, beam=1, limit=limit)
        stats["old_scoring"] = {}
        for split in stats["splits"]:
            if split.startswith("halluc_"):
                continue
            vals = [min(1., compute_normalized_mer(c.text, h, lang=c.lang)) for c, h in zip(rows, hyps, strict=True)
                    if c.split == split]
            stats["old_scoring"][split] = round(100*sum(vals)/len(vals), 3)
        (output/"metrics.json").write_text(json.dumps(stats, indent=2))
        print(condition, stats.get("clean7_mer_pct"), stats["old_scoring"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("model", "tokenizer", "golden", "out", "reference", "replay"):
        ap.add_argument("--"+k, type=Path, required=k not in ("reference", "replay"))
    ap.add_argument("--batch", default=24, type=int)
    ap.add_argument("--control", action="store_true")
    evaluate(ap.parse_args())
