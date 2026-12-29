#!/usr/bin/env python3
"""Check forced speech probabilities against incremental decoding and measure shared-prefix coverage.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/check_aed_supervision.py \
  --teacher DIR --tokenizer FILE --speech DIR --model FILE --out FILE
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from clean_and_distill_phase1 import assert_allowed_teacher_model
from songyan_omni.cross_tokenizer import FireRedTeacher, class_mass
from songyan_omni.mobile import MobileModel, speech_targets
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor
from songyan_omni.unified_batches import bucket, read_record


def causal_check(teacher, waves):
    memory, _, mask = teacher.encode(waves)
    dec = teacher.model.decoder
    ids = [teacher.engine.tokenizer.tokenize("这个电脑很好用")[1] for _ in waves]
    h = teacher.decode(memory, mask, ids)
    truncated = teacher.decode(memory, mask, [r[:3] for r in ids])
    changed = teacher.decode(memory, mask, [r[:3] + r[3:][::-1] for r in ids])
    torch.testing.assert_close(h[:, :4], changed[:, :4], rtol=0, atol=0)
    # Match the native decoding path, including its layer-wise KV history.
    state = [None] * len(dec.layer_stack)
    tokens = torch.tensor([[dec.sos_id, *seq] for seq in ids], device=h.device)
    outputs = []
    for i in range(4):
        x = tokens[:, :i+1]
        m = dec.ignored_target_position_is_0(x, dec.pad_id)
        y = dec.dropout(dec.tgt_word_emb(x) * dec.scale + dec.positional_encoding(x))
        for j, layer in enumerate(dec.layer_stack):
            y = layer(y, memory, m, mask, cache=state[j])
            state[j] = y
        outputs.append(dec.tgt_word_prj(dec.layer_norm_out(y)[:, -1]))
    reference = torch.stack(outputs, 1).float()
    delta = (h[:, :4].float() - reference).abs()
    change = (h[:, :4].float() - truncated.float()).abs()
    agreement = h[:, :4].argmax(-1).eq(reference.argmax(-1)).float().mean().item()
    result = dict(incremental_error=delta.max().item(), prefix_error=change.max().item(),
                  agreement=agreement, changed_suffix_error=(h[:, :4]-changed[:, :4]).abs().max().item())
    print("Prefix probe", result, flush=True)
    return result


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    for field in ("model", "tokenizer", "teacher", "speech", "out"):
        ap.add_argument("--"+field, type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    opts = ap.parse_args()
    assert_allowed_teacher_model(str(opts.teacher))
    device = torch.device("cuda")
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    teacher = FireRedTeacher(opts.teacher, tok, device)
    model = MobileModel.from_checkpoint(opts.model, tok).eval().bfloat16().cuda()
    mel = MelExtractor(device)
    totals = defaultdict(Counter)
    data = sorted(map(json.loads, (opts.speech/"independent.jsonl").open()), key=lambda r: r["duration"])
    probe = causal_check(teacher, [read_record(opts.speech, r) for r in data[::40]])
    print("Shared symbols", teacher.table.classes-1, flush=True)
    for start in range(0, len(data), opts.batch):
        records = data[start:start+opts.batch]
        waves = [read_record(opts.speech, r) for r in records]
        texts = [r["text"] for r in records]
        soft = teacher.targets(waves, texts)
        ids, ix, target = speech_targets(tok, texts, [""]*len(waves), device)
        memory, _, _ = model.from_audio(waves, mel)
        hidden = model.net(ids, audio_memory=memory, return_logits=False)["hidden"]
        logits = model.logits(hidden.flatten(0, 1).index_select(0, ix))
        joined = logits.index_select(0, soft.index)
        gold = teacher.table.student_classes[target.index_select(0, soft.index)]
        torch.testing.assert_close(gold, soft.gold)
        q = soft.teacher
        p = class_mass(joined, soft.student_classes, teacher.table.classes, soft.temperature)
        trust = (q.gather(1, gold[:, None]).flatten() / q.amax(1)).pow(soft.temperature)*(1-q[:, 0])
        actual = (ix // ids.shape[1]).tolist()
        for j in actual:
            totals[bucket(records[j])]["labels"] += 1
        correct = torch.stack((p.argmax(1).eq(gold), q.argmax(1).eq(gold), trust, q[:, 0]), 1)
        for i, (s, t, w, skip) in zip(soft.index.tolist(), correct.tolist(), strict=True):
            totals[bucket(records[actual[i]])].update(matches=1, student=s, teacher=t, trust=w, residual=skip)
    summary = {}
    for name, r in totals.items():
        n = r["matches"]
        summary[name] = dict(labels=r["labels"], aligned=n, coverage=round(n/r["labels"], 4),
                             **{key: round(r[key]/n, 4) for key in ("student", "teacher", "trust", "residual")})
        print(name, summary[name])
    opts.out.write_text(json.dumps(dict(probe=probe, stats=summary), indent=2))


if __name__ == "__main__":
    main()
