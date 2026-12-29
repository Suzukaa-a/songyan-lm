#!/usr/bin/env python3
"""Check designed-voice audio against its input. Keep the prompt or reject the clip.

Usage: PYTHONPATH=src python scripts/verify_switch_speech.py --input vox_speech/mixed.jsonl \
   --out vox_speech/accepted.jsonl --audit vox_speech/verification.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch

from analyze_unified_csw import errors, language, summarize
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.unified_batches import read_record


def verdict(ref, hyp):
    """Keep English spelling exact, allowing harmless spacing and minor Han confusions."""
    a, b = tokenize_for_mer(ref), tokenize_for_mer(hyp)
    count = errors(a, b)
    def latin(words):
        return "".join(w for w in words if language(w) == "en")
    if not count["en"] or latin(a) != latin(b):
        return "english", count
    if count["edits"] > .16 * len(a) or count["zh_deleted"] > 1 or count["zh_inserted"] > 1:
        return "context", count
    return "kept", count


@torch.inference_mode()
def run(args):
    if args.teacher:
        import numpy as np
        from songyan_omni.aed_transfer import AedGuide
        model = AedGuide(args.teacher, torch.device("cuda")).engine
        model.config.beam_size = 3

        def predict(waves, _):
            signals = [(16000, np.clip(w*32768, -32768, 32767).astype(np.int16)) for w in waves]
            ids = [str(i) for i in range(len(waves))]
            results = model.transcribe(ids, signals)
            by_id = {r["uttid"]: r["text"] for r in results}
            return [by_id[i] for i in ids]
    else:
        from eval_unified_asr import external_model
        predict = external_model("FireRedTeam/FireRedASR2-AED", args.batch, 3)
    rows = [(p.parent, r) for p in args.input for r in map(json.loads, p.open())]
    rows.sort(key=lambda x: x[1]["duration"])
    totals, groups, by_word = Counter(), defaultdict(list), Counter()
    minutes = 0.
    with ThreadPoolExecutor(6) as pool, args.out.open("x") as output:
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i+args.batch]
            waves = list(pool.map(lambda item: read_record(*item), batch))
            hypotheses = predict(waves, [""] * len(waves))
            for (root, row), hyp in zip(batch, hypotheses, strict=True):
                reason, stats = verdict(row["text"], hyp)
                totals[reason] += 1
                groups[row.get("construction", "original")].append(stats)
                if reason == "kept":
                    minutes += row["duration"]/60
                    by_word.update(w for w in tokenize_for_mer(row["text"]) if language(w) == "en")
                    row["tar"] = str((root/"real_shards"/row["tar"]).resolve())
                    print(json.dumps(row, ensure_ascii=False), file=output)
                elif totals[reason] <= 3:
                    print(reason, row["text"], "|", hyp)
            if i % (args.batch*20) == 0:
                print(i, dict(totals), round(minutes, 1), "minutes", flush=True)
                output.flush()
    metrics = dict(counts=totals, minutes=minutes, english_types=len(by_word),
                   prompts={k: summarize(v) for k, v in groups.items()})
    print(dict(totals), round(minutes, 1), "min", len(by_word), "English words", flush=True)
    args.audit.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, help="Local FireRedASR2-AED folder")
    ap.add_argument("--input", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=48)
    run(ap.parse_args())
