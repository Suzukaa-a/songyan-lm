#!/usr/bin/env python3
"""Diagnose automatic language selection versus spelling on fixed, unprompted recordings.

Usage: python scripts/audit_language_retention.py --pool pool --acoustic sense_small \
    --base turnRouted/step_001400.pt --speech readSpeech --golden public_eval \
    --updates wholeDepth/step_002500.pt phraseDepth/step_007500.pt
The reference-language pass is diagnostic only. Only the automatic pass uses
the ordinary language query. Neither branch passes text or any word lists.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from analyze_unified_csw import align
from eval_upper_expert import load_evaluation_trunk
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.eval_isolator import CANTONESE_EXCLUSIVE_CHARS
from songyan_omni.frame_route import reweight
from songyan_omni.golden import load_clips
from songyan_omni.unified_batches import read_record


def evidence(ref, hyp, lang):
    r, h = (tokenize_for_mer(t, lang=lang) for t in (ref, hyp))
    pairs, extra, edits = align(r, h)
    vernacular = [i for i, w in enumerate(r) if w in CANTONESE_EXCLUSIVE_CHARS]
    correct = sum(pairs[i] is not None and h[pairs[i]] == r[i] for i in vernacular)
    n = max(len(r), 1)
    return edits/n, pairs.count(None)/n, len(extra)/n, correct, len(vernacular)


def groups(args):
    paths = {"wsyue_asr_eval": ("yue", 3), "contextasr_cmn": ("cmn", 1), "contextasr_en": ("en", 2)}
    root = args.external_yue or args.speech
    rows = []
    for r in map(json.loads, (root / "dev.jsonl").open()):
        if r["group"] == "yue":
            rows.append(r)
    with ThreadPoolExecutor(4) as workers:
        tag = "external_yue" if args.external_yue else "dev_yue"
        items = list(workers.map(lambda r: (read_record(root, r), r["text"], "yue", 3, tag), rows))
    if not args.external_yue:
        for clip in load_clips(args.golden):
            if clip.split in paths:
                lang, prompt = paths[clip.split]
                items.append((clip.load(), clip.text, lang, prompt, clip.split))
    return sorted(items, key=lambda e: len(e[0]))


def language_rows(speech, root):
    original = torch.load(root/"model.pt", weights_only=True, map_location="cpu")
    tokens = ["zh", "en", "yue", "ja", "ko", "nospeech"]
    ids = [speech.sp.piece_to_id("<|"+word+"|>") for word in tokens]
    if speech.sp.unk_id() in ids:
        raise ValueError("Missing native language tag in acoustic model")
    return (tokens, original["ctc.ctc_lo.weight"][ids].to(speech.device),
            original["ctc.ctc_lo.bias"][ids].to(speech.device))


@torch.inference_mode()
def measure(args, items):
    draft, trunk = load_evaluation_trunk(args)
    s = draft.speech
    tags, weight, bias = language_rows(s, args.acoustic)
    results = defaultdict(list)
    lid = defaultdict(Counter)
    route = defaultdict(Counter)
    with trunk.attach(s.encoder) as gates:
        for start in range(0, len(items), args.batch):
            part = items[start:start+args.batch]
            waves, refs, langs, choices, names = zip(*part)
            for condition in ("auto", "known"):
                gates.clear()
                prompt = None if condition == "auto" else torch.tensor(choices, device=s.device)
                hidden, q, sizes, _ = s.encode(waves, language_ids=prompt)
                labels = F.linear(q[:, 0], weight, bias).argmax(-1).tolist()
                z = s.logits(hidden)
                routing = draft.route(draft.taps.states, sizes)
                adjusted = reweight(z, s.languages, routing)
                names_by_frame = routing.argmax(-1).tolist()
                outputs = s.decode(adjusted, sizes)
                for i, (ref, hyp, lang, name) in enumerate(zip(refs, outputs, langs, names, strict=True)):
                    k = (name, condition)
                    lid[k][tags[labels[i]]] += 1
                    route[k].update(names_by_frame[i][:sizes[i]])
                    results[k].append(evidence(ref, hyp, lang))
                del z, adjusted
    for k in sorted(results):
        a = np.array(results[k])
        hit = a[:, 3:].sum(0)
        recall = round(100*hit[0]/hit[1], 2) if hit[1] else None
        frames = route[k]
        yue = round(100*frames[2]/sum(frames.values()), 1)
        print("Query", args.shared or "base", *k, len(a), "mer/del/ins",
              np.round(a[:, :3].mean(0)*100, 3).tolist(), "vernacular", recall,
              "acoustic labels", dict(lid[k]), "Yue frames", yue, flush=True)
    draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("speech", "acoustic", "pool", "base", "golden"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--external-yue", type=Path, help="Use only the held-out caption set")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--updates", type=Path, nargs="+", required=True)
    args = p.parse_args()
    cases = groups(args)
    print("Cases", Counter(x[-1] for x in cases), flush=True)
    for path in [None, *args.updates]:
        args.shared = path
        measure(args, cases)
        torch.cuda.empty_cache()

