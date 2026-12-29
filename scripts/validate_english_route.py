#!/usr/bin/env python3
"""Simulate an English CTC branch, keeping the mobile output for unrouted speech.

Usage: python scripts/validate_english_route.py --router styleCue/probe.pt --acoustic sense_small \
    --pool pool --data sourceDev --narration spokenR4 --yue-dev DIR --golden public_eval \
    --parakeet DIR --fastconformer MODEL.nemo --baseline goldExtended --parliament voxLong \
    --fleurs DIR --source speechSG --test holdoutSG --paired sgExtended.npy
"""
from argparse import ArgumentParser
from collections import Counter
import json
import re
from time import monotonic
from pathlib import Path

import numpy as np
import torch

from compare_english_acoustics import load, decode
from songyan_omni.acoustic_prompt import block
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.golden import load_clips, score
from songyan_omni.english_gate import EnglishGate, prefix_features
from songyan_omni.english_expert import adapted
from songyan_omni.speech_mode import EarlySpeechMode
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from validate_conditional_speech import source_cases
from validate_fleurs import recordings, summarize
from validate_parliament_speech import examples, report
from validate_spontaneous_switches import dialogues, score as switch_score, compare


def calibrate(margins, cases):
    english = np.array([x[2] == "en" for x in cases])
    mixed = np.array([x[3] == "asc_mixed" for x in cases])
    if not mixed.any() or not english.any():
        raise ValueError("Missing development language groups")
    # The gate must leave every mixed validation utterance on the multilingual path.
    # Sorting eligible negatives keeps ties on the conservative side.
    ceiling = int(.005 * (~english).sum())
    return max(0., float(margins[mixed].max()), float(np.sort(margins[~english])[-1-ceiling]))


def english_draft(text):
    # A single Han token is enough to keep the original bilingual decode.
    return (not any(c.isalpha() and not c.isascii() for c in text)
            and len(re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text)) >= 3)


class Truncate(Exception):
    """Only the shared prefix is needed to decide which encoder should continue."""


class AcousticGate:
    def __init__(self, args):
        tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
        self.speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
        state = torch.load(args.router, map_location="cuda", weights_only=True)
        self.gate = EarlySpeechMode(state["probe"], state["depth"])
        self.batch = args.batch
        self.late = args.late
        self.min_samples = round(16000*args.min_seconds)
        self.learned = None
        if args.learned:
            state = torch.load(args.learned, map_location="cpu", weights_only=True)
            config = state["spec"].copy()
            self.min_samples = round(16000*config.pop("min_seconds"))
            self.threshold = config.pop("threshold")
            self.learned = EnglishGate(**config).cuda().eval()
            self.learned.load_state_dict(state["model"])
            print("Learned gate", state["step"], config, "threshold", self.threshold, flush=True)
        print("Routing depth", self.learned.spec["depth"] if self.learned else self.gate.depth,
              "minimum samples", self.min_samples, flush=True)

    def margins(self, waves):
        def stop(_module, _args, outputs):
            logits = self.gate.decide(*outputs[:2])
            observed.append(logits[:, 2] - logits[:, :2].amax(-1))
            raise Truncate

        mask = np.array([len(w) >= self.min_samples for w in waves])
        result = np.full(len(waves), -np.inf)
        if not mask.any():
            return result
        observed = []
        ids = np.flatnonzero(mask)
        if self.learned:
            for start in range(0, len(ids), self.batch):
                selected = ids[start:start+self.batch]
                features = prefix_features(self.speech, [waves[j] for j in selected], self.learned.spec["depth"])
                result[selected] = self.learned(*features)[0].cpu().numpy()
            return result
        if self.late:
            for start in range(0, len(ids), self.batch):
                selected = ids[start:start+self.batch]
                frames, _, lengths, _ = self.speech.encode([waves[j] for j in selected])
                draft = self.speech.decode(self.speech.logits(frames), lengths)
                result[selected] = [float(english_draft(text)) for text in draft]
            return result
        h = block(self.speech.encoder, self.gate.depth).register_forward_hook(stop)
        try:
            for start in range(0, len(ids), self.batch):
                try:
                    self.speech.encode([waves[j] for j in ids[start:start+self.batch]])
                except Truncate:
                    pass
        finally:
            h.remove()
        result[mask] = torch.cat(observed).cpu().numpy()
        return result


def specialize(gate, model, cases, label):
    waves = [x[0] for x in cases]
    started = monotonic()
    selected = np.flatnonzero(gate.margins(waves) > gate.threshold)
    decided = monotonic()
    if gate.learned is not None and gate.late:
        kept = []
        for start in range(0, len(selected), gate.batch):
            ids = selected[start:start+gate.batch]
            frames, _, sizes, _ = gate.speech.encode([waves[j] for j in ids])
            draft = gate.speech.decode(gate.speech.logits(frames), sizes)
            kept.extend(j for j, text in zip(ids, draft, strict=True) if english_draft(text))
        selected = np.asarray(kept, dtype=int)
        decided = monotonic()
    print("Routed", label, len(selected), "of", len(waves), dict(Counter(cases[i][3] for i in selected)), flush=True)
    outputs = {}
    for start in range(0, len(selected), gate.batch):
        ids = selected[start:start+gate.batch]
        outputs.update(zip(ids, decode(model, [waves[i] for i in ids]), strict=True))
    print("Seconds", label, "gate", round(decided-started, 2), "expert", round(monotonic()-decided, 2), flush=True)
    return outputs


def golden(args, gate, model):
    clips = load_clips(args.golden)
    with (args.baseline/"predictions.jsonl").open() as f:
        base = {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, f)}
    cases = [(c.load(), c.text, c.lang, c.split) for c in clips]
    changed = specialize(gate, model, cases, "Golden")
    outputs = [changed.get(i, base[c.split, c.uid]) for i, c in enumerate(clips)]
    result = score(clips, outputs)
    print("Routed Clean7", round(result["clean7_mer_pct"], 4),
          {k: round(v.get("mer_pct", v.get("nonempty")), 3) for k, v in result["splits"].items()}, flush=True)


def parliament(args, gate, model):
    items = sorted(examples(args.parliament), key=lambda x: -len(x[0][0]))
    rows = json.loads((args.parliament/"vpExtended.json").read_text())
    changed = specialize(gate, model, [x[0] for x in items], "VoxPopuli")
    for i, ((item, speaker), row) in enumerate(zip(items, rows, strict=True)):
        if row["uid"] != speaker or row["samples"] != len(item[0]):
            raise ValueError("Parliament validation mismatch")
        if i in changed:
            row["mer"] = 100 * compute_normalized_mer(item[1], changed[i], lang="en")
    report(rows, "mer")
    for filename in ("vpExtended", "vpOfficial06", "vpOfficial17"):
        for row, ref in zip(rows, json.loads((args.parliament/(filename+".json")).read_text()), strict=True):
            if any(row[k] != ref[k] for k in ("uid", "samples", "count")):
                raise ValueError("Different validation order")
            row[filename] = row["mer"]-ref["mer"]
        report(rows, filename)


def fleurs(args, gate, model):
    excluded = set(map(tuple, json.loads((args.fleurs/"excluded.json").read_text())))
    items = sorted(recordings(args.fleurs, excluded), key=lambda x: -len(x[0][0]))
    base = json.loads((args.fleurs/"styleRouteM_extended.json").read_text())
    official = json.loads((args.fleurs/"reference06.json").read_text())
    changed = specialize(gate, model, [x[0] for x in items], "FLEURS")
    rows = []
    for i, ((wave, text, lang, subset), uid, name) in enumerate(items):
        key = subset+"/"+name
        row = base[key].copy()
        if row["uid"] != uid or row["samples"] != len(wave):
            raise ValueError("FLEURS item mismatch")
        if i in changed:
            row["mer"] = 100 * compute_normalized_mer(text, changed[i], lang=lang, yue_semantic_parity=False)
        row["gap"] = row["mer"] - official[key]["mer"]
        rows.append(row)
    for lang in ("cmn", "en"):
        for cut in (0, 15):
            part = [r for r in rows if r["lang"] == lang and r["samples"] >= cut*16000]
            print("Routed FLEURS", lang, cut, summarize(part, "mer"), "gap06", summarize(part, "gap"), flush=True)


def singapore(args, gate, model):
    cases = dialogues(args.test, args.source)
    changed = specialize(gate, model, cases, "Switch")
    original = np.load(args.paired)
    trial = original.copy()
    if changed:
        trial[list(changed)] = switch_score("overrides", [cases[k] for k in changed], list(changed.values()))
    compare("Routed", trial, original)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.14)
    gate = AcousticGate(args)
    if not args.learned:
        cases, _ = source_cases(args)
        margins = gate.margins([x[0] for x in cases])
        gate.threshold = .5 if gate.late else calibrate(margins, cases)
        print("Calibration", gate.threshold, "routed",
              dict(Counter(c[3] for c, x in zip(cases, margins, strict=True) if x > gate.threshold)), flush=True)
        del cases
    model = load(args.parakeet, args.fastconformer, durations=args.durations)
    if args.update:
        model = adapted(model, args.update)
    golden(args, gate, model)
    parliament(args, gate, model)
    if args.fleurs:
        fleurs(args, gate, model)
    if args.test:
        singapore(args, gate, model)
    print("Route peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 3), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("router", "acoustic", "pool", "data", "narration", "yue-dev", "golden",
                "parakeet", "baseline", "parliament"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("fastconformer", "test", "source", "paired", "fleurs", "update", "learned"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--durations", action="store_true")
    p.add_argument("--late", action="store_true", help="Require an all-English draft from the frozen multilingual CTC")
    p.add_argument("--min-seconds", type=float, default=8.)
    p.add_argument("--batch", type=int, default=12)
    run(p.parse_args())
