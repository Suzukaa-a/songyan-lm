#!/usr/bin/env python3
"""Fit an optional disfluency readout to the frozen, routed speech encoder.

Usage: python scripts/train_marker_head.py --pool pool --speech readSpeech --acoustic sense_small \
    --base turnRouted/step_001400.pt --router styleCue/probe.pt --mixed wholeDepth/step_002500.pt \
    --continuous uncutTraining fastContinuous englishContinuous --data sourceDev --golden public_eval \
    --narration spokenR4 --out verbatimGate --preflight
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
from time import monotonic

import torch

from analyze_unified_csw import align
from eval_upper_expert import route_at_trunk
from songyan_omni.acoustic_vocabulary import collapse_path
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.disfluency import MarkerHead, aligned_targets, candidates, choose, marker_loss, restore_markers
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.speech_curriculum import continuous_training
from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.unified_batches import SpeechStream, read_record
from train_long_speech import heldout, detect, load_detector
from train_shared_speech import supervision
from train_speech_mode import load_trunk
from validate_shared_speech import narration
from validate_source_speech import conversation


@contextmanager
def frozen_speech(args):
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    try:
        saved = torch.load(args.router, weights_only=True, map_location="cpu")
        router = EarlySpeechMode(saved["probe"], saved["depth"]).eval().cuda()
        fixed = torch.load(args.mixed, map_location="cpu", weights_only=True)
        expert = UpperExpert.from_shared(draft.speech.encoder, router.depth, fixed).eval().cuda().requires_grad_(False)
        print("Conversation", fixed["step"], router.depth, fixed["spec"]["rank"],
              len(fixed["spec"]["paths"]), "LoRA projections, frozen", flush=True)
        del fixed
        with trunk.attach(draft.speech.encoder) as routes, route_at_trunk(draft, router, {1: expert}, "normal"):
            yield draft, routes
    finally:
        draft.close()


class NaturalSpeech:
    def __init__(self, args, markers):
        self.root = args.speech
        self.rng = random.Random(args.seed+1697)
        self.pools = defaultdict(list)
        self.counts = Counter()
        self.positions = Counter()
        with (args.speech/"train.jsonl").open() as f:
            for row in map(json.loads, f):
                if (row["lang"] != "cmn" or row.get("is_synth") or not 4 <= row["duration"] <= 31
                        or not any(c in row["text"] for c in markers)):
                    continue
                if row.get("val_bucket") or uses_qwen_asr_transcript(row) or is_blacklisted_source(row["source"]):
                    continue
                self.pools["marked"].append(row)
        for name, row in continuous_training(args.continuous):
            self.pools[name].append(row)
        for pool in self.pools.values():
            self.rng.shuffle(pool)
        print("Supplement", {k: len(v) for k, v in self.pools.items()}, flush=True)
        self.stream = SpeechStream(args.speech, args.batch, seed=args.seed, workers=4, silence=.02,
                                   concat=.12, hotwords=0., dense_csw=.33, long_form=.12, limit_seconds=32.,
                                   speech_shares=dict(cmn=28., csw=32., regional_cmn=7., yue=13., en=20.))
        self.workers = ThreadPoolExecutor(4)

    def next_row(self, key):
        rows = self.pools[key]
        if self.positions[key] == len(rows):
            self.rng.shuffle(rows)
            self.positions[key] = 0
        row = rows[self.positions[key]]
        self.positions[key] += 1
        self.counts[key] += 1
        return self.workers.submit(read_record, self.root, row), row["text"]

    def batch(self, step):
        groups = ["marked"]*4+["cmn", ("en" if step % 3 == 0 else "csw")]
        extra = [self.next_row(k) for k in groups]
        waves, texts, _, _ = self.stream.batch()
        if any(uses_qwen_asr_transcript(r) or is_blacklisted_source(r["source"])
               for rows in self.stream.current_records for r in rows):
            raise ValueError("Unexpected training source")
        for wave, text in extra:
            waves.append(wave.result())
            texts.append(text)
        return waves, texts

    def close(self):
        self.workers.shutdown()
        self.stream.close()


@torch.no_grad()
def dev_bank(args, draft, routes, ids):
    samples = [row for row, _ in conversation(args.data, args.golden)]
    samples.extend(heldout(args.speech, args.dev_per_group, join_limit=32*16000))
    samples.extend(narration(args.narration))
    samples.sort(key=lambda r: len(r[0]))
    detector = load_detector(args.pool/"voice.pt")
    bank = []
    for i in range(0, len(samples), 24):
        chunk = samples[i:i+24]
        routes.clear()
        z, sizes, h, q = acoustic_forward(draft, [r[0] for r in chunk])
        live = (detect(detector, h, q, sizes) >= math.log(.0001/.9999)).tolist()
        refs = [r[1:] for r in chunk]
        bank.append(({k: t.contiguous() for k, t in draft.taps.states.items()}, sizes,
                     candidates(z, ids), live, refs))
    print("Marker dev", len(samples), dict(Counter(r[-1] for r in samples)), flush=True)
    return bank


@torch.no_grad()
def validate(head, speech, bank, step, weight, *, radius=None):
    ids = head.indices(speech.pieces)
    markers = set(head.spec["markers"])
    readouts = [head(taps, sizes) for taps, sizes, *_ in bank]
    if radius is not None:
        from songyan_omni.disfluency import separated
        bank = [(taps, sizes, separated(cache, raw, ids, sizes, radius), live, refs)
                for (taps, sizes, cache, live, refs), raw in zip(bank, readouts, strict=True)]
    grid = (0., 1., 2., 3., 4.) if weight else (-1., 0., 1., 2.)
    for bias in ((20.,) if step == 0 else grid):
        groups = defaultdict(list)
        total = Counter()
        for raw, (_, sizes, cache, live, refs) in zip(readouts, bank, strict=True):
            paths = choose(cache, raw, ids, bias).tolist()
            for path, n, accept, (ref, lang, group) in zip(paths, sizes, live, refs, strict=True):
                hyp = speech.tokenizer.decode(collapse_path(path[:n], speech.destination)).strip() if accept else ""
                if group == "quiet":
                    total["false"] += int(bool(hyp))
                    continue
                groups[group].append(compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False))
                if not any(c in ref or c in hyp for c in markers):
                    continue
                r, h = tokenize_for_mer(ref, lang=lang), tokenize_for_mer(hyp, lang=lang)
                pos, insert, _ = align(r, h)
                total["units"] += sum(c in markers for c in r)
                total["missing"] += sum(c in markers and j is None for c, j in zip(r, pos))
                total["extra"] += sum(h[j] in markers for _, j in insert)
                total["wrong"] += sum(j is not None and h[j] != c and (c in markers or h[j] in markers)
                                      for c, j in zip(r, pos))
        summary = {k: round(100*sum(v)/len(v), 3) for k, v in groups.items()}
        print("Marker dev results", step, bias, dict(total), summary, flush=True)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.48)
    with frozen_speech(args) as (draft, routes):
        speech = draft.speech
        graph = SurfaceCTC(speech.pieces, partial_han=True)
        head = MarkerHead(width=args.width).cuda()
        ids = head.indices(speech.pieces)
        print("Marker head", sum(p.numel() for p in head.parameters()), head.spec, "step 0", flush=True)
        opt = torch.optim.AdamW(head.parameters(), weight_decay=.01, fused=True)
        stream = NaturalSpeech(args, head.spec["markers"])
        try:
            bank = None
            if not args.preflight:
                args.out.mkdir(parents=True, exist_ok=False)
                settings = {k: v for k, v in vars(args).items() if k not in ("data", "golden", "router", "mixed")}
                settings.update(calibration=args.router, shared=args.mixed)
                (args.out/"config.json").write_text(json.dumps(settings, default=str, indent=2))
                bank = dev_bank(args, draft, routes, ids)
                validate(head, speech, bank, 0, args.weight)
            peaks = restored = 0
            start = monotonic()
            steps = 24 if args.preflight else args.steps
            for step in range(1, steps+1):
                waves, texts = stream.batch(step)
                routes.clear()
                with torch.no_grad():
                    z, sizes, _, _ = acoustic_forward(draft, waves)
                raw = head(draft.taps.states, sizes)
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = args.lr*min(1., step/80)*(.6+.4*math.cos(math.pi*step/args.steps))
                if args.weight:
                    target, active = aligned_targets(graph, z, sizes, texts, ids)
                    blank = z.argmax(-1) == 0
                    loss = marker_loss(raw, target, blank, args.weight)
                    peaks += (target > 0).sum().item()
                    restored += ((target > 0) & blank).sum().item()
                else:
                    loss, active = supervision(graph, restore_markers(z, raw, ids), sizes, texts)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if step in (1, 24, 100, steps) or step % 250 == 0:
                    print("Marker step", step, round(loss.item(), 4), "active", round(active.item(), 4),
                          "norm", round(norm.item(), 5), "peaks", peaks, "on_blank", restored,
                          "GiB", round(torch.cuda.max_memory_allocated()/2**30, 3),
                          "elapsed", round(monotonic()-start, 2), "draws", dict(stream.stream.counts),
                          dict(stream.counts), flush=True)
                if bank is not None and (step % args.save_every == 0 or step == steps):
                    output = args.out/f"step_{step:06d}.pt"
                    tmp = output.with_suffix(".partial")
                    torch.save(dict(step=step, model=head.state_dict(), optimizer=opt.state_dict(), spec=head.spec), tmp)
                    tmp.replace(output)
                    print("Saved", output, output.stat().st_size, flush=True)
                    validate(head, speech, bank, step, args.weight)
        finally:
            stream.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "speech", "narration", "out", "base", "mixed", "router", "data", "golden"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--continuous", type=Path, nargs="+", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--dev-per-group", type=int, default=80)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=837567)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--lr", type=float, default=.0015)
    p.add_argument("--weight", type=float, default=0., help="Positive weight for reference-aligned training")
    p.add_argument("--preflight", action="store_true")
    run(p.parse_args())

