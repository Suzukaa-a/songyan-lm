#!/usr/bin/env python3
"""Train an acoustic English switch while leaving both ASR models frozen.

Usage: python scripts/train_english_gate.py --speech readSpeech --pool pool --acoustic sense_small \
    --spoken variedTraining --archives 5 --continuous uncutTraining fastContinuous englishContinuous \
    --dialogue realDialogue --narration spokenR4 --data sourceDev --golden public_eval \
    --yue-dev DIR --out localGate --preflight
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
from time import monotonic

import numpy as np
import torch

from index_spoken_windows import recordings
from read_encyclopedia import TRAIN
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.english_gate import EnglishGate, prefix_features, language_loss
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.speech_curriculum import continuous_training
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream, read_record
from validate_conditional_speech import source_cases
from validate_english_route import calibrate


def label(text, lang):
    han = bool(re.search(r"[\u3400-\u9fff]", text))
    latin = bool(re.search("[a-zA-Z]", text))
    if han and latin:
        return 0, -1
    if lang == "en" and latin and not han:
        return 1, 1
    return 0, 0 if han else -1


class DiverseSpeech:
    def __init__(self, args):
        self.rng = random.Random(args.seed+3)
        self.stream = SpeechStream(args.speech, args.batch, seed=args.seed, workers=4, silence=.02,
                                   concat=.12, hotwords=0., dense_csw=.33, long_form=.08, limit_seconds=32.,
                                   speech_shares=dict(cmn=15., csw=32., en=35., regional_cmn=6., yue=12.))
        self.pools = defaultdict(list)
        self.workers = ThreadPoolExecutor(4)
        self.positions = Counter()
        self.counts = Counter()
        for name, r in continuous_training(args.continuous):
            self.pools[name].append((args.speech, r))
        for r in recordings(args.spoken, args.archives):
            self.pools["varied"].append((args.spoken, r))
        for folder in (args.dialogue, args.narration):
            with (folder/"train.jsonl").open() as f:
                for r in map(json.loads, f):
                    if folder == args.narration:
                        if r["group"] != "narrated_en" or r["voice"] not in TRAIN["en"]:
                            continue
                        group = "read"
                    else:
                        if r["is_synth"] or not r["is_csw"]:
                            continue
                        group = "mixed"
                    if r.get("val_bucket") or is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r):
                        raise ValueError("Invalid training source")
                    self.pools[group].append((folder, r))
        for v in self.pools.values():
            self.rng.shuffle(v)
        print("Gate pool", {k: len(v) for k, v in self.pools.items()}, flush=True)

    def take(self, group):
        choices = self.pools[group]
        i = self.positions[group]
        if i == len(choices):
            self.rng.shuffle(choices)
            i = 0
        self.positions[group] = i+1
        root, r = choices[i]
        self.counts[group] += 1
        return self.workers.submit(read_record, root, r), label(r["text"], r["lang"])

    def batch(self, step):
        groups = ["mixed", "mixed", "varied", "read", "csw" if step % 2 == 0 else "en"]
        if step % 3 == 0:
            groups.append("cmn")
        extra = [self.take(k) for k in groups]
        waves, text, langs, _ = self.stream.batch()
        if any(uses_qwen_asr_transcript(r) or is_blacklisted_source(r["source"])
               for rows in self.stream.current_records for r in rows):
            raise ValueError("Unexpected training transcript")
        labels = [label(t, l) for t, l in zip(text, langs, strict=True)]
        for wave, target in extra:
            waves.append(wave.result())
            labels.append(target)
        # Matched positive and negative joins keep a mere pause or a speaker
        # change from becoming the detector's shortcut.
        positives = [x for x, y in zip(waves, labels) if y[0] and 4*16000 < len(x) <= 26*16000]
        for target in (0, 1):
            short = [x for x, y in zip(waves, labels) if y[1] == target and 9600 < len(x) < 7*16000]
            if positives and short:
                a, b = self.rng.choice(positives), self.rng.choice(short)
                if self.rng.random() < .5:
                    a, b = b, a
                waves.append(np.concatenate((a, np.zeros(self.rng.randint(0, 6000), np.float32), b)))
                labels.append((target, 1 if target else -1))
        return waves, *zip(*labels)

    def close(self):
        self.workers.shutdown()
        self.stream.close()


@torch.no_grad()
def dev_bank(args, speech):
    cases, _ = source_cases(args)
    eligible = [c for c in cases if len(c[0]) >= args.min_seconds*16000]
    features = []
    for i in range(0, len(eligible), 24):
        waves = [row[0] for row in eligible[i:i+24]]
        states, mask = prefix_features(speech, waves, args.depth)
        features.append((states.detach(), mask.detach()))
    return features, [(None, None, c[2], c[3]) for c in eligible]


@torch.no_grad()
def validate(model, bank, step):
    features, cases = bank
    scores = torch.cat([model(*part)[0] for part in features]).cpu().numpy()
    margin = calibrate(scores, cases)
    decisions = [row[3] for v, row in zip(scores, cases, strict=True) if v > margin]
    print("Gate calibration", step, "threshold", round(margin, 5), "kept", dict(Counter(decisions)), flush=True)
    return margin


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.105)
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    gate = EnglishGate(depth=args.depth).cuda()
    print("Gate prefix", args.depth, "of", sum(len(x) for x in
          (speech.encoder.encoders0, speech.encoder.encoders, speech.encoder.tp_encoders)),
          "frozen, trainable", sum(p.numel() for p in gate.parameters()), "step 0", flush=True)
    opt = torch.optim.AdamW(gate.parameters(), weight_decay=.01, fused=True)
    stream = DiverseSpeech(args)
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    start = monotonic()
    try:
        bank = None if args.preflight else dev_bank(args, speech)
        steps = 24 if args.preflight else args.steps
        count = Counter()
        for step in range(1, steps+1):
            waves, labels, local = stream.batch(step)
            features = prefix_features(speech, waves, args.depth)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = args.lr*min(1., step/60)*(.6+.4*math.cos(math.pi*step/args.steps))
            loss = language_loss(gate(*features), labels, local)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            count.update(labels)
            if step in (1, 24, 100, steps) or step % 250 == 0:
                print("Gate step", step, round(loss.item(), 4), "GiB", round(torch.cuda.max_memory_allocated()/2**30, 3),
                      "elapsed", round(monotonic()-start, 2), "positive", count[1], "negative", count[0],
                      "draws", dict(stream.stream.counts), dict(stream.counts), flush=True)
            if bank is not None and (step % args.save_every == 0 or step == steps):
                threshold = validate(gate, bank, step)
                spec = dict(**gate.spec, threshold=threshold, min_seconds=args.min_seconds)
                output = args.out/f"step_{step:06d}.pt"
                tmp = output.with_suffix(".partial")
                torch.save(dict(step=step, model=gate.state_dict(), optimizer=opt.state_dict(), spec=spec), tmp)
                tmp.replace(output)
                print("Saved", output, output.stat().st_size, flush=True)
    finally:
        stream.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("pool", "acoustic", "speech", "narration", "dialogue", "spoken", "out", "data", "golden", "yue-dev"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--continuous", type=Path, nargs="+", required=True)
    p.add_argument("--archives", type=int, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--min-seconds", type=float, default=4.)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--lr", type=float, default=.0015)
    p.add_argument("--seed", type=int, default=12782)
    p.add_argument("--preflight", action="store_true")
    run(p.parse_args())
