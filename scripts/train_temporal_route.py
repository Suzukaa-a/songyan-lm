#!/usr/bin/env python3
"""Train a four-way early acoustic gate on complete recordings and short turns.

Usage: python scripts/train_temporal_route.py --speech readSpeech --pool pool --acoustic sense_small \
    --dialogue realDialogue --narration spokenR4 --cantonese DIR --yue-dev DIR \
    --continuous uncutTraining fastContinuous englishContinuous --data sourceDev \
    --golden public_eval --out temporalRoute --preflight
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
from time import monotonic

import torch
from torch.nn import functional as F

from read_encyclopedia import TRAIN
from songyan_omni.ctc_refinement import SenseVoiceFeatures
from songyan_omni.english_gate import prefix_features
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.speech_curriculum import continuous_training
from songyan_omni.speech_mode import TemporalSpeechMode
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_batches import SpeechStream, read_record
from train_english_gate import dev_bank
from validate_conditional_speech import route_for_conversation


class Mix:
    def __init__(self, args):
        self.rng = random.Random(args.seed)
        self.base = SpeechStream(args.speech, args.batch, seed=args.seed, workers=5,
                                 silence=0., concat=.1, hotwords=0., dense_csw=.33,
                                 long_form=.1, limit_seconds=32.,
                                 speech_shares=dict(cmn=23., csw=26., en=20., regional_cmn=11., yue=20.))
        self.workers = ThreadPoolExecutor(4)
        self.rows = defaultdict(list)
        self.counts = Counter()
        for k,r in continuous_training(args.continuous):
            self.rows["continuous"].append((args.speech, r, 2 if k == "en" else 0))
        with (args.yue_dev/"dev.jsonl").open() as f:
            reserved = {r["video"] for r in map(json.loads, f)}
        with (args.cantonese/"language.jsonl").open() as f:
            for r in map(json.loads, f):
                if r["video"] in reserved:
                    raise ValueError("Cantonese speaker group overlaps held-out audio")
                self.rows["yue"].append((args.cantonese, r, 3))
        for root in (args.dialogue, args.narration):
            with (root/"train.jsonl").open() as f:
                for r in map(json.loads, f):
                    if root == args.narration:
                        if not r["group"].startswith("narrated_") or r["voice"] not in TRAIN["en" if r["lang"] == "en" else "zh"]:
                            continue
                        key, label = "read", 2 if r["lang"] == "en" else 1
                    else:
                        if r["is_synth"] or r["group"] not in ("en", "csw"):
                            raise ValueError("Expected original training turns")
                        key, label = "dialogue", 0
                    if r.get("val_bucket") or is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r):
                        raise ValueError("Unexpected speech source")
                    self.rows[key].append((root, r, label))
        print("Temporal pool", {k:len(v) for k,v in self.rows.items()}, flush=True)

    def sample(self, key):
        choices = self.rows[key]
        index = self.counts[key] % len(choices)
        if not index:
            self.rng.shuffle(choices)
        self.counts[key] += 1
        root, row, label = choices[index]
        return self.workers.submit(read_record,root,row), label

    def batch(self, step):
        extra = [self.sample(key) for key in ("yue","dialogue","read","read",
                                              "continuous" if step%2 else "yue")]
        waves, texts, langs, _ = self.base.batch()
        if any(is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r)
               for group in self.base.current_records for r in group):
            raise ValueError("Unexpected training source")
        labels = [route_for_conversation(t, l, records, regional=True)
                  for t, l, records in zip(texts, langs, self.base.current_records, strict=True)]
        for future, label in extra:
            waves.append(future.result())
            labels.append(label)
        return waves, labels

    def close(self):
        self.workers.shutdown()
        self.base.close()


@torch.no_grad()
def inspect(gate, bank, step):
    features, cases = bank
    scores = torch.cat([gate(*part) for part in features]).cpu()
    counts, routed = Counter(), Counter()
    for (_, _, _, key), decision in zip(cases, scores.argmax(-1).tolist(), strict=True):
        counts[key] += 1
        routed[key] += decision == 0
    print("Temporal dev", step, {k:[routed[k],n] for k,n in counts.items()}, flush=True)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.14)
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    speech = SenseVoiceFeatures(args.acoustic, tok, torch.device("cuda"), itn=False)
    gate = TemporalSpeechMode(depth=args.depth).cuda()
    print("Temporal prefix", args.depth, "frozen step 0, trainable", sum(p.numel() for p in gate.parameters()), flush=True)
    opt = torch.optim.AdamW(gate.parameters(), weight_decay=.015, fused=True)
    stream = Mix(args)
    weights = torch.tensor([1.,1.1,1.,1.65], device="cuda")
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=False)
        training = {k:v for k,v in vars(args).items() if k not in ("yue_dev","data","golden","min_seconds")}
        (args.out/"config.json").write_text(json.dumps(training, default=str, indent=2))
    start = monotonic()
    try:
        bank = None if args.preflight else dev_bank(args, speech)
        steps = 32 if args.preflight else args.steps
        labels_seen = Counter()
        for step in range(1, steps+1):
            waves, labels = stream.batch(step)
            labels_seen.update(labels)
            features = prefix_features(speech,waves,args.depth)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = args.lr*min(1.,step/90)*(.56+.44*math.cos(math.pi*step/args.steps))
            scores = gate(*features)
            loss = F.cross_entropy(scores,torch.tensor(labels,device="cuda"),weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step in (1,32,100,steps) or step%250 == 0:
                print("Temporal step", step, round(loss.item(),4), "GiB", round(torch.cuda.max_memory_allocated()/2**30,3),
                      "elapsed",round(monotonic()-start,2),"labels",dict(labels_seen),
                      "draws",dict(stream.base.counts),dict(stream.counts),flush=True)
            if bank is not None and (step%args.save_every == 0 or step==steps):
                inspect(gate,bank,step)
                path = args.out/f"step_{step:06d}.pt"
                tmp = path.with_suffix(".partial")
                torch.save(dict(step=step,spec=gate.spec,model=gate.state_dict(),optimizer=opt.state_dict()),tmp)
                tmp.replace(path)
                print("Saved", path, path.stat().st_size,flush=True)
    finally:
        stream.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("pool","acoustic","speech","dialogue","narration","cantonese","out","data","golden","yue-dev"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--continuous", required=True, nargs="+", type=Path)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--seed", type=int, default=3370)
    parser.add_argument("--preflight", action="store_true")
    parser.set_defaults(min_seconds=0.)
    run(parser.parse_args())

