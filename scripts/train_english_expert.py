#!/usr/bin/env python3
"""Adapt English FastConformer on isolated, transcribed speech. No raw evaluation labels enter training.

Usage: python scripts/train_english_expert.py --parakeet DIR --fastconformer MODEL.nemo \
    --speech readConnected --uncut englishContinuous --spoken variedTraining --archives 5 \
    --data sourceDev --narration spokenR4 --golden public_eval --out englishBranch --preflight
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import tarfile
from time import monotonic

import numpy as np
import torch

from compare_english_acoustics import load, decode
from index_spoken_windows import recordings
from read_encyclopedia import TRAIN
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.english_expert import attach, competing_words, fold, objective, spoken_text
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import read_record
from validate_shared_speech import narration
from validate_source_speech import conversation, readings


def tokenizer(path, words):
    import sentencepiece as spm
    with tarfile.open(path) as files:
        name = next(name for name in files.getnames() if name.endswith("tokenizer.model"))
        sp = spm.SentencePieceProcessor(model_proto=files.extractfile(name).read())
    if [sp.id_to_piece(i) for i in range(len(sp))] != words:
        raise ValueError("Acoustic readout and tokenizer differ")
    return sp


def groups(args):
    with (args.narration/"dev.jsonl").open() as f:
        held = {r["id"] for r in map(json.loads, f) if r["group"] == "narrated_en"}
    for root in (args.speech, args.uncut, args.spoken):
        if root == args.spoken:
            source = recordings(root, args.archives)
        else:
            source = map(json.loads, (root/"train.jsonl").open())
        for r in source:
            if r.get("lang") != "en" or r.get("is_csw") or not 3. <= r["duration"] <= 35.:
                continue
            if (r.get("val_bucket") or "span" in r or "turn" in r or uses_qwen_asr_transcript(r)
                    or is_blacklisted_source(r["source"])):
                continue
            if r["group"] == "narrated_en":
                if (r["voice"] not in TRAIN["en"] or r["id"] in held
                        or r["source"] != "wikimedia/wikipedia:en:kokoro" or not r["is_synth"]):
                    raise ValueError("Held-out or unrecognized training narration")
                kind = "long_read" if r["duration"] >= 22 else "short_read"
            elif r.get("is_synth"):
                continue
            elif r["source"] == "espnet/yodas3.1:en" and r["label_source"] == "published transcript":
                kind = "long_real" if r["duration"] >= 22 else "conversation"
            elif r["source"].startswith("openslr/librispeech_asr:train."):
                kind = "book"
            elif r["source"] == "fsicoli/common_voice_22_0:en":
                kind = "everyday"
            else:
                continue
            text = spoken_text(r["text"], preserve_case=args.preserve_case)
            if text and len(text.split()) >= 3:
                yield kind, (root, r, text)


class Source:
    def __init__(self, args, sp):
        self.sp = sp
        self.rng = random.Random(args.seed)
        self.bank = defaultdict(list)
        self.taken, self.offset = Counter(), Counter()
        self.workers = ThreadPoolExecutor(5)
        for kind, item in groups(args):
            self.bank[kind].append(item)
        for rows in self.bank.values():
            self.rng.shuffle(rows)
        print("English pool", {k: (len(v), round(sum(x[1]["duration"] for x in v)/3600, 2))
                               for k, v in self.bank.items()}, flush=True)

    def get(self, kind, read=True):
        rows = self.bank[kind]
        for _ in range(len(rows)):
            if self.offset[kind] == len(rows):
                self.offset[kind] = 0
                self.rng.shuffle(rows)
            root, r, text = rows[self.offset[kind]]
            self.offset[kind] += 1
            ids = self.sp.encode(text)
            if not ids or self.sp.unk_id() in ids:
                continue
            needed = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if needed > int(r["duration"]/.08)-1:
                continue
            self.taken[kind] += 1
            if read:
                return self.workers.submit(read_record, root, r), ids
            return None
        raise ValueError("No representable English training examples for "+kind)

    def sample(self, step, read=True):
        # Rotate the smaller uncut bank. Narration is always one genuine
        # continuous synthesis, never a concatenation of short snippets.
        kinds = (["long_read"] * 4 + ["short_read"] * 2 + ["conversation"] * 2 +
                 ["book"] + ["everyday"] * 2 + ["long_real" if step % 3 == 1 else "book"])
        return [self.get(k, read) for k in kinds]

    def prepare(self, jobs, *, padded=False):
        waves, targets = zip(*[(wave.result(), ids) for wave, ids in jobs], strict=True)
        if padded:
            labels = torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in targets], batch_first=True,
                                                     padding_value=len(self.sp)).to("cuda")
        else:
            labels = torch.tensor([t for row in targets for t in row], dtype=torch.long, device="cuda")
        sizes = torch.tensor(list(map(len, targets)), dtype=torch.long)
        return list(waves), labels, sizes


def development(args):
    cases = [r for r in narration(args.narration) if r[2] == "en"]
    cases.extend(row for row, _ in readings(args.data, limit=100))
    cases.extend(row for row, _ in conversation(args.data, args.golden) if row[2] == "en")
    return sorted(cases, key=lambda row: -len(row[0]))


@torch.inference_mode()
def evaluate(bundle, cases, step):
    stats = defaultdict(list)
    model, prep, words = bundle
    model.eval()
    durations = hasattr(model, "joint")
    count = 32 if durations else 16
    for i in range(0, len(cases), count):
        batch = cases[i:i+count]
        waves = [case[0] for case in batch]
        if durations:
            from audit_duration_search import search
            inp = prep(waves, sampling_rate=16000, padding=True, return_attention_mask=True,
                       return_tensors="pt").to(model.device)
            out = model.encoder(**inp, output_attention_mask=True)
            paths, _ = search(model, out.last_hidden_state, out.attention_mask.sum(-1), 1)
            outputs = ["".join(words[i] for i in row if i < len(words)).replace("▁", " ").strip()
                       for row in paths[:, 0]]
        else:
            outputs = decode(bundle, waves)
        for (_, ref, _, key), hyp in zip(batch, outputs, strict=True):
            stats[key].append(100*compute_normalized_mer(ref, hyp, lang="en"))
    print("English dev", step, {k: round(float(np.mean(v)), 3) for k, v in stats.items()}, flush=True)


def contrastive_objective(model, stream, words, encoded, lengths, targets, sizes):
    from audit_duration_search import search
    from songyan_omni.duration_loss import lexical_margin, normalized_loss, sequence_costs
    rivals = []
    sources = []
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        paths, _ = search(model, encoded.float(), lengths, 1)
        labels = targets.cpu().tolist()
        for i, path in enumerate(paths[:,0]):
            draft = "".join(words[t] for t in path if t<len(words)).replace("▁"," ").strip()
            ref = stream.sp.decode(labels[i][:int(sizes[i])])
            phrase = competing_words(ref,draft)
            if not phrase:
                continue
            other = stream.sp.encode(phrase)
            if other and stream.sp.unk_id() not in other and other != labels[i][:int(sizes[i])]:
                rivals.append(torch.tensor(other))
                sources.append(i)
    total = sequence_costs(model, encoded, lengths, targets, sizes)
    positive = normalized_loss(total,sizes)
    if not rivals:
        return positive, 0, 0
    padded = torch.nn.utils.rnn.pad_sequence(rivals,batch_first=True,padding_value=len(words)).to(encoded.device)
    other_sizes = torch.tensor(list(map(len,rivals)))
    ix = torch.tensor(sources,device=encoded.device)
    negative = sequence_costs(model,encoded[ix],lengths[ix],padded,other_sizes)
    margin,keep = lexical_margin(total[ix], negative, sizes[sources])
    return positive+.03*margin, len(rivals), int(keep.sum())


def checkpoint(args, params, spec, optimizer, step):
    file = args.out/f"step_{step:06d}.pt"
    tmp = file.with_suffix(".partial")
    state = dict(updates={k: v.detach().cpu() for k, v in params.items()}, spec=spec, step=step,
                 optimizer=optimizer.state_dict())
    if args.durations:
        state.update(rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state())
    torch.save(state, tmp)
    tmp.replace(file)
    print("Saved", file, file.stat().st_size, flush=True)


def resume(args, params, spec, opt, stream):
    if not args.resume:
        return 0
    state = torch.load(args.resume, map_location="cpu", weights_only=True)
    config = json.loads((args.resume.parent/"config.json").read_text())
    config.setdefault("preserve_case", False)
    config.setdefault("decoder_only", False)
    config.setdefault("word_contrast", False)
    for name, value in vars(args).items():
        if name not in ("resume", "out", "preflight", "save_every") and str(value) != str(config.get(name)):
            raise ValueError("The training configuration changed at "+name)
    if spec != state["spec"] or params.keys() != state["updates"].keys():
        raise ValueError("English projection and checkpoint differ")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(state["updates"][name])
    opt.load_state_dict(state["optimizer"])
    if "rng" in state:
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
    for i in range(1, state["step"]+1):
        stream.sample(i, read=False)
    print("English restored", state["step"], spec, dict(stream.taken), flush=True)
    return state["step"]


def run(args):
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.19)
    torch.manual_seed(args.seed)
    bundle = load(args.parakeet, args.fastconformer, durations=args.durations)
    model, extractor, words = bundle
    sp = tokenizer(args.fastconformer, words)
    print("English base", len(model.encoder.layers), model.config.encoder_config.hidden_size,
          model.config.encoder_config.intermediate_size, "full attention", "blank", model.config.pad_token_id,
          "units", len(sp), "durations", getattr(model.config, "durations", None), flush=True)
    stream = Source(args, sp)
    spec = dict(decoder_only=True) if args.decoder_only else dict(first=args.first, rank=args.rank)
    if args.word_contrast:
        spec = dict(word_contrast=True)
    params = attach(model, **spec)
    opt = torch.optim.AdamW(list(params.values()), lr=args.lr, weight_decay=.01, fused=True)
    print("English trainable", spec, len(params), sum(v.numel() for v in params.values()), flush=True)
    done = resume(args, params, spec, opt, stream)
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.resume.parent == args.out))
        (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    cases = development(args)
    evaluate(bundle, cases, done)
    start = monotonic()
    history = []
    hours = 0.
    proposed = accepted = 0
    batch = stream.sample(done+1)
    steps = done+6 if args.preflight else args.steps
    for step in range(done+1, steps+1):
        waves, targets, sizes = stream.prepare(batch, padded=args.durations)
        if step < steps:
            batch = stream.sample(step+1)
        hours += sum(map(len, waves))/57_600_000
        inp = extractor(waves, sampling_rate=16000, padding=True, return_attention_mask=True,
                        return_tensors="pt").to("cuda")
        opt.zero_grad(set_to_none=True)
        progress = min(1., step / max(1, args.warmup))
        lr = args.lr * progress * (.6+.4*math.cos(math.pi*step/args.steps))
        opt.param_groups[0]["lr"] = lr
        with torch.autocast("cuda", torch.bfloat16):
            out = model.encoder(**inp, output_attention_mask=True)
            lengths = out.attention_mask.sum(-1)
            if args.durations:
                from songyan_omni.duration_loss import objective as duration_objective
                if args.decoder_only:
                    # cuDNN needs the recurrent reserve space for backpropagation.
                    model.decoder.lstm.train()
                if args.word_contrast:
                    loss, pairs, kept = contrastive_objective(model,stream,words,out.last_hidden_state,
                                                             lengths,targets,sizes)
                    proposed += pairs
                    accepted += kept
                else:
                    loss = duration_objective(model, out.last_hidden_state, lengths, targets, sizes)
            else:
                logits = model.ctc_head(out.last_hidden_state)
                loss = objective(logits, lengths.cpu(), targets, sizes, len(words))
        loss.backward()
        if args.preflight and args.decoder_only and step == done+1:
            for key, layer in (("embedding", model.decoder.embedding), ("history", model.decoder.lstm),
                               ("projection", model.decoder.decoder_projector)):
                norm = sum(p.grad.float().square().sum() for p in layer.parameters()).sqrt().item()
                if not math.isfinite(norm) or not norm:
                    raise RuntimeError("Missing duration prediction gradients for "+key)
                print("English decoder gradient", key, norm, flush=True)
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 2., error_if_nonfinite=True)
        opt.step()
        history.append(loss.detach().item())
        if step in (1, 6, 25) or step % 100 == 0 or step == steps:
            print("English step", step, "TDT" if args.durations else "CTC", round(float(np.mean(history)), 5), "norm", round(norm.item(), 4),
                  "GiB", round(torch.cuda.max_memory_allocated()/2**30, 3), "hours", round(hours, 3),
                  "elapsed", round(monotonic()-start, 1), "counts", dict(stream.taken), flush=True)
            if args.word_contrast:
                print("English contrasts",step,accepted,"of",proposed,"records",step-done,"batches",flush=True)
            history.clear()
        if not args.preflight and (step in (250, 500) or step % args.save_every == 0 or step == steps):
            checkpoint(args, params, spec, opt, step)
            evaluate(bundle, cases, step)
    stream.workers.shutdown()
    if args.preflight:
        model.eval()
        with torch.inference_mode():
            before = list(decode(bundle, waves))
            fold(model)
            after = list(decode(bundle, waves))
        print("English merged equal", sum(a == b for a, b in zip(before, after)), len(waves), flush=True)
        if before != after:
            raise ValueError("Folding changed decoded words")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("parakeet", "fastconformer", "speech", "uncut", "spoken", "data", "narration", "golden", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--archives", type=int, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=120)
    p.add_argument("--seed", type=int, default=40217)
    p.add_argument("--first", type=int, default=6)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=.00025)
    p.add_argument("--durations", action="store_true", help="Train the released 17-layer duration expert")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--word-contrast", action="store_true", help="Contrast published spellings with one observed error.")
    mode.add_argument("--decoder-only", action="store_true",
                   help="Freeze the audio and joint networks. Train only the duration model's token predictor.")
    p.add_argument("--preserve-case", action="store_true",
                   help="Keep original spelling and punctuation for case-sensitive English vocabularies")
    p.add_argument("--resume", type=Path)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if (args.decoder_only or args.word_contrast) and not (args.durations and args.preserve_case):
        p.error("Training the duration predictor needs --durations and --preserve-case")
    if args.preserve_case and not args.durations:
        p.error("The lowercase CTC vocabulary has no capitalized wordpieces")
    run(args)
