#!/usr/bin/env python3
"""Cache frozen acoustic features and an independent teacher's preferences on training examples.

Usage: PYTHONPATH=src:scripts:experts/FireRedASR2S python scripts/prepare_audio_preferences.py \
    --experiment lectureTransfer --teacher experts/FireRed2 --aishell readAishell \
    --out /dev/shm/songyan/trainPreferences
Only published training splits enter the teacher. The output is temporary and can be
rebuilt from the training manifest. No teacher transcript replaces a reference.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from audit_decoder_choices import han, token_locations
from audit_reading_fusion import spellings
from calibrate_reading_fusion import labeled_slots
from pack_mandarin_readings import SOURCES
from songyan_omni.aed_transfer import AedGuide, aed_labels, printable_symbols
from songyan_omni.data_utils import to_simplified
from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.routed_acoustic import acoustic_forward
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, UNK_ID
from songyan_omni.unified_batches import bucket, read_record
from train_bilingual_transfer import AudioBatches
from train_shared_readout import fixed_speech
from train_switch_density import setup


@lru_cache(maxsize=32768)
def simple(c):
    return to_simplified(c)


def acoustic_peaks(pieces, top, scores):
    text, options = spellings(pieces, top, scores)
    frames, raw = [], []
    for idx, group in groupby(range(len(top)), lambda i: top[i][0]):
        if idx:
            best = max(group, key=lambda i: scores[i][0])
            raw.append(pieces[idx])
            frames.extend([best]*len(pieces[idx]))
    raw = "".join(raw)
    start = len(raw)-len(raw.lstrip())
    if len(raw.strip()) != len(text):
        return text, [{} for _ in text], [0]*len(text)
    return text, options, frames[start:start+len(text)]


@torch.inference_mode()
def observe(draft, waves):
    z, n, h, _ = acoustic_forward(draft, waves)
    first = z.argmax(-1)
    scores, ids = z.topk(8, dim=-1)
    ids[..., 0] = first
    del z
    # For each peak keep the output of the main and timing stacks. At runtime
    # only the frames in the current utterance are needed.
    def quantize(x):
        x = F.layer_norm(x.float(), (512,))
        return (16.*x).round().clamp(-127, 127).to(torch.int8)
    features = torch.cat((quantize(draft.taps.states[50]), quantize(h)), -1).cpu().numpy()
    result = []
    for length, top, costs, states in zip(n, ids.tolist(), scores.tolist(), features, strict=True):
        text, choices, peaks = acoustic_peaks(draft.speech.pieces, top[:length], costs[:length])
        result.append((text, choices, states[peaks]))
    return result


def student_slots(tok, text, choices):
    # The first draft controls the sequence, including English, punctuation and
    # all gaps. Only one-character speech alternatives may change the output.
    words, slots = [], []
    ids = tok.unicode_char_to_id
    pos = 0
    while pos < len(text):
        char = text[pos]
        if not han(char):
            end = pos+1
            while end < len(text) and not han(text[end]):
                end += 1
            words.extend(tok.encode(text[pos:end]))
            pos = end
            continue
        original = ids.get(char, UNK_ID)
        if original != UNK_ID:
            candidates = {}
            for raw, gap in choices[pos].items():
                c = simple(raw)
                if c != char and c in ids and han(c):
                    candidates[c] = min(candidates.get(c, float("inf")), float(gap))
            if candidates:
                order = [char, *sorted(candidates, key=candidates.get)[:7]]
                slots.append((pos, len(words), order, [ids[c] for c in order],
                              [0., *[candidates[c] for c in order[1:]]]))
        words.append(original)
        pos += 1
    return words, slots


def supervision(tok, item, ref, teacher, alphabet, columns):
    text, choices, hidden = item
    words, slots = student_slots(tok, text, choices)
    if not slots or len(words)>384:
        return None
    hard = labeled_slots(text, ref)
    if not hard:
        return None
    ids, scores = teacher
    offsets = dict(token_locations(text, ids, alphabet))
    labels = []
    for index, pos, order, alternatives, gaps in slots:
        target = order.index(hard[index]) if hard.get(index) in order else -100
        step = offsets.get(index)
        # Unknown symbols have no teacher score. They can still be correct human labels.
        soft = None
        if step is not None and all(c in columns for c in order):
            value = scores[step,[columns[c] for c in order]].astype(np.float32)
            soft = np.clip(value-value.max(), -32., 0.)
        labels.append((index, pos, alternatives, gaps, target, soft))
    if not any(row[4] >= 0 for row in labels):
        return None
    return words, labels, hidden


def pack(examples):
    count = sum(len(row[1]) for row,_ in examples)
    words, lengths, groups = [], [], []
    speaker = np.empty((count,1024), dtype=np.int8)
    positions = np.empty(count, dtype=np.int16)
    gold = np.empty(count, dtype=np.int8)
    options = np.zeros((count,8), dtype=np.int16)
    costs = np.zeros((count,8), dtype=np.float16)
    teacher = np.full((count,8), -64., dtype=np.float16)
    j = 0
    for (tokens, labels, features), group in examples:
        words.extend(tokens)
        lengths.append((len(tokens),len(labels)))
        groups.append(group)
        for index, pos, ids, gaps, target, soft in labels:
            speaker[j] = features[index]
            positions[j] = pos
            gold[j] = target
            options[j,:len(ids)] = ids
            costs[j,:len(ids)] = gaps
            if soft is not None:
                teacher[j,:len(ids)] = soft
            j += 1
    return dict(words=np.asarray(words,dtype=np.int16), lengths=np.asarray(lengths,dtype=np.int32),
                groups=np.asarray(groups), features=speaker, positions=positions, labels=gold,
                choices=options, costs=costs, teacher=teacher)


def training(args,cfg):
    original = AudioBatches(cfg)
    rows = []
    for name, group in original.samples.items():
        if name != "en":
            rows.extend(group)
    with (args.aishell/"train.jsonl").open() as f:
        for row in map(json.loads,f):
            if row["source"] != SOURCES["aishell1"]:
                raise ValueError("Unexpected reading source")
            rows.append((args.aishell,row))
    rows = [(p,r) for p,r in rows if 2 <= r["duration"] <= 34.]
    if any(r.get("val_bucket") or r.get("is_synth") or uses_qwen_asr_transcript(r)
           or is_blacklisted_source(r["source"]) for _,r in rows):
        raise ValueError("Training requires approved recordings only")
    print("Training utterances",len(rows),dict(Counter(bucket(r) for _,r in rows)),
          "hours",round(sum(r["duration"] for _,r in rows)/3600,2),flush=True)
    rows.sort(key=lambda v:v[1]["duration"])
    batches = [rows[i:i+args.batch] for i in range(0,len(rows),args.batch)]
    random.Random(args.seed).shuffle(batches)
    return batches[:args.limit] if args.limit else batches


def read(group):
    return [read_record(root, r) for root,r in group]


def run(args):
    start = monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_float32_matmul_precision("high")
    cfg = setup(args.experiment)
    batches = training(args,cfg)
    args.out.mkdir(exist_ok=True,parents=True)
    config = args.out/"config.json"
    info = json.dumps(dict(**vars(args),batches=len(batches),block=48),default=str,indent=2)
    if config.exists() and config.read_text()!=info:
        raise ValueError("Use the original training corpus")
    config.write_text(info)
    tok = SongyanUnifiedTokenizer.load(cfg.pool/"tokenizer.json")
    teacher = AedGuide(args.teacher,torch.device("cuda"))
    alphabet = {i:raw.decode() for i,raw in printable_symbols(args.teacher/"dict.txt").items()}
    columns = {c:i for i,c in alphabet.items() if han(c)}
    with fixed_speech(cfg) as draft, ThreadPoolExecutor(4) as pool, torch.inference_mode():
        for j in range(0,len(batches),48):
            path = args.out/f"audio_{j:06d}.npz"
            if path.exists():
                continue
            chunk = batches[j:j+48]
            queue = {i:pool.submit(read, group) for i,group in enumerate(chunk[:4])}
            examples = []
            for i,group in enumerate(chunk):
                waves = queue.pop(i).result()
                if i+4<len(chunk):
                    queue[i+4] = pool.submit(read,chunk[i+4])
                observed = observe(draft,waves)
                memory, _, mask = teacher.encode(waves)
                x,y = aed_labels(teacher.tokenizer,[row[0] for row in observed],memory.device)
                logits = teacher.predict(memory,mask,x).half().cpu().numpy()
                for (_,rec), item, ids, scores in zip(group,observed,y.tolist(),logits,strict=True):
                    sample = supervision(tok,item,rec["text"],(ids,scores),alphabet,columns)
                    if sample is not None:
                        examples.append((sample,bucket(rec)))
                del logits, observed, memory
            values = pack(examples)
            tmp = path.with_suffix(".partial.npz")
            np.savez(tmp,**values)
            tmp.replace(path)
            print("Audio preferences",j+len(chunk),"of",len(batches),"slots",len(values["labels"]),
                  "changed",int((values["labels"]>0).sum()),"teacher",int((values["teacher"].max(1)>-64).sum()),
                  "sources",dict(Counter(values["groups"].tolist())),"peak",round(torch.cuda.max_memory_allocated()/2**30,2),
                  "seconds",round(monotonic()-start,2),flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment","teacher","aishell","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--limit",type=int)
    p.add_argument("--seed",type=int,default=6412)
    run(p.parse_args())
