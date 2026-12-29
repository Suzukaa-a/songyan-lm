#!/usr/bin/env python3
"""Learn when to enable a mixed Mandarin-English residual from the frozen prefix.

Usage: python scripts/train_aed_switch_gate.py --source FireRedASR2-AED \
    --vectors step_001600.pt --calibration calEnc24.pt --train reviewAudio \
    --extension acousticMix --out switch.pt

With --frame-weight, align human transcripts only on the training split.
The exported classifier always reads the same frozen encoder prefix.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from mine_packed_switches import recording_key
from prepare_commute_audio import excerpts
from train_aed_language_gate import LanguageGate
from train_aed_presence import encoded
from train_long_aed import batches
from train_mobile_aed_qat import Recordings
from songyan_omni.aed_quant import enable_aed_activation8, quantize_aed, restore_aed_vectors
from songyan_omni.acoustic_alignment import pronunciation_posterior
from songyan_omni.aed_transfer import AedGuide, aed_labels
from songyan_omni.eval_isolator import normalize_for_isolation


def scripts(text):
    # Language tags can describe an entire session. A switch must occur
    # within this transcript to train the mixed-speech decision.
    return bool(re.search("[\u3400-\u9fff]", text)), bool(re.search("[A-Za-z]", text))


def parent_key(key):
    if not isinstance(key, str) or "\t" not in key:
        return key
    source, uid = key.split("\t", 1)
    m = re.fullmatch(r"(sg|nsc)_(\d+)_(\d+)(?:_\d+_\d+)?", uid)
    if m:
        return "nsc", int(m[2]), int(m[3])
    m = re.fullmatch(r"nsc4_SE(\d+)-SP\d+_\d+", uid)
    if m:
        return "nsc4", int(m[1])
    return recording_key({"source": source, "id": uid})


def selection(corpus, seed, *, preflight=False):
    rng = np.random.default_rng(seed)
    limits = {"cmn": 7200, "yue": 900, "regional_cmn": 500, "en": 1700, "csw": 6400}
    budgets = Counter()
    used, split = set(), {}
    fit, calibration = [], []
    for index in rng.permutation(corpus.train):
        _, parent, group, text = corpus.labels[index]
        if group not in limits or budgets[group] >= (64 if preflight else limits[group]):
            continue
        key = normalize_for_isolation(text)
        if key in used or not any(scripts(text)):
            continue
        used.add(key)
        source = parent_key(parent)
        if source not in split:
            split[source] = rng.integers(6) == 0
        (calibration if split[source] else fit).append(int(index))
        budgets[group] += 1
    print("Training source counts", dict(budgets), "fit", len(fit), "calibration", len(calibration), flush=True)
    return fit, calibration


def split_conversations(rows, seed):
    """Compare single and mixed speech from the same people on the same channel."""
    groups = defaultdict(lambda: defaultdict(list))
    sessions = {}
    for index, (_, key, _, text) in rows:
        uid = key.partition("\t")[2]
        parts = re.fullmatch(r"nsc4_SE(\d+)-SP(\d+)_\d+", uid)
        if not parts:
            raise ValueError("Expected a timed utterance with session and speaker identifiers")
        session, speaker = map(int, parts.groups())
        if sessions.setdefault(speaker, session) != session:
            raise ValueError("A matched speaker occurs in several sessions")
        groups[session][speaker].append((index, scripts(text)))

    paired = {}
    for session, speakers in groups.items():
        keep = []
        for utterances in speakers.values():
            # Without English-only turns, the channel or accent alone
            # can predict a switch whenever the network detects English.
            kinds = {kind for _, kind in utterances}
            if {(True, True), (False, True)} <= kinds:
                keep.extend(i for i, _ in utterances)
        if keep:
            paired[session] = keep
    if len(paired) < 6:
        raise ValueError("Use at least six sessions with both mixed and English turns")
    order = np.random.default_rng(seed).permutation(sorted(paired))
    size = len(order)//6
    return tuple([i for key in subset for i in paired[key]]
                 for subset in (order[2*size:], order[size:2*size], order[:size]))


def matched_speech(corpus, paths, seed):
    first = len(corpus.labels)
    existing = {normalize_for_isolation(item[3]) for item in corpus.labels}
    keys = {item[1] for item in corpus.labels}
    for path in paths:
        with gzip.open(path/"references.jsonl.gz", "rt") as f:
            rows = list(map(json.loads, f))
        for row, pcm in zip(rows, excerpts(path, "original"), strict=True):
            if row[1] in keys:
                raise ValueError("A matched recording already occurs in the original training split")
            keys.add(row[1])
            text = normalize_for_isolation(row[3])
            if text not in existing:
                corpus.labels.append(row)
                corpus.pcm.append(pcm)
                existing.add(text)
    split = split_conversations(enumerate(corpus.labels[first:], first), seed)
    for name, indices in zip(("fit", "calibration", "held"), split):
        print("Matched", name, dict(Counter(corpus.labels[i][2] for i in indices)), flush=True)
    return split


def cutoff(logits, targets, false_rate):
    # Each monolingual group needs its own bound. A global percentile
    # would let the larger group consume the other's false-positive budget.
    score = logits.amin(1)
    values = [score[targets[:, k] & ~targets[:, 1-k]] for k in range(2)]
    return torch.stack([torch.quantile(x, 1.-false_rate, interpolation="higher") for x in values]).max()


def prefix(args, *, full=False):
    guide = AedGuide(args.source, torch.device("cuda"))
    quantize_aed(guide.model, calibration=args.calibration)
    state = restore_aed_vectors(guide.model, args.vectors, args.calibration)
    if "attention" in state or "decoder_layers" in state["spec"] or not state["spec"]["activation8"]:
        raise ValueError("Use the original W4A8 acoustic checkpoint for language detection")
    enable_aed_activation8(guide.model)
    if not full:
        guide.model.encoder.layer_stack = guide.model.encoder.layer_stack[:-4]
    return guide


def script_lookup(path, device):
    rows = {}
    for line in path.read_text().splitlines():
        token, index = line.rsplit(maxsplit=1)
        rows[int(index)] = (False, False) if token.startswith("<") else scripts(token)
    return torch.tensor([rows[i] for i in range(len(rows))], device=device, dtype=torch.float32)


def script_spans(logits, lengths, labels, lookup):
    # CTC cannot place consecutive repeats without an intervening blank.
    # Ignore such short clips for alignment but keep their global supervision.
    keep = [i for i, seq in enumerate(labels)
            if seq and len(seq) + sum(a == b for a, b in zip(seq, seq[1:])) <= lengths[i]]
    votes = logits.new_zeros((*logits.shape[:2], 2), dtype=torch.float32)
    if keep:
        post, tokens, _ = pronunciation_posterior(
            logits[keep], [lengths[i] for i in keep], [labels[i] for i in keep])
        votes[keep] = post @ lookup[tokens]
    return votes


def local_loss(scores, weights):
    # Each language gets equal weight within a turn. One short switch
    # must not vanish among dozens of pieces from the other language.
    mass = weights.sum(1, keepdim=True)
    weight = weights / mass.clamp_min(1.)
    cost = F.softplus(-scores) + F.softplus(scores.flip(-1))
    return (cost*weight).sum() / (2*weight.sum()).clamp_min(1.)


@torch.no_grad()
def aligned_training(guide, corpus, ids, batch, lookup):
    frames, votes = [None]*len(ids), [None]*len(ids)
    rows = [(corpus.pcm[i], j) for j, i in enumerate(ids)]
    held = []
    start = monotonic()
    # The head sees only the prefix. The remaining four blocks provide
    # timing evidence for the training transcript, never an alternative text.
    with guide.model.encoder.layer_stack[-5].register_forward_hook(lambda _, x, y: held.append(y)):
        for j, (memory, n, keys) in enumerate(encoded(guide, rows, batch)):
            x = held.pop()
            _, labels = aed_labels(guide.tokenizer, [corpus.labels[ids[k]][3] for k in keys], "cpu")
            sequences = [row[row != -100].tolist()[:-1] for row in labels]
            lengths = n.tolist()
            spans = script_spans(guide.model.ctc.ctc_lo(memory), lengths, sequences, lookup)
            for item, span, count, pos in zip(x, spans, lengths, keys, strict=True):
                frames[pos] = item[:count].cpu()
                votes[pos] = span[:count].cpu()
            if j % 100 == 0:
                print("Aligned", j*batch+len(keys), len(ids), round(monotonic()-start, 1), flush=True)
    return frames, votes


@torch.no_grad()
def collect(guide, corpus, ids, batch):
    frames = [None] * len(ids)
    rows = [(corpus.pcm[i], j) for j, i in enumerate(ids)]
    start = monotonic()
    for j, (x, n, keys) in enumerate(encoded(guide, rows, batch)):
        for item, count, pos in zip(x, n.tolist(), keys, strict=True):
            frames[pos] = item[:count].cpu()
        if j % 100 == 0:
            print("Encoded", j*batch+len(keys), len(ids), round(monotonic()-start, 1), flush=True)
    return frames


def pad(frames, ids, device):
    x = [frames[i] for i in ids]
    lengths = torch.tensor(list(map(len, x)), device=device)
    return torch.nn.utils.rnn.pad_sequence(x, batch_first=True).to(device), lengths


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    corpus = Recordings(args.train, args.extension, args.supplement, args.microphones, conversation=args.conversation)
    fit, calibration = selection(corpus, args.seed, preflight=args.preflight)
    holdout = []
    if args.matched:
        extra, calib, holdout = matched_speech(corpus, args.matched, args.seed)
        if args.preflight:
            # The two input panels are stored in language order.
            rng = np.random.default_rng(args.seed)
            extra, calib, holdout = (rng.permutation(rows)[:64].tolist()
                                     for rows in (extra, calib, holdout))
        fit.extend(extra)
        calibration.extend(calib)
    guide = prefix(args, full=bool(args.frame_weight))
    device = guide.device
    if args.frame_weight:
        frames, votes = aligned_training(guide, corpus, fit, 16, script_lookup(args.source/"dict.txt", device))
        guide.model.encoder.layer_stack = guide.model.encoder.layer_stack[:-4]
        frames.extend(collect(guide, corpus, calibration+holdout, 16))
    else:
        frames = collect(guide, corpus, fit+calibration+holdout, 16)
    spec = dict(layers=len(guide.model.encoder.layer_stack), width=args.width,
                calibration=args.calibration.name, vectors="/".join(args.vectors.parts[-2:]),
                seed=args.seed, steps=args.steps, batch=args.batch, false_rate=args.false_rate)
    if args.matched:
        spec["matched"] = [path.name for path in args.matched]
    if args.frame_weight:
        spec["frame_weight"] = args.frame_weight
    ids = fit+calibration+holdout
    labels = torch.tensor([scripts(corpus.labels[i][3]) for i in ids], device=device)
    del guide, corpus
    lengths = np.asarray(list(map(len, frames)))
    print("Prefix", spec["layers"], "frames", lengths.sum(), "MiB", round(lengths.sum()*2560/2**20), flush=True)
    order = batches(np.arange(len(fit)), lengths, args.batch, args.seed)
    model = LanguageGate(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01, fused=True)
    for step in range(1, (4 if args.preflight else args.steps)+1):
        rows = next(order)
        opt.zero_grad(set_to_none=True)
        logits, local = model.evidence(*pad(frames, rows, device))
        loss = F.binary_cross_entropy_with_logits(logits, labels[rows].float())
        if args.frame_weight:
            weights = torch.nn.utils.rnn.pad_sequence([votes[i] for i in rows], batch_first=True).to(device)
            loss = loss + args.frame_weight*local_loss(local, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 200 == 0 or step == args.steps:
            print("Gate", step, "loss", round(loss.item(), 5), flush=True)
    model.eval()
    with torch.no_grad():
        dev = len(fit)+np.argsort(lengths[len(fit):])
        logits = torch.cat([model(*pad(frames, dev[j:j+args.batch], device))
                            for j in range(0, len(dev), args.batch)])
        targets = labels[dev]
        known = torch.as_tensor(dev < len(fit)+len(calibration), device=device)
        threshold = cutoff(logits[known], targets[known], args.false_rate)
        selected = logits.amin(1) > threshold
        for group, mask in [("mixed", targets.all(1)), ("Han", ~targets[:, 1]), ("Latin", ~targets[:, 0])]:
            for name, subset in (("Calibration", mask & known), ("Held speakers", mask & ~known)):
                if subset.any():
                    print(name, group, int(selected[subset].sum()), int(subset.sum()), flush=True)
    print("Cutoff", float(threshold), "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    if not args.preflight:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        tmp = args.out.with_suffix(".partial")
        torch.save(dict(spec=spec, step=args.steps, weights=model.state_dict(), threshold=threshold,
                        optimizer=opt.state_dict(), fit=fit, calibration=calibration), tmp)
        tmp.replace(args.out)
        print("Saved", args.out, args.out.stat().st_size, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for field in ("source", "calibration", "vectors", "train", "extension", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--supplement", type=Path)
    p.add_argument("--conversation", type=Path, nargs="+")
    p.add_argument("--microphones", type=Path)
    p.add_argument("--matched", type=Path, nargs=2, metavar=("MIXED", "SINGLE"),
                   help="Add matched conversation panels and keep whole sessions for evaluation")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=41618)
    p.add_argument("--false-rate", type=float, default=.01)
    p.add_argument("--frame-weight", type=float, default=0.,
                   help="Use transcript-aligned speech evidence in the training split")
    p.add_argument("--gpu-memory-fraction", type=float, default=.65)
    p.add_argument("--preflight", action="store_true")
    opts = p.parse_args()
    if not 0 <= opts.frame_weight < float("inf"):
        p.error("Use a nonnegative finite frame weight")
    if not 0 < opts.false_rate < 1 or not 0 < opts.gpu_memory_fraction <= 1:
        p.error("Use a false-positive rate in (0, 1) and a GPU fraction in (0, 1]")
    run(opts)
