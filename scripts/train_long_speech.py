#!/usr/bin/env python3
"""Adapt upper acoustic layers on long speech with an optional independent teacher.

Usage: PYTHONPATH=src python scripts/train_long_speech.py --pool pool --speech pairedR4 \
  --acoustic sense_small --out supervised --steps 600 --save-every 300
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
import random
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_deliberation import load_models, validation
from songyan_omni.attention_adaptation import AttentionAdapters
from songyan_omni.ctc_equivalence import EquivalentCTC, spoken_word_starts
from songyan_omni.ctc_refinement import correction_loss, vary_negative
from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.frame_route import reweight
from songyan_omni.unified_batches import SpeechStream, read_record


def teacher_pairs(student_sizes, teacher_sizes):
    """Interpolate 80 ms teacher frames at 60 ms student frame centers."""
    row = torch.arange(len(student_sizes), device=teacher_sizes.device)
    pos = torch.arange(max(student_sizes), device=row.device)
    live = pos[None] < torch.tensor(student_sizes, device=row.device)[:, None]
    row, pos = row[:, None].expand_as(live)[live], pos[None].expand_as(live)[live]
    coord = (pos.float() + .5) * .75 - .5
    coord = torch.minimum(coord.clamp_min(0), teacher_sizes[row]-1)
    left = coord.long()
    return row, pos, left, torch.minimum(left+1, teacher_sizes[row]-1), (coord-left)[:, None]


class EnglishTeacher:
    """The auxiliary readout is discarded when the low-rank student update is folded in."""
    def __init__(self, path):
        from nemo.collections.asr.models import ASRModel
        self.model = ASRModel.restore_from(str(path), map_location="cpu").cuda().eval().requires_grad_(False)
        print("Independent teacher", path.name, sum(p.numel() for p in self.model.parameters()), flush=True)

    @torch.no_grad()
    def features(self, waves, sizes):
        x = [torch.as_tensor(w) for w in waves]
        lengths = torch.tensor([len(w) for w in x], device="cuda")
        feats, n = self.model.preprocessor(input_signal=nn.utils.rnn.pad_sequence(x, batch_first=True).cuda(),
                                           length=lengths)
        states, count = self.model.encoder(audio_signal=feats, length=n)
        ids, frame, i, j, alpha = teacher_pairs(sizes, count)
        teacher = states.transpose(1, 2).float()
        target = torch.lerp(teacher[ids, i], teacher[ids, j], alpha)
        # Silence far from a word should not dominate speech transfer.
        logp = self.model.ctc_decoder(encoder_output=states)
        active = 1. - logp[:, :, -1].float().exp()
        weights = .15 + torch.maximum(active[ids, i], active[ids, j])
        return ids, frame, F.layer_norm(target, (512,)), weights

    def loss(self, mapper, states, waves, sizes, english):
        if not english:
            return states.new_zeros(())
        rows, steps, target, weights = self.features([waves[i] for i in english], [sizes[i] for i in english])
        src = states[torch.tensor(english, device=states.device)[rows], steps].float()
        err = 1. - F.cosine_similarity(mapper(src).float(), target)
        return (err * weights).sum() / weights.sum()


def load_detector(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    voice = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 96), nn.SiLU(), nn.Linear(96, 1))
    voice.load_state_dict({k.removeprefix("voice."): v for k,v in state["model"].items()
                           if k.startswith("voice.")})
    return voice.cuda().eval().requires_grad_(False)


def detect(voice, hidden, queries, lengths):
    sizes = torch.as_tensor(lengths, device=hidden.device)
    count = torch.arange(hidden.size(1), device=hidden.device)[None] < sizes[:, None]
    mean = (hidden*count.unsqueeze(-1)).sum(1) / sizes.unsqueeze(-1)
    return voice(torch.cat((queries[:, 0], queries[:, 2], mean), dim=-1)).flatten()


def quiet_panel(count):
    rng = np.random.default_rng(520493)
    for i in range(count):
        n = int(16000 * rng.uniform(.5, 9.))
        wave = np.zeros(n, np.float32)
        if i % 5:
            wave = vary_negative(rng.standard_normal(n, dtype=np.float32)*np.float32(.005), rng)
        yield wave, "", "silence", "quiet"


def supplement(waves, texts, seed, step):
    rng = np.random.default_rng([seed, step])
    for i, text in enumerate(texts):
        if not text:
            waves[i] = vary_negative(waves[i], rng)


def heldout(root, count, *, join_limit=None):
    rows = validation(root, count)
    with ThreadPoolExecutor(6) as workers:
        waves = list(workers.map(partial(read_record, root), rows))
    utterances = [(w, r["text"], r["lang"], r["group"]) for w, r in zip(waves, rows, strict=True)]
    rng = random.Random(57819)
    for group in ("en", "cmn", "csw"):
        subset = [p for p in utterances if p[-1] == group]
        rng.shuffle(subset)
        pieces, texts = [], []
        for wave, text, lang, _ in subset:
            if join_limit and pieces and sum(map(len, pieces))+3200+len(wave) > join_limit:
                utterances.append((np.concatenate(pieces), (" " if lang == "en" else "").join(texts),
                                   lang, group+"_long"))
                pieces, texts = [], []
            if pieces:
                pieces.append(np.zeros(3200, dtype=np.float32))
            pieces.append(wave)
            texts.append(text)
            if sum(map(len, pieces)) >= 25*16000:
                utterances.append((np.concatenate(pieces), (" " if lang == "en" else "").join(texts),
                                   lang, group+"_long"))
                pieces, texts = [], []
    utterances.extend(quiet_panel(240))
    return sorted(utterances, key=lambda p: len(p[0]))


@torch.no_grad()
def evaluate(draft, samples, step, root, detector):
    voice = Counter()
    speech = draft.speech
    groups = defaultdict(list)
    for i in range(0, len(samples), 24):
        sub = samples[i:i+24]
        states, queries, sizes, _ = speech.encode([p[0] for p in sub])
        decisions = (detect(detector, states, queries, sizes) >= math.log(.0001/.9999)).tolist()
        route = draft.route(draft.taps.states, sizes)
        ids = reweight(speech.logits(states), speech.languages, route)
        for text, (_, ref, lang, group), accept in zip(speech.decode(ids, sizes), sub, decisions, strict=True):
            if group == "quiet":
                voice.update(neg=1, accepted=int(accept), unconditional=int(bool(text)),
                             false=int(accept and bool(text)))
                continue
            voice.update(real=1, rejected=int(not accept))
            score = compute_normalized_mer(ref, text, lang=lang, yue_semantic_parity=False)
            groups[group].append([score, len(tokenize_for_mer(ref, lang=lang))])
    summary = {}
    for k, data in groups.items():
        errors, units = np.array(data).T
        summary[k] = [len(data), round(100*errors.mean(), 3), round(100*errors@units/units.sum(), 3)]
    (root / f"held_{step:06}.json").write_text(json.dumps(groups))
    print("Held", step, json.dumps(summary), flush=True)
    print("Detection", step, dict(voice), flush=True)


def upper_updates(encoder, rank, layers):
    names = {name for name, layer in encoder.named_modules() if name.startswith('tp_encoders.')
             and int(name.split('.')[1]) >= len(encoder.tp_encoders)-layers
             and isinstance(layer, nn.Linear)}
    return AttentionAdapters(encoder, rank, False, paths=names).cuda()


def optimize(args, stream):
    draft = load_models(args.pool, args.acoustic)
    speech = draft.speech
    detector = load_detector(args.pool/"voice.pt")
    pieces = ["" if args.space_as_blank and t == " " else t for t in speech.pieces]
    speech.equivalent = EquivalentCTC(pieces, speech.device)
    updates = upper_updates(speech.encoder, args.rank, args.layers)
    mapper = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512, bias=False)).cuda()
    teacher = EnglishTeacher(args.teacher) if args.teacher else None
    params = [{"params": list(updates.parameters()), "factor": 1.}]
    if teacher:
        params.append({"params": list(mapper.parameters()), "factor": 4.})
    spec = dict(encoder_window_mode="full", encoder_lora_active=True, speech_text_ffn_dim=0,
                depth=len(speech.encoder.encoders)+len(speech.encoder.tp_encoders)+1,
                parameters=updates.n, rank=args.rank, upper_layers=args.layers, keyboard="M",
                teacher=args.teacher.name if teacher else None, weight=args.weight if teacher else 0.)
    if args.silence or args.detector_loss:
        spec.update(silence=args.silence, detector_loss=args.detector_loss)
    if args.space_as_blank:
        spec["space_as_blank"] = True
    print("Architecture", spec, "space class", speech.equivalent.classes[speech.pieces.index(" ")], flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .97), weight_decay=.02, fused=True)
    initial = 0
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        if (state["spec"], state["seed"], state["batch"], state["schedule"], state["shares"]) != (
                spec, args.seed, args.batch, args.steps, args.shares):
            raise ValueError("Use the original training settings to restore the optimizer.")
        updates.load_state_dict(state["adapter"])
        if teacher:
            mapper.load_state_dict(state["mapper"])
        opt.load_state_dict(state["optimizer"])
        initial = state["step"]
        print("Restored", initial, len(opt.state), flush=True)
        for _ in range(initial):
            stream.batch()
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
    dev = heldout(args.speech, args.dev_per_group)
    if not args.preflight:
        evaluate(draft, dev, initial, args.out, detector)
    started = monotonic()
    stats = Counter()
    for step in range(initial+1, args.steps+1):
        waves, texts, languages, _ = stream.batch()
        if args.silence:
            supplement(waves, texts, args.seed, step)
        opt.zero_grad(set_to_none=True)
        ratio = min(1., step/args.warmup) * (.15+.85*math.cos(math.pi/2*step/args.steps)**2)
        for group in opt.param_groups:
            group["lr"] = args.lr*group["factor"]*ratio
        english = [i for i, records in enumerate(stream.current_records) if records and
                   all(r["lang"] == "en" and not r["is_csw"] for r in records)]
        hidden, queries, sizes, _ = speech.encode(waves)
        targets, keep = speech.targets([spoken_word_starts(t) for t in texts], sizes)
        if not keep:
            raise ValueError("No valid CTC targets in batch")
        loss = correction_loss(speech.logits(hidden[keep]), targets, [sizes[i] for i in keep],
                               speech.equivalent, robust=True)
        guide = teacher.loss(mapper, hidden, waves, sizes, english) if teacher else loss.new_zeros(())
        vad = loss.new_zeros(())
        if args.detector_loss:
            expected = torch.tensor([bool(t) for t in texts], device=hidden.device, dtype=torch.float32)
            vad = F.binary_cross_entropy_with_logits(detect(detector, hidden, queries, sizes), expected)
        total = loss + guide * args.weight + args.detector_loss*vad
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        stats.update(loss=loss.item(), guide=guide.item(), detector=vad.item(), updates=1, utterances=len(texts),
                     skipped=len(texts)-len(keep), english=len(english), seconds=sum(map(len,waves))/16000)
        if step in (initial+1, 16, args.steps) or step%50 == 0:
            print(json.dumps(dict(step=step, elapsed=round(monotonic()-started, 1), norm=round(norm.item(), 4),
                  loss=round(stats["loss"]/stats["updates"], 4), guide=round(stats["guide"]/stats["updates"], 4),
                  detector=round(stats["detector"]/stats["updates"], 4), clips=stats["utterances"], english=stats["english"], skipped=stats["skipped"],
                  hours=round(stats["seconds"]/3600, 3), gpu_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))),
                  flush=True)
            stats.clear()
        if step%args.save_every and step != args.steps:
            continue
        n = sum(stream.counts.values())
        print("Actual shares", {k: round(100*v/n, 2) for k, v in stream.counts.items()},
              "long", stream.mix["over_22s"], stream.mix["utterances"], flush=True)
        print("Actual sources", dict(stream.sources), flush=True)
        if not args.preflight:
            filename = args.out/f"step_{step:06}.pt"
            tmp = filename.with_suffix(".partial")
            torch.save(dict(step=step, spec=spec, adapter=updates.state_dict(), paths=updates.paths,
                            mapper=mapper.state_dict() if teacher else {}, optimizer=opt.state_dict(),
                            schedule=args.steps, seed=args.seed, batch=args.batch, shares=args.shares,
                            rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(filename)
            print("Saved", filename, filename.stat().st_size, flush=True)
        evaluate(draft, dev, step, args.out, detector)
    draft.close()


def run(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    stream = SpeechStream(args.speech, args.batch, seed=args.seed, workers=6, silence=args.silence, hotwords=0.,
                          concat=.16, long_form=.31, limit_seconds=34., dense_csw=.12, speech_shares=args.shares)
    try:
        optimize(args, stream)
    finally:
        stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "speech", "acoustic", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--silence", type=float, default=0.)
    p.add_argument("--detector-loss", type=float, default=0.)
    p.add_argument("--resume", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--space-as-blank", action="store_true", help="Reproduce the former CTC target for comparison")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--save-every", type=int, default=300)
    p.add_argument("--batch", type=int, default=36)
    p.add_argument("--seed", type=int, default=10951)
    p.add_argument("--dev-per-group", type=int, default=200)
    p.add_argument("--warmup", type=int, default=65)
    p.add_argument("--layers", type=int, default=20)
    p.add_argument("--rank", type=int, default=12)
    p.add_argument("--lr", type=float, default=.0004)
    p.add_argument("--weight", type=float, default=.24)
    p.add_argument("--shares", nargs=5, type=float, default=[18, 22, 43, 6, 11])
    config = p.parse_args()
    config.shares = dict(zip(("cmn","csw","en","regional_cmn","yue"), config.shares, strict=True))
    run(config)

