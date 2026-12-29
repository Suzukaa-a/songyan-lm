#!/usr/bin/env python3
"""Adapt the entire shared audio tower to transcribed speech, with no extra inference layers.

Usage: python scripts/train_shared_speech.py --pool pool --acoustic sense_small --speech readSpeech \
  --base turnRouted/step_001400.pt --turns shortTurns/readSpeech_turns.jsonl.gz \
  --additional turnRealPlus --dialogue realDialogue --book-share .115 --out shared --preflight
"""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import json
import random
from pathlib import Path
from time import monotonic

import torch

from analyze_unified_csw import align, language, profile
from audit_ctc_omissions import PARTICLES

from songyan_omni.context_alignment import ContextViews
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.depth_training import perturb_features, routed_projections, shared_projections, train_reading
from songyan_omni.routed_acoustic import acoustic_forward, sampled_mer
from songyan_omni.matched_speech import PairedTurns, comparison
from songyan_omni.speech_curriculum import SustainedSpeech, curriculum_options
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_prefix_ctc import draws
from train_routed_acoustic import save
from train_speech_mode import load_trunk
from train_upper_expert import ContinuingTurns


class LongTurns(ContinuingTurns):
    def __init__(self, args, resume_step):
        self.sustained = SustainedSpeech(args)
        super().__init__(args, resume_step)

    def next_items(self):
        long_group = self.sustained.draw()
        return long_group if long_group else super().next_items()


def speech_rival(text, hypothesis, rng):
    """Select a single actual recognition error. Only the original label can win."""
    ref, hyp = [tokenize_for_mer(s) for s in (text, hypothesis)]
    if ref == hyp or not ref:
        return text, "none"
    pos, extra, _ = align(ref, hyp)
    kinds, switches, _ = profile(ref)
    border = {i for j in switches for i in (j-1, j)}
    options = []
    for i, j in enumerate(pos):
        if j is not None and ref[i] == hyp[j]:
            continue
        if j is None:
            action, word = "omitted", []
        else:
            action = "language" if {kinds[i], language(hyp[j])} == {"en", "zh"} else "replaced"
            word = [hyp[j]]
        options.append((i, i+1, word, action, 3 if i in border or ref[i] in PARTICLES else 1))
    for i, j in extra:
        options.append((i, i, [hyp[j]], "inserted", 3 if i in switches or hyp[j] in PARTICLES else 1))
    left, right, change, action, _ = rng.choices(options, weights=[o[-1] for o in options])[0]
    return " ".join(ref[:left]+change+ref[right:]), action


def turn_rival(text, hypothesis, rng):
    """Use a whole error run between exact matches, preserving the spelling of both sides."""
    ref, hyp = [tokenize_for_mer(line) for line in (text, hypothesis)]
    if not ref or ref == hyp:
        return text, "none"
    kinds, edges, _ = profile(ref)
    if "zh" not in kinds:
        return text, "none"
    positions, _, _ = align(ref, hyp)
    matches = [(i, j) for i, j in enumerate(positions) if j is not None and ref[i] == hyp[j]]
    if not matches:
        return text, "none"
    at_switch, gaps = [], []
    left = start = 0
    for right, end in [*matches, (len(ref), len(hyp))]:
        expected, actual = ref[left:right], hyp[start:end]
        if expected != actual and max(len(expected), len(actual)) <= 6:
            # A split English word can align as both a substitution and an insertion.
            # Keep those decisions together, and leave other errors out of the rival.
            rival = ref[:left]+actual+ref[right:]
            if any(left <= edge <= right for edge in edges):
                at_switch.append((rival, "switch"))
            elif not actual:
                gaps.append((rival, "omitted"))
            elif not expected:
                gaps.append((rival, "inserted"))
        left, start = right+1, end+1
    if not at_switch and not gaps:
        return text, "none"
    units, kind = rng.choice(at_switch or gaps)
    phrase = " ".join(units)
    if tokenize_for_mer(phrase) != units:
        return text, "none"
    return phrase, kind


def caption_rival(text, records, rng):
    """Contrast the full recording with exactly one attested gap in the published captions."""
    if len(records) != 1 or not (edits := records[0].get("caption_additions")):
        return text, "none"
    # Insertions refer to the original subtitle. Account for all preceding
    # insertions before taking a span out of the complete transcript.
    index = rng.randrange(len(edits))
    slot, words, kind = edits[index]
    start = slot + sum(len(other[1]) for other in edits[:index])
    units = tokenize_for_mer(text)
    if units[start:start+len(words)] != list(words):
        raise ValueError("Reviewed caption offsets do not match the training transcript")
    return " ".join(units[:start]+units[start+len(words):]), kind


def edit_contrast(graph, logp, sizes, nll, rivals, active):
    """Train a larger gap against a one-edit transcript, including all valid CTC paths."""
    if not any(active):
        return logp.new_zeros(()), logp.new_zeros(2)
    other = graph.from_log_probs(logp, sizes, rivals)
    valid = torch.isfinite(nll) & torch.isfinite(other) & torch.as_tensor(active, device=nll.device)
    margin = torch.where(valid, other-nll, 0.)
    # A clipped audio boundary or a bad subtitle should not dominate the update.
    loss = torch.nn.functional.softplus(1.-margin).log1p()
    return (loss*valid).mean(), torch.stack([valid.sum(), ((margin <= 0) & valid).sum()])


def supervision(graph, z, sizes, texts, *, rivals=None, align=False):
    # Do not invent a spelling for an unrepresentable reference. The MER objective
    # still sees its other words, including English fragments at switch boundaries.
    lengths = z.new_tensor([len(tokenize_for_mer(text)) for text in texts])
    logp = z.log_softmax(-1, dtype=torch.float32)
    if align:
        nll, positions = graph.from_log_probs(logp, sizes, texts, align=True)
    else:
        nll = graph.from_log_probs(logp, sizes, texts)
    valid = torch.isfinite(nll)
    aligned = torch.where(valid, nll, 0.) / lengths.clamp_min(3)
    weight = torch.where(lengths > 0, 1., .15)*valid
    loss = (aligned.log1p()*weight).sum()/weight.sum().clamp_min(1.)
    result = (loss, valid.float().mean())
    if align:
        result = (*result, positions)
    if rivals is None:
        return result
    alt, kinds = zip(*rivals)
    return (*result, *edit_contrast(graph, logp, sizes, nll, alt, [k != "none" for k in kinds]))


def restore(model, optimizer, args, state):
    conf = json.loads((args.resume.parent/"config.json").read_text())
    for name, value in vars(args).items():
        if name in ("fit_expert", "reviewed_switches") and not value and name not in conf:
            continue
        if name in ("frozen_route", "long_switches", "reviewed_words") and name not in conf and value in (None, 1):
            continue
        if name in ("speech_aed", "aed_weight") and not args.speech_aed and name not in conf:
            continue
        if name in ("english_teacher", "transfer_weight") and not args.english_teacher and name not in conf:
            continue
        if name in ("continuous", "partial_han") and not value and name not in conf:
            continue
        if name == "risk_window" and not value and name not in conf:
            continue
        if name in ("unit_training","unit_weight") and not args.unit_training and name not in conf:
            continue
        if name == "narration_share" and value == .10 and name not in conf:
            continue
        if name in ("sustained", "narration", "sustained_rate", "sustained_batch") and not args.sustained and name not in conf:
            continue
        if name in ("short_captions", "expanded", "short_after", "short_share") and not conf.get("short_captions"):
            if not args.short_captions or state["step"] == args.short_after:
                continue
        if name in ("agreement_weight", "agreement_after") and not conf.get("agreement_weight"):
            if not args.agreement_weight or state["step"] == args.agreement_after:
                continue
        if name in ("whole_pairs", "context_after", "context_share") and not conf.get("whole_pairs"):
            if not args.whole_pairs or state["step"] == args.context_after:
                continue
        if name in ("caption_contrast", "turn_contrast") and not conf.get(name):
            if not value or (not conf.get("edit_weight") and state["step"] == args.edit_after):
                continue
        if name in ("edit_weight", "edit_after") and not conf.get("edit_weight"):
            if not args.edit_weight or state["step"] == args.edit_after:
                continue
        if name in ("pronunciations", "reading_weight") and not args.pronunciations and name not in conf:
            continue
        if name == "expert_after" and not value and name not in conf:
            continue
        if name == "whole_turns" and not value and name not in conf:
            continue
        if name in ("paired", "pair_count", "pair_after", "pair_weight", "source_dev") and not conf.get("paired"):
            if not args.paired or state["step"] == args.pair_after:
                continue
        if name not in ("resume", "out", "preflight", "save_every", "steps") and str(value) != str(conf.get(name)):
            raise ValueError("Incompatible training setting: "+name)
    if state["spec"] != model.spec or state["step"] >= args.steps:
        raise ValueError("Incompatible audio layout or training step")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    print("Restored", state["step"], "Adam slots", len(optimizer.state), flush=True)


@contextmanager
def frozen_routing(encoder, args):
    if not args.frozen_route:
        yield
        return
    from songyan_omni.speech_mode import EarlySpeechMode, UpperExpert, varying_expert
    probe, path = map(Path, args.frozen_route)
    gate_state = torch.load(probe, map_location="cpu", weights_only=True)
    state = torch.load(path, map_location="cpu", weights_only=True)
    settings = json.loads((path.parent/"config.json").read_text())
    gate = EarlySpeechMode.restore(gate_state).cuda().eval().requires_grad_(False)
    if gate.depth > args.expert_after or Path(settings["base"]) != args.base:
        raise ValueError("The shared updates must follow the fixed speech router on the original trunk")
    expert = UpperExpert.from_shared(encoder, gate.depth, state).cuda().eval().requires_grad_(False)
    print("Fixed route", gate_state["step"], gate.spec, "expert", state["step"], "rank", state["spec"]["rank"],
          "projections", len(expert.keys), flush=True)
    del gate_state, state
    with varying_expert(encoder, expert, gate):
        yield expert


def run(args, *, stop_after=None):
    torch.manual_seed(args.seed)
    draft, trunk = load_trunk(args.pool, args.acoustic, args.base)
    speech = draft.speech
    graph = SurfaceCTC(speech.pieces, partial_han=args.partial_han)
    state = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    first = state["step"] if state else 0
    last = stop_after if stop_after is not None else args.steps
    if not first < last <= args.steps:
        raise ValueError("Stop after the restored step and within the training schedule")
    if args.short_captions and (not args.expanded or first < args.short_after
                                or args.short_after < args.dialogue_after or not 0 < args.short_share <= 1):
        raise ValueError("Specify the source of reviewed Mandarin clips and the first saved step to mix them in")
    if args.agreement_weight and (first < args.agreement_after or not args.whole_pairs or args.paired):
        raise ValueError("Use whole switch pairs for supervised alignment across views")
    if args.whole_pairs and (first < args.context_after or not args.dialogue or not args.whole_turns
                             or args.context_after < args.dialogue_after or not 0 < args.context_share < 1):
        raise ValueError("Introduce paired contexts at a saved step of whole-utterance training")
    if args.edit_weight and first < args.edit_after:
        raise ValueError("Resume the intact speech checkpoint at the contrast start step")
    args.out.mkdir(parents=True)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    pairs = None
    if args.paired:
        if first < args.pair_after or args.pair_count < 1:
            raise ValueError("Start matched training from the selected checkpoint or its continuation")
        pairs = PairedTurns(args.speech, args.paired, args.seed, args.pair_count,
                            trained=first-args.pair_after, source_dev=args.source_dev)
        print("Matched utterances", len(pairs.items), "seen", len(pairs.seen), flush=True)
    stream = (LongTurns if args.sustained else ContinuingTurns)(args, first)
    replay = None
    if args.unit_training:
        from songyan_omni.acoustic_units import MandarinReplay
        replay = MandarinReplay(args.unit_training, args.base, args.seed)
        if args.expert_after >= replay.depth or args.pronunciations or args.agreement_weight:
            raise ValueError("Use a replay depth after the acoustic stem with no other auxiliary heads")
        print("Text replay",replay.depth,{k:len(rows) for k,rows in replay.rows.items()},flush=True)
        replay_loss = torch.zeros((),device="cuda")
        replay_steps = replay_units = replay_changes = 0
    context_counts = Counter()
    views = reader_hook = transfer = teacher = None
    try:
        with trunk.attach(speech.encoder) as routes, frozen_routing(speech.encoder, args) as expert:
            first_batch = None
            if args.preflight and not state:
                first_batch = stream.batch()
                with torch.no_grad():
                    sample = first_batch[0]
                    original, *_ = acoustic_forward(draft, sample)
            if args.fit_expert:
                if expert.spec["rank"] != args.rank or expert.spec["after"] != args.expert_after:
                    raise ValueError("Use the same depth and rank as the deployed expert")
                changes = routed_projections(speech.encoder, expert)
            else:
                changes = shared_projections(speech.encoder, args.rank, after=args.expert_after).cuda()
            groups = [dict(params=list(changes.parameters()), scale=1.)]
            if args.speech_aed:
                from clean_and_distill_phase1 import assert_allowed_teacher_model
                from songyan_omni.ctc_teacher import FrameTeacher

                assert_allowed_teacher_model(str(args.speech_aed))
                with torch.random.fork_rng(devices=[0]):
                    teacher = FrameTeacher(args.speech_aed, speech, torch.device("cuda"))
                teacher_stats = torch.zeros(3, device="cuda")
                print("Speech guidance", args.speech_aed, teacher.table.classes, "shared classes", flush=True)
            if args.english_teacher:
                from compare_english_acoustics import load
                from songyan_omni.english_distillation import EnglishTransfer
                if args.expert_after >= 55:
                    raise ValueError("English transfer requires a trainable stage below layer 55")
                with torch.random.fork_rng(devices=[0]):
                    transfer = EnglishTransfer(speech.encoder, changes, load(args.english_teacher))
                groups.append(dict(params=list(transfer.head.parameters()), scale=20.))
                transfer_cost = torch.zeros((), device="cuda")
            if args.pronunciations:
                frames, reader_hook = train_reading(speech.encoder, changes, speech.tokenizer, args.pronunciations)
                groups.append(dict(params=list(changes.reading.parameters()), scale=8.))
                print("Intermediate pronunciation", changes.spec["reading"], flush=True)
            opt = torch.optim.AdamW(groups, lr=args.lr, betas=(.9, .98), weight_decay=.02, fused=True)
            print("Routed projections" if args.fit_expert else "Shared projections",
                  changes.spec["layers"], "layers, width", changes.spec["width"],
                  "rank", args.rank, "parameters", changes.n, "matrices", len(changes.paths), flush=True)
            if state:
                restore(changes, opt, args, state)
                print("Coverage", first, json.dumps(stream.exposure.summary()), flush=True)
                del state
            elif args.preflight:
                with torch.no_grad():
                    routes.clear()
                    initialized, *_ = acoustic_forward(draft, sample)
                    torch.testing.assert_close(initialized, original, rtol=0., atol=0.)
                    del original, initialized
                    print("Initial logits unchanged", flush=True)
            if args.agreement_weight:
                views = ContextViews(speech.encoder)
                view_stats = torch.zeros(2, device="cuda")
                paired_views = local_views = 0
            if args.mask:
                tail = (lambda: len(views.originals)) if views else 2*args.pair_count if pairs else 0
                perturb_features(speech.frontend, args.mask, clean_tail=tail)
            pair_totals = torch.zeros(4, device="cuda")
            start = monotonic()
            totals = torch.zeros(5, device="cuda")
            seconds = 0.
            reading_cost = torch.zeros((), device="cuda")
            edits = Counter()
            contrast_stats = torch.zeros(3, device="cuda")
            dropped = boundaries = seen = 0
            if args.preflight and args.caption_contrast:
                for _ in range(32):
                    first_batch = stream.batch()
                    if any(len(g) == 1 and g[0].get("caption_additions") for g in stream.current_records):
                        break
                else:
                    raise ValueError("No reviewed caption found in the first 32 batches")
            for step in range(first+1, last+1):
                waves, texts, languages, _ = first_batch if first_batch is not None else stream.batch()
                first_batch = None
                if args.whole_pairs:
                    for group in stream.current_records:
                        if len(group) == 2:
                            context_counts[group[0]["lang"]+"_first"] += 1
                        elif group and group[0]["is_csw"]:
                            context_counts["original_csw"] += 1
                primary = len(waves)
                if pairs:
                    extra, labels = pairs.batch()
                    waves = waves + extra
                seconds += sum(map(len, waves))/16000
                if views:
                    waves = views.append(waves, stream.current_records, args.seed+191*step)
                    local_views += len(views.originals)
                    paired_views += sum(i >= 0 for i in views.splits)
                routes.clear()
                lr = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .08)
                for group in opt.param_groups:
                    group["lr"] = lr*group.get("scale", 1.)
                if reader_hook:
                    frames.clear()
                opt.zero_grad(set_to_none=True)
                z, sizes, _, _ = acoustic_forward(draft, waves)
                if args.edit_weight:
                    # The independent per-step RNG preserves both the sampler and the SpecAugment draws.
                    rng = random.Random(args.seed + 701*step)
                    if args.caption_contrast:
                        rivals = [caption_rival(t, rows, rng)
                                  for t, rows in zip(texts, stream.current_records, strict=True)]
                    else:
                        transcripts = speech.decode(z[:primary].detach(), sizes[:primary])
                        make_rival = turn_rival if args.turn_contrast else speech_rival
                        rivals = [make_rival(t, h, rng) for t, h in zip(texts, transcripts, strict=True)]
                    edits.update(k for _, k in rivals)
                    alignment, valid, edit_loss, counts = supervision(
                        graph, z[:primary], sizes[:primary], texts, rivals=rivals)
                    contrast_stats += torch.cat((edit_loss.detach().reshape(1), counts))
                else:
                    alignment, valid = supervision(graph, z[:primary], sizes[:primary], texts)
                risk, error, spread = sampled_mer(z[:primary], sizes[:primary], texts, speech.pieces,
                                                  args.draws, args.temperature, window=args.risk_window)
                loss = alignment + args.weight*risk
                if teacher:
                    soft, presence, trust = teacher.on_peaks(speech, z[:primary], sizes[:primary], waves[:primary], texts)
                    loss = loss + args.aed_weight * (soft + presence)
                    teacher_stats += torch.stack((soft.detach(), presence.detach(), trust))
                    del soft, presence, trust
                if transfer:
                    strength = 1. if args.preflight else min(1., max(0., (step-100)/400))
                    aux = transfer.loss(waves, sizes, texts, languages, stream.current_records, strength)
                    loss = loss + args.transfer_weight*aux
                    transfer_cost += aux.detach()
                    del aux
                if views:
                    joint, kept = views.loss(graph, z, sizes, texts)
                    loss = loss + args.agreement_weight*joint
                    view_stats += torch.stack((joint.detach(), kept))
                    del joint
                if args.edit_weight:
                    loss = loss + args.edit_weight*edit_loss
                    del edit_loss
                if reader_hook:
                    strength = 1. if args.preflight else min(1., max(0., (step-200)/500))
                    reading, skipped, switches = changes.reading(
                        frames.pop()[:primary], sizes[:primary], texts, languages, strength)
                    loss = loss + args.reading_weight*reading
                    reading_cost += reading.detach()
                    dropped += skipped
                    boundaries += switches
                    seen += primary
                    del reading
                if pairs:
                    term, stats = comparison(graph, z[primary:], sizes[primary:], labels)
                    loss = loss + args.pair_weight*term
                    pair_totals += torch.cat([term.detach().reshape(1), stats])
                    del term
                loss.backward()
                if replay and (step % 2 == 1 or args.preflight):
                    routes.clear()
                    extra, units, changed = replay.loss(speech,step)
                    (args.unit_weight*extra).backward()
                    replay_loss += extra.detach()
                    replay_steps += 1
                    replay_units += units
                    replay_changes += changed
                    del extra
                norm = torch.nn.utils.clip_grad_norm_(changes.parameters(), 1., error_if_nonfinite=True)
                if not args.preflight:
                    opt.step()
                elif args.fit_expert and not norm.item():
                    raise RuntimeError("No training gradient reached the mounted speech expert")
                with torch.no_grad():
                    totals += torch.stack((error, spread, alignment, valid, norm))
                del z, risk, loss, alignment
                if step in (first+1, args.steps) or step%100 == 0:
                    print("Step", step, "risk, spread, align, valid, norm",
                          [round(v, 5) for v in (totals/(step-first)).tolist()],
                          "hours", round(seconds/3600, 2),
                          "GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                          "seconds", round(monotonic()-start, 1), flush=True)
                    if teacher:
                        print("Speech agreement", step, "kl, emission, trust",
                              [round(v, 5) for v in (teacher_stats/(step-first)).tolist()],
                              dict(teacher.stats), flush=True)
                    if transfer:
                        print("Teacher agreement", step, "loss", round(transfer_cost.item()/(step-first), 4),
                              "kept", transfer.used, "English", transfer.selected, "total", transfer.total, flush=True)
                    if replay and replay_steps:
                        print("Text supervision",step,round(replay_loss.item()/replay_steps,5),
                              "positions",replay_units,"substitutions",replay_changes,flush=True)
                    if args.reviewed_switches:
                        print("Reviewed switches", step, stream.curriculum.count["reviewed_csw"],
                              "draws including prefetch", flush=True)
                    if args.sustained:
                        print("Long exposure", step, stream.mix["over_22s"], "of", stream.mix["utterances"],
                              "draws including prefetch", dict(stream.sustained.count), flush=True)
                    if views:
                        cost, kept = view_stats.tolist()
                        print("View alignment", step, "mean", round(cost/(step-first), 5),
                              "valid", int(kept), "of", local_views, "joined", paired_views, flush=True)
                    if args.whole_pairs:
                        print("Whole pairs", step, dict(context_counts), flush=True)
                    if args.edit_weight:
                        cost, trained, preferred = contrast_stats.tolist()
                        print("Contrasts", step, round(cost/(step-first), 5), int(preferred), "of", int(trained),
                              dict(edits), flush=True)
                    if reader_hook:
                        print("Pronunciation", step, "loss", round(reading_cost.item()/(step-first), 4),
                              "switches", boundaries, "skipped", dropped, "of", seen, flush=True)
                    if pairs:
                        print("Matched", step, "loss, full, cut, valid",
                              [round(v, 5) for v in (pair_totals/(step-first)).tolist()],
                              "unique", len(pairs.seen), dict(pairs.categories), flush=True)
                if args.preflight:
                    for _ in range(127):
                        stream.batch()
                    draws(stream)
                    if args.sustained:
                        print("Long preflight", stream.mix["over_22s"], "of", stream.mix["utterances"], dict(stream.sustained.count))
                    print("Turns", stream.used, "dialogue", dict(stream.curriculum.count) if stream.curriculum else {})
                    break
                if step % args.save_every == 0 or step == last or step == 1000:
                    draws(stream)
                    print("Coverage", step, json.dumps(stream.exposure.summary()), flush=True)
                    save(args, step, changes, opt)
    finally:
        if views:
            views.close()
        if transfer:
            transfer.close()
        if reader_hook:
            reader_hook.remove()
        stream.close()
        draft.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("pool", "acoustic", "speech", "base", "out", "turns", "additional"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--stop-after", type=int, help="End a controlled comparison without shortening the LR schedule")
    p.add_argument("--lr", type=float, default=.00012)
    p.add_argument("--rank", type=int, default=24)
    p.add_argument("--frozen-route", nargs=2, metavar=("GATE", "EXPERT"),
                   help="Fit shared updates under the same frame-local gating used at inference")
    p.add_argument("--fit-expert", action="store_true",
                   help="Update the existing routed expert with fixed gates, without adding shared projections")
    p.add_argument("--reviewed-switches", type=Path, help="Agreed additions for uncut mixed-language turns")
    p.add_argument("--long-switches", type=int, default=1, help="Complete bilingual recordings per long batch")
    p.add_argument("--expert-after", type=int, default=0,
                   help="Leave the shared acoustic stem unchanged and optimize only later projections")
    p.add_argument("--warmup", type=int, default=400)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--turn-rate", type=float, default=.32)
    p.add_argument("--unit-training", type=Path, help="Training cache of aligned speech units and Mandarin text")
    p.add_argument("--unit-weight", type=float, default=.16)
    p.add_argument("--sustained", type=Path, help="Complete speech archive groups for long-form training")
    p.add_argument("--speech-aed", type=Path, help="Frozen independent FireRed AED for transcript peak supervision")
    p.add_argument("--aed-weight", type=float, default=.12)
    p.add_argument("--english-teacher", type=Path, help="Local Parakeet CTC reference for English training audio")
    p.add_argument("--transfer-weight", type=float, default=.15)
    p.add_argument("--partial-han", action="store_true",
                   help="Keep word supervision around Han characters absent from the acoustic alphabet")
    p.add_argument("--reviewed-words", type=Path, help="Additional spoken words confirmed by two acoustic models")
    p.add_argument("--continuous", nargs="+", metavar="DIR",
                   help="Use only uncut speech and single-pass narration in long batches")
    p.add_argument("--narration", type=Path)
    p.add_argument("--sustained-rate", type=float, default=.5)
    p.add_argument("--narration-share", type=float, default=.10, help="Share of held-out-safe stock voices within long batches")
    p.add_argument("--sustained-batch", type=int, default=8)
    p.add_argument("--short-captions", type=Path, help="Training offsets confirmed by caption, AED and CTC")
    p.add_argument("--expanded", type=Path, help="Original recordings for the reviewed offsets")
    p.add_argument("--short-after", type=int, default=0)
    p.add_argument("--short-share", type=float, default=.30)
    p.add_argument("--agreement-weight", type=float, default=0.)
    p.add_argument("--agreement-after", type=int, default=0)
    p.add_argument("--whole-pairs", type=Path)
    p.add_argument("--context-after", type=int, default=0)
    p.add_argument("--context-share", type=float, default=.30)
    p.add_argument("--whole-turns", action="store_true",
                   help="Use each selected switch's complete source recording and original transcript")
    p.add_argument("--batch", type=int, default=28)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--mask", type=float, default=.65)
    p.add_argument("--seed", type=int, default=46314)
    p.add_argument("--draws", type=int, default=12)
    p.add_argument("--risk-window", type=int, default=0,
                   help="Frame span for conditional MER training. Zero uses the whole-utterance baseline.")
    p.add_argument("--temperature", type=float, default=1.25)
    p.add_argument("--weight", type=float, default=.4)
    p.add_argument("--paired", type=Path, help="Isolated training offsets for real word and phrase contrasts")
    p.add_argument("--source-dev", type=Path, help="Exclude additional held-out articles and dialogues from pairs")
    p.add_argument("--pair-count", type=int, default=3)
    p.add_argument("--pair-after", type=int, default=0)
    p.add_argument("--pair-weight", type=float, default=.1)
    p.add_argument("--pronunciations", type=Path, help="Train a removable auxiliary CTC on keyboard input units")
    p.add_argument("--reading-weight", type=float, default=.065)
    p.add_argument("--edit-weight", type=float, default=0., help="Whole-utterance transcript contrast")
    rivals = p.add_mutually_exclusive_group()
    rivals.add_argument("--caption-contrast", action="store_true",
                        help="Use only verified omissions as negatives for the edit loss")
    rivals.add_argument("--turn-contrast", action="store_true",
                        help="Contrast observed error spans at language switches and gaps")
    p.add_argument("--edit-after", type=int, default=0)
    p.add_argument("--resume", type=Path)
    p.add_argument("--preflight", action="store_true")
    curriculum_options(p)
    opts = p.parse_args()
    if opts.fit_expert and not opts.frozen_route:
        p.error("--fit-expert needs the deployed gate and its starting expert")
    if opts.reviewed_switches and not (opts.dialogue and opts.whole_turns):
        p.error("--reviewed-switches needs a dialogue source and whole utterances")
    if opts.turn_contrast and opts.edit_weight <= 0:
        p.error("--turn-contrast needs positive --edit-weight")
    if opts.caption_contrast and (not (opts.reviewed_words or opts.reviewed_switches) or opts.edit_weight <= 0):
        p.error("Caption contrast needs a reviewed training list and positive --edit-weight")
    if opts.reviewed_words and not opts.continuous:
        p.error("Reviewed words need the corresponding original recordings")
    if opts.continuous and not opts.sustained:
        p.error("--continuous needs a long-form index")
    if opts.sustained and (not opts.narration or not 0 < opts.sustained_rate < 1 or opts.sustained_batch < 3):
        p.error("Select narration, a mix of long and short recordings, and a batch of at least three")
    if opts.paired and not opts.source_dev:
        p.error("--paired requires --source-dev")
    opts.shares = dict(cmn=29., csw=28., en=25., yue=14., regional_cmn=4.)
    run(opts, stop_after=vars(opts).pop("stop_after"))
