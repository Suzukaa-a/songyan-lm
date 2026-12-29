#!/usr/bin/env python3
"""Train the keyboard or attach speech to one sparse decoder.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/run_unified_moe_distill.py \
       --size M --typing DIR --tokenizer FILE --out DIR --steps 30 --preflight
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from songyan_omni.aligned import AlignedModel
from songyan_omni.mobile import MobileModel, speech_targets
from songyan_omni.pronunciation import Pronunciation
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor, cosine_warmup_lr_scale
from songyan_omni.acoustic_alignment import AlignmentGuide, frame_languages, frame_language_loss
from songyan_omni.unified_batches import SpeechStream, TypingStream
from songyan_omni.unified_moe import compute_ratio_gated_distill_loss
from train_aligned import shares


def args_for_run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=["S", "M"])
    for key in ("tokenizer", "out", "typing"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--init", type=Path, help="Warm start a new stage from mobile weights")
    ap.add_argument("--text-teacher", type=Path)
    ap.add_argument("--speech", type=Path)
    ap.add_argument("--speech-aed", type=Path, help="Original FireRedASR2-AED for cross-tokenizer supervision")
    ap.add_argument("--frame-readout", type=Path, help="Calibrated student-to-FireRed projection from training audio")
    ap.add_argument("--transfer-weight", type=float, default=.12, help="Auxiliary acoustic feature loss")
    ap.add_argument("--dual-readout", type=Path, help="Training prefix projections from calibrate_dual_readout.py")
    ap.add_argument("--speech-kd-weight", type=float, default=.4)
    ap.add_argument("--speech-temperature", type=float, default=1.5)
    ap.add_argument("--audio-init", type=Path, help="Initialize the optional acoustic encoder only")
    ap.add_argument("--encoder-top", type=int, default=0)
    ap.add_argument("--indices", type=int, nargs="+")
    ap.add_argument("--fade-layers", type=int, nargs="+", help="Original acoustic layer numbers to remove gradually")
    ap.add_argument("--fade-steps", type=int, help="Finish the depth transition before the first saved checkpoint")
    ap.add_argument("--freeze-keyboard", action="store_true")
    ap.add_argument("--attention-adapter", choices=("lora", "blora"), help="Freeze the student and adapt its attention")
    ap.add_argument("--adapter-rank", type=int, default=32)
    ap.add_argument("--adapter-kl", type=float, default=.5)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--decoder-lr", type=float, default=8.e-4)
    ap.add_argument("--embedding-lr", type=float, default=2.e-3)
    ap.add_argument("--audio-lr", type=float, default=1.e-3)
    ap.add_argument("--encoder-lr", type=float, default=1.e-5)
    ap.add_argument("--min-lr-scale", type=float, default=.12)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--text-batch", type=int, default=384)
    ap.add_argument("--token-limit", type=int, default=12288)
    ap.add_argument("--text-every", type=int, default=3)
    ap.add_argument("--mix-key-share", type=float, help="Fraction of text examples with raw bilingual keystrokes")
    ap.add_argument("--text-weight", type=float, default=.35)
    ap.add_argument("--z-weight", type=float, default=.03)
    ap.add_argument("--balance-weight", type=float, default=.01)
    ap.add_argument("--kd-weight", type=float, default=.55)
    ap.add_argument("--temperature", type=float, default=1.25)
    ap.add_argument("--language-layers", type=int, default=0, help="Attach soft language routers to the last N layers")
    ap.add_argument("--language-weight", type=float, default=.06, help="Auxiliary next-language classification on gated layers")
    ap.add_argument("--language-lr", type=float, default=.001, help="Learning rate of newly added language routers")
    ap.add_argument("--router-profile", type=Path, help="Pairs fitted by profile_language_routing.py")
    ap.add_argument("--router-weight", type=float, default=.10, help="Initial weight of soft language supervision")
    ap.add_argument("--router-fade", type=float, default=.7, help="Fraction of steps until language supervision ends")
    ap.add_argument("--forecast-weight", type=float, default=0., help="Auxiliary pronunciation and spelling from a shared intermediate layer")
    ap.add_argument("--homophone-weight", type=float, default=0., help="Rank same-syllable characters within each dialect")
    ap.add_argument("--ctc-weight", type=float, default=0.)
    ap.add_argument("--acoustic-experts", type=int, default=0, help="Width of each new language-specific audio projection")
    ap.add_argument("--frame-language-weight", type=float, default=.08, help="Weight of reference-aligned language supervision")
    ap.add_argument("--alignment-weight", type=float, default=0.)
    ap.add_argument("--english-ctc-weight", type=float, default=0., help="Extra English acoustic objective")
    ap.add_argument("--cmudict", type=Path, help="CMUdict pronunciations for the English head, otherwise use spelling")
    ap.add_argument("--phone-head", action="store_true", help="Train a separate CTC classifier")
    ap.add_argument("--lexicons", type=Path, default=Path("."))
    ap.add_argument("--noise", type=float, default=0.)
    ap.add_argument("--concat", type=float, default=.13)
    ap.add_argument("--long-form", type=float, default=0., help="Fraction packed up to 35 seconds")
    ap.add_argument("--silence", type=float, default=.07)
    ap.add_argument("--edge-jitter", type=float, default=0., help="Maximum total seconds of extra leading and trailing silence")
    ap.add_argument("--hotwords", type=float, default=.12)
    ap.add_argument("--dense-csw", type=float, default=0.)
    ap.add_argument("--speech-shares", type=float, nargs=5, metavar=("CMN", "CSW", "EN", "REGIONAL", "YUE"))
    ap.add_argument("--paired-keys", type=float, default=0., help="Auxiliary weight for noisy keys paired with training audio")
    ap.add_argument("--competitors", type=Path, help="Fixed training utterances with N-best alternatives")
    ap.add_argument("--risk-batch", type=int, default=8)
    ap.add_argument("--risk-weight", type=float, default=0., help="Zero keeps the reference-only matched control")
    ap.add_argument("--risk-temperature", type=float, default=1.5)
    ap.add_argument("--alternates", type=Path, help="Other human recordings of the same training transcripts")
    ap.add_argument("--supplement", type=Path, help="Accepted synthesized mixed-speech manifest")
    ap.add_argument("--supplement-rate", type=float, default=0., help="Replacement fraction within matched mixed speech")
    ap.add_argument("--phrase-bank", type=Path)
    ap.add_argument("--splice-rate", type=float, default=0., help="Fraction of Mandarin rows with an English span")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=62843)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--preflight", action="store_true")
    opts = ap.parse_args()
    if opts.attention_adapter and (
            not opts.init or not opts.speech or opts.adapter_rank <= 0 or opts.adapter_kl < 0 or
            opts.encoder_top or opts.freeze_keyboard or opts.audio_init or opts.language_layers or
            opts.acoustic_experts or opts.phone_head or opts.fade_layers):
        ap.error("Attention adaptation requires an existing joint checkpoint and a frozen acoustic encoder")
    if opts.homophone_weight < 0:
        ap.error("The homophone weight must be non-negative")
    if opts.acoustic_experts and (opts.acoustic_experts < 1 or not opts.speech or not opts.ctc_weight):
        ap.error("Acoustic experts need speech and a positive CTC weight")
    if opts.fade_layers and (not opts.init or not opts.speech or not opts.encoder_top or not opts.fade_steps
                             or opts.fade_steps < 1 or opts.fade_steps > opts.save_every
                             or (not opts.preflight and opts.fade_steps > opts.steps)):
        ap.error("Depth reduction needs a trainable speech checkpoint and a transition ending before the first save")
    if opts.forecast_weight and (opts.forecast_weight < 0 or opts.freeze_keyboard or not opts.ctc_weight or not opts.speech):
        ap.error("Shared pronunciation supervision needs speech, CTC and an unfrozen keyboard")
    if opts.language_layers and (opts.freeze_keyboard or opts.router_profile or opts.language_layers < 0):
        ap.error("Use soft language routing with a trainable decoder and no fixed expert pairs")
    if opts.router_profile and (opts.freeze_keyboard or opts.router_weight <= 0 or not 0 < opts.router_fade <= 1):
        ap.error("Language supervision requires a trainable decoder, a positive weight and a fade fraction in (0, 1]")
    if opts.frame_readout and (not opts.speech_aed or opts.transfer_weight <= 0):
        ap.error("The frame readout needs a FireRed teacher and a positive transfer weight")
    if opts.dual_readout and (not opts.speech_aed or not opts.speech_kd_weight):
        ap.error("The dual readout needs the matching FireRed speech model")
    if opts.speech_aed:
        from clean_and_distill_phase1 import assert_allowed_teacher_model
        assert_allowed_teacher_model(str(opts.speech_aed))
        if not opts.speech or not 0 <= opts.speech_kd_weight < 1 or opts.speech_temperature <= 0:
            ap.error("Check the speech corpus, AED loss weight and temperature")
        if not opts.speech_kd_weight and not opts.frame_readout:
            ap.error("Choose a positive AED loss weight or a frame readout")
    if opts.english_ctc_weight < 0 or (opts.cmudict and not opts.english_ctc_weight) or (
            opts.english_ctc_weight and not opts.speech):
        ap.error("English CTC requires speech and a positive weight to use CMUdict")
    if opts.edge_jitter < 0 or (opts.edge_jitter and not opts.speech):
        ap.error("Edge jitter needs a speech corpus and a nonnegative number of seconds")
    if opts.paired_keys and (opts.paired_keys < 0 or not opts.speech or not opts.ctc_weight or opts.freeze_keyboard):
        ap.error("Use positive paired-key supervision with speech, phonetic CTC and a trainable keyboard")
    if opts.competitors and (not opts.speech or opts.risk_batch < 1 or opts.risk_temperature <= 0):
        ap.error("N-best examples require speech, a positive batch and a positive temperature")
    if opts.risk_weight < 0 or (opts.risk_weight and not opts.competitors):
        ap.error("Use a nonnegative risk weight with --competitors")
    if bool(opts.supplement) != bool(opts.supplement_rate) or not 0 <= opts.supplement_rate <= 1:
        ap.error("Select both --supplement and --supplement-rate in (0, 1]")
    if bool(opts.phrase_bank) != bool(opts.splice_rate) or not 0 <= opts.splice_rate <= 1:
        ap.error("Select both --phrase-bank and --splice-rate in (0, 1]")
    if opts.speech_shares:
        opts.speech_shares = dict(zip(("cmn", "csw", "en", "regional_cmn", "yue"), opts.speech_shares))
    return opts


@torch.no_grad()
def text_source(path, model, initialize):
    info = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    spec = info["spec"]
    if spec.get("tier") != "" or info["step"] < 1:
        raise ValueError("Use an independently trained text-only teacher")
    teacher = AlignedModel.from_checkpoint(path, model.tok).eval().requires_grad_(False).bfloat16().cuda()
    if initialize:
        w = teacher.embed.weight.float()
        w = w - w.mean(0)
        # Preserve neighborhoods of the text rows without requiring matched hidden dimensions.
        _, directions = torch.linalg.eigh(w.T @ w)
        new = w @ directions[:, -model.net.cfg.d_model:]
        scale = math.sqrt(model.net.cfg.d_model) * .018
        model.embed.weight.mul_(.35).add_(F.normalize(new, dim=1) * scale)
    return teacher


def optimizer_for(model, args):
    model.net.lm_head_bias.requires_grad_(False)
    if args.freeze_keyboard:
        model.net.requires_grad_(False)
        model.net.audio_frontend.requires_grad_(True)
    if model.encoder is not None:
        model.encoder.requires_grad_(False)
        if args.encoder_top:
            for layer in model.encoder.layers[-args.encoder_top:]:
                layer.requires_grad_(True)
            model.encoder.ln_post.requires_grad_(True)
        else:
            model.encoder.eval().bfloat16()
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            lr = args.encoder_lr
        elif name.startswith("net.audio_frontend."):
            lr = args.audio_lr
        elif ".language_gate." in name:
            lr = args.language_lr
        elif name == "net.embed_tokens.weight":
            lr = args.embedding_lr
        else:
            lr = args.decoder_lr
        decay = .05 if p.ndim >= 2 and not name.endswith("embed_tokens.weight") else 0.
        groups[lr, decay].append(p)
    config = [{"params": ps, "initial_lr": lr, "lr": lr, "weight_decay": wd}
              for (lr, wd), ps in groups.items()]
    return torch.optim.AdamW(config, betas=(.9, .95), eps=1.e-8, fused=True)


def save(model, args, step, report, adapters=None):
    weights = adapters.merged(model) if adapters else model.state_dict()
    state = {n: p.detach().to(device="cpu", dtype=torch.bfloat16)
             if p.ndim >= 2 and not n.endswith(("router.weight", "language_gate.weight")) else p.detach().cpu()
             for n, p in weights.items()}
    payload = dict(step=step, spec=model.spec, model=state, metrics=report,
                   encoder_top=min(args.encoder_top, len(model.spec["indices"])), encoder_window_mode="noncausal_104",
                   encoder_lora_active=False, speech_text_ffn_dim=0)
    dest = args.out / f"step_{step:06}.pt"
    tmp = dest.with_suffix(".partial")
    torch.save(payload, tmp)
    tmp.replace(dest)
    print("Saved", dest, dest.stat().st_size, flush=True)


def losses(model, args, ids, ix, target, memory, teacher, *, speech_soft=None, prior=None, prior_weight=0.,
           forecast=None, languages=None, dual=None, teacher_head=None, homophones=None):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tap = (2*len(model.net.layers))//3 if forecast is not None else None
        out = model.net(ids, audio_memory=memory, valid=ids.ne(0), return_logits=False,
                        router_group_targets=prior, forecast_layer=tap)
        hidden = out["hidden"].flatten(0, 1).index_select(0, ix)
        logits = model.logits(hidden)
    zero = logits.new_zeros(())
    kl = ratio = zero
    if dual is not None:
        base, ce, kl, ratio = dual.loss(hidden, logits, target, speech_soft, model.embed.weight,
                                        teacher_head, args.speech_kd_weight, args.speech_temperature)
    elif speech_soft is not None:
        base, ce, kl, ratio = speech_soft.loss(logits, target, args.speech_kd_weight)
    elif teacher is not None:
        with torch.no_grad():
            ref = teacher.supervised(teacher.embed(ids), ix)
        base, ce, kl, ratio = compute_ratio_gated_distill_loss(
            logits, ref, target, temperature=args.temperature, kl_max_weight=args.kd_weight)
    else:
        base = ce = F.cross_entropy(logits, target)
    sound = letters = zero
    if forecast is not None:
        targets = forecast.targets(languages, ids.size(1), ix, target)
        states = out["forecast"].flatten(0, 1).index_select(0, ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sound, letters = forecast(states, targets)
        base = base + args.forecast_weight * (sound + .6*letters)
    rank = correct = compared = zero
    if homophones is not None:
        rank, correct, compared = homophones(logits, target, ix, ids.size(1), languages)
        base = base + args.homophone_weight * rank
    z = logits.logsumexp(-1)
    if memory is None:
        base = base + args.z_weight * z.square().mean()
        if not args.preflight and not args.attention_adapter:
            with torch.no_grad():
                model.net.lm_head_bias.sub_(.15 * z.mean())
    if not args.freeze_keyboard:
        base = base + args.balance_weight * out["aux_loss"] + prior_weight * out["router_prior_loss"]
    with torch.no_grad():
        n = target.numel()
        values = torch.stack([ce * n, kl * n, ratio * n, z.abs().sum(), (logits.argmax(1) == target).sum(),
                              out["aux_loss"] * n, out["router_prior_loss"] * n, sound*n, letters*n, target.new_tensor(n),
                              rank*compared, correct, compared])
    return base, values


def report_values(stats):
    ce, kl, ratio, z, ok, aux, routing, sound, letters, n, rank, correct, compared = stats.tolist()
    metrics = dict(ce=round(ce/n, 4), kl=round(kl/n, 4), gate=round(ratio/n, 3), abs_log_z=round(z/n, 3),
                acc=round(ok/n, 4), load_loss=round(aux/n, 4), language_loss=round(routing/n, 4),
                sound=round(sound/n, 4), spelling=round(letters/n, 4), tokens=int(n))
    if compared:
        metrics.update(homophone_ce=round(rank/compared, 4), homophone_acc=round(correct/compared, 4),
                       homophone_tokens=int(compared))
    return metrics


def train(args, tok, text, speech):
    device = torch.device("cuda")
    if args.init:
        model = MobileModel.from_checkpoint(args.init, tok, attach=args.audio_init, indices=args.indices)
    else:
        model = MobileModel.create(args.size, tok, args.audio_init, args.indices)
    if args.language_layers:
        model.add_language_gates(args.language_layers)
    if args.acoustic_experts:
        if model.spec.get("acoustic_experts"):
            raise ValueError("This model already has acoustic language experts")
        model.add_acoustic_experts(args.acoustic_experts)
    if (model.encoder is None) != (speech is None):
        raise ValueError("Select a speech corpus and an acoustic encoder together")
    if (model.net.cfg.d_model, args.size) not in {(512, "M"), (384, "S")}:
        raise ValueError("The selected size differs from the checkpoint")
    phones = Pronunciation(tok, args.lexicons) if args.ctc_weight > 0 and speech else None
    if args.alignment_weight and not phones:
        raise ValueError("Alignment supervision needs phonetic CTC targets")
    if args.phone_head and not phones:
        raise ValueError("The phonetic head needs speech and a positive CTC weight")
    if phones and (args.phone_head or model.spec.get("ctc_classes")):
        model.add_phone_head(len(phones.rows))
    model.train().to(device)
    adapters = None
    if args.attention_adapter:
        from songyan_omni.attention_adaptation import AttentionAdapters
        model.encoder.eval().bfloat16()
        adapters = AttentionAdapters(model, args.adapter_rank, args.attention_adapter == "blora").to(device)
        group = dict(params=adapters.parameters(), initial_lr=args.decoder_lr, lr=args.decoder_lr, weight_decay=.0005)
        optim = torch.optim.AdamW([group], betas=(.9, .95), fused=True)
    else:
        optim = optimizer_for(model, args)
    depth = None
    if args.fade_layers:
        from songyan_omni.encoder_depth import EncoderDepth
        depth = EncoderDepth(model, args.fade_layers)
        # Retained layers must learn to compensate for the disappearing ones.
        for i, block in enumerate(model.encoder.layers):
            if i not in depth.keep:
                block.requires_grad_(False)
    teacher = text_source(args.text_teacher, model, not args.init) if args.text_teacher else None
    aed = None
    if args.speech_aed:
        from songyan_omni.cross_tokenizer import FireRedTeacher
        aed = FireRedTeacher(args.speech_aed, tok, device, args.speech_temperature)
        print("Shared symbols", aed.table.classes-1, flush=True)
    routing = None
    adaptive = model.net.cfg.language_layers and not args.freeze_keyboard
    if adaptive:
        if args.router_profile:
            raise ValueError("Choose adaptive language routing or fixed expert pairs")
        from songyan_omni.language_routing import LanguageSupervision
        routing = LanguageSupervision(tok, device)
    elif args.router_profile:
        from songyan_omni.language_routing import LanguageRouting
        pairs = json.loads(args.router_profile.read_text())["assignments"]
        if len(pairs) != len(model.net.layers) or any(sorted(layer) != [0, 0, 1, 1, 2, 2, 3, 3] for layer in pairs):
            raise ValueError("Supply disjoint expert pairs for each layer of this student")
        routing = LanguageRouting(tok, pairs, device)
    homophones = None
    if args.homophone_weight:
        from songyan_omni.pronunciation import HomophoneLoss
        homophones = HomophoneLoss(phones or Pronunciation(tok, args.lexicons), device)
    forecast = dual = teacher_head = None
    parameters = list(adapters.parameters()) if adapters else [p for p in model.parameters() if p.requires_grad]
    sound = None
    if args.english_ctc_weight:
        from songyan_omni.sound_ctc import EnglishCTC
        sound = EnglishCTC(model.net.cfg.d_model, args.cmudict).to(device)
        parameters.extend(sound.parameters())
        optim.add_param_group(dict(params=sound.parameters(), lr=.002, initial_lr=.002, weight_decay=.01))
        sound_sum, sound_rows, sound_skipped = torch.zeros((), device=device), 0, 0
    transfer = None
    if args.frame_readout:
        from songyan_omni.acoustic_transfer import AcousticTransfer
        source = torch.load(args.frame_readout, weights_only=True, map_location="cpu")
        transfer = AcousticTransfer(model.net.cfg.d_model, aed.model.ctc.ctc_lo.in_features, source["offset"])
        transfer.load_state_dict(source["projection"])
        transfer.to(device)
        parameters.extend(transfer.parameters())
        optim.add_param_group(dict(params=transfer.parameters(), lr=.00045, initial_lr=.00045, weight_decay=.01))
        print("Teacher offset in 40 ms frames", transfer.offset, flush=True)
    if args.dual_readout:
        from songyan_omni.cross_tokenizer import DualReadout
        teacher_head = aed.model.decoder.tgt_word_prj.weight
        dual = DualReadout(model.net.cfg.d_model, teacher_head.size(1)).to(device)
        dual.load_state_dict(torch.load(args.dual_readout, weights_only=True, map_location="cpu"))
        parameters.extend(dual.parameters())
        optim.add_param_group(dict(params=dual.parameters(), lr=.00035, initial_lr=.00035, weight_decay=.01))
    if args.forecast_weight:
        from songyan_omni.forecast import PronunciationForecast
        forecast = PronunciationForecast(phones, model.net.cfg.d_model).to(device)
        parameters.extend(forecast.parameters())
        # This readout is discarded at export and needs to catch up to a pretrained trunk.
        optim.add_param_group(dict(params=forecast.parameters(), lr=.002, initial_lr=.002, weight_decay=.01))
    print("Model", model.spec, model.net.parameter_breakdown(), flush=True)
    print("Trainable", sum(p.numel() for p in parameters), "total", sum(p.numel() for p in model.parameters()),
          "encoder top", args.encoder_top, "windows 104 LoRA off", flush=True)
    mel = MelExtractor(device) if speech else None
    rows = torch.tensor(phones.rows, device=device) if phones else None
    start = time.monotonic()
    counts = defaultdict(int)
    seconds, ctc_total, ctc_skipped = 0., torch.zeros((), device=device), 0
    total_tokens = 0
    speech_aligned = speech_labels = 0
    guide_total, guided = torch.zeros((), device=device), 0
    frame_stats = torch.zeros(3, device=device)
    paired_keys = None
    if args.paired_keys:
        from build_typo_benchmark import QWERTY_NEIGHBORS, syllable_to_flypy
        from songyan_omni.paired_keys import PairedKeys
        paired_keys = PairedKeys(phones, syllable_to_flypy, QWERTY_NEIGHBORS, args.seed+727)
    sequence = None
    if args.competitors:
        from songyan_omni.sequence_risk import SequenceBatch
        sequence = SequenceBatch(args.speech, args.competitors, args.risk_batch, args.seed+127)
        sequence_stats = torch.zeros(3, device=device)
    transfer_stats = torch.zeros(2, device=device)
    for step in range(1, args.steps + 1):
        if depth:
            # Exercise the full schedule in a dry run, including the exported depth.
            duration = min(args.steps, args.fade_steps)
            depth.set_progress(step - 1, max(1, duration - 1))
            if step == duration:
                depth.set_progress(1, 1)
                depth.finish()
                print("Compact encoder", model.spec, flush=True)
                depth = None
        prior_weight = 0.
        if adaptive:
            prior_weight = args.language_weight
        elif routing:
            t = min(1., (step-1) / max(1, args.steps*args.router_fade))
            prior_weight = args.router_weight * (.5 + .5*math.cos(math.pi*t))
        scale = cosine_warmup_lr_scale(step, args.steps, args.warmup, min_scale=args.min_lr_scale)
        for g in optim.param_groups:
            g["lr"] = scale * g["initial_lr"]
        optim.zero_grad(set_to_none=True)
        do_text = not args.freeze_keyboard and (not speech or step == 1 or step % args.text_every == 0)
        if speech:
            waves, texts, languages, contexts = speech.batch()
            seconds += sum(map(len, waves)) / 16000
            ids, ix, target = speech_targets(tok, texts, contexts, device)
            encoded = aed.encode(waves) if transfer is not None else None
            soft = (aed.targets(waves, texts, native=dual is not None, encoded=encoded)
                    if aed and args.speech_kd_weight else None)
            if soft is not None:
                speech_aligned += len(soft.index)
                speech_labels += len(target)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                frames, lengths, ctc, frame_scores = model.audio_frames(waves, mel, ctc_rows=rows)
                memory = model.net.audio_frontend.memory(frames, lengths)
                if sound is not None:
                    sound_loss, active, omitted = sound(frames, lengths, texts)
                    sound_sum += sound_loss.detach()
                    sound_rows += active
                    sound_skipped += omitted
                if transfer is not None:
                    feature_loss, similarity = transfer(frames, lengths, encoded[:2], aed.model.ctc.ctc_lo)
                    transfer_stats += torch.stack((feature_loss.detach(), similarity))
            del frames, encoded
            guide = (AlignmentGuide.prepare(phones, ctc, lengths, texts, languages, contexts)
                     if args.alignment_weight else None)
            if guide:
                memory = guide.attach(memory)
            prior = routing.targets(languages, ids.size(1), ix, target) if prior_weight else None
            loss, values = losses(model, args, ids, ix, target, memory, None, speech_soft=soft,
                                  prior=prior, prior_weight=prior_weight, forecast=forecast, languages=languages,
                                  dual=dual, teacher_head=teacher_head, homophones=homophones)
            if sound is not None:
                loss = loss + args.english_ctc_weight * sound_loss
                del sound_loss
            if transfer is not None:
                loss = loss + args.transfer_weight * feature_loss
                del feature_loss
            if guide:
                alignment = guide.loss()
                guide_total += alignment.detach()
                guided += len(guide.row)
                loss = loss + args.alignment_weight * alignment
                del guide, alignment
            if phones:
                phone_targets = [phones.encode(t, lang) for t, lang in zip(texts, languages, strict=True)]
                ctc_loss, skipped = phones.loss_from_targets(ctc, lengths, phone_targets)
                if frame_scores is not None and args.frame_language_weight:
                    weights = frame_languages(ctc, lengths, phone_targets, phones.languages)
                    frame_loss = frame_language_loss(frame_scores, weights)
                    loss = loss + args.frame_language_weight * frame_loss
                    with torch.no_grad():
                        hits = weights.gather(-1, frame_scores.argmax(-1, keepdim=True)).sum()
                        frame_stats += torch.stack((frame_loss, hits, weights.sum()))
                    del frame_loss, weights
                ctc_total += ctc_loss.detach()
                ctc_skipped += skipped
                loss = loss + args.ctc_weight * ctc_loss
            (loss * (1. - args.text_weight if do_text else 1.)).backward()
            counts["speech"] += values
            total_tokens += target.numel()
            del memory, ctc, frame_scores, loss, soft
        if paired_keys:
            paired = paired_keys.batch(speech.current_records, device)
            if paired:
                ids, ix, target, groups = paired
                prior = routing.targets(groups, ids.size(1), ix, target) if prior_weight else None
                loss, values = losses(model, args, ids, ix, target, None, None, prior=prior,
                                      prior_weight=prior_weight, languages=groups, homophones=homophones)
                (args.paired_keys * loss).backward()
                counts["paired_keys"] += values
                total_tokens += target.numel()
        if sequence:
            reference_ce, risk, probability = sequence.loss(model, mel, device, args.risk_temperature)
            # Both arms revisit exactly the same labelled recordings, including their EOS.
            (.10 * reference_ce + args.risk_weight * risk).backward()
            sequence_stats += torch.stack((reference_ce.detach(), risk.detach(), probability))
            del reference_ce, risk
        if do_text:
            ids, ix, target, groups = text.batch(args.text_batch, device, with_groups=True)
            prior = routing.targets(groups, ids.size(1), ix, target) if prior_weight else None
            loss, values = losses(model, args, ids, ix, target, None, teacher, prior=prior,
                                  prior_weight=prior_weight, forecast=forecast, languages=groups, homophones=homophones)
            (loss * (args.text_weight if speech else 1.)).backward()
            counts["typing"] += values
            total_tokens += target.numel()
        if args.attention_adapter == "blora":
            divergence = adapters.divergence()
            (args.adapter_kl * divergence).backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., foreach=True, error_if_nonfinite=True)
        if not args.preflight:
            optim.step()
        if not args.freeze_keyboard:
            model.net.update_moe_balance_biases(update=not args.preflight and adapters is None)
        checkpoint = not args.preflight and (step == args.steps or step % args.save_every == 0)
        if step in (1, 5, 15) or step % args.log_every == 0 or step % 250 == 0 or step == args.steps or checkpoint:
            now = time.monotonic() - start
            load = torch.stack([b.moe.last_load for b in model.net.layers])
            report = dict(step=step, elapsed=round(now, 2), step_s=round(now/step, 4),
                          token_s=int(total_tokens/now), total_tokens=total_tokens,
                          grad=round(norm.item(), 3), peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 2),
                          hours=round(seconds/3600, 3), router_min=round(load.min().item(), 4),
                          router_max=round(load.max().item(), 4))
            report.update((k, report_values(v)) for k, v in counts.items())
            counts.clear()
            if phones:
                report.update(ctc=round(ctc_total.item()/step, 3), ctc_skipped=ctc_skipped)
            if model.spec.get("acoustic_experts") and args.frame_language_weight and phones:
                frame_ce, hits, mass = frame_stats.tolist()
                report.update(frame_language_ce=round(frame_ce/step, 4), frame_language_hits=round(hits/max(1., mass), 4))
            if args.attention_adapter == "blora":
                report.update(adapter_kl=round(divergence.item(), 6))
            if sound is not None:
                report.update(english_ctc=round(sound_sum.item()/step, 4), english_utterances=sound_rows,
                              english_skipped=sound_skipped)
            if routing:
                report.update(language_weight=round(prior_weight, 6))
            if sequence:
                ref_ce, expected, prob = (sequence_stats/step).tolist()
                report.update(sequence_ce=round(ref_ce, 4), expected_mer=round(expected, 5),
                              reference_probability=round(prob, 4), sequence_hours=round(sequence.hours, 3))
            if transfer is not None:
                error, cosine = (transfer_stats/step).tolist()
                report.update(teacher_frame_error=round(error, 4), teacher_frame_cosine=round(cosine, 4))
            if aed and args.speech_kd_weight:
                report.update(aligned_speech_fraction=round(speech_aligned/speech_labels, 4))
            if args.alignment_weight:
                report.update(alignment=round(guide_total.item()/step, 4), guided_tokens=guided)
            print(json.dumps(report), flush=True)
            if step == 15 or step % 250 == 0 or step == args.steps:
                print("Typing shares", shares(text.counts), flush=True)
                if paired_keys:
                    print("Paired keys", dict(paired_keys.counts), flush=True)
                if sequence:
                    print("N-best shares", shares(sequence.counts), flush=True)
                if speech:
                    print("Speech shares", shares(speech.counts), "sources", dict(speech.sources), flush=True)
                    print("Mixed speech", speech.mix_stats(), flush=True)
            if checkpoint:
                save(model, args, step, report, adapters)


def main():
    args = args_for_run()
    print(args, flush=True)
    if args.freeze_keyboard and not args.speech:
        raise ValueError("A frozen keyboard needs a trainable speech module")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    text = TypingStream(args.typing, seed=args.seed, token_limit=args.token_limit, mix_key_share=args.mix_key_share)
    speech = None
    if args.speech:
        speech = SpeechStream(args.speech, args.batch, workers=args.workers, seed=args.seed,
                              silence=args.silence, concat=args.concat, noise=args.noise, edge_jitter=args.edge_jitter,
                              dense_csw=args.dense_csw, hotwords=args.hotwords, long_form=args.long_form,
                              speech_shares=args.speech_shares, phrase_bank=args.phrase_bank,
                              splice_rate=args.splice_rate, supplement=args.supplement,
                              supplement_rate=args.supplement_rate, alternates=args.alternates)
    try:
        torch.manual_seed(args.seed)
        train(args, tok, text, speech)
    finally:
        if speech:
            speech.close()


if __name__ == "__main__":
    main()

