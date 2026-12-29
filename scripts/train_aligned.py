#!/usr/bin/env python3
"""Adapt an aligned speech or pure text initialization with externally labelled targets.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/train_aligned.py --init DIR \
       --tokenizer FILE --typing DIR [--speech DIR] --out DIR --steps 600 --preflight
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from songyan_omni.aligned import AlignedModel, NativeTranscriptControl, constrain_speech_logits, speech_answer
from songyan_omni.aligned_experts import routing_loss, set_expert_fraction
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor, cosine_warmup_lr_scale
from songyan_omni.unified_batches import TypingStream, SpeechStream


def shares(counts):
    n = max(1, sum(counts.values()))
    return {k: round(100 * v / n, 2) for k, v in sorted(counts.items())}


def optimizer_for(model, args):
    groups = defaultdict(list)
    model.logit_offset.requires_grad_(False)
    if model.encoder is not None:
        model.encoder.requires_grad_(False)
        if args.encoder_top:
            for layer in model.encoder.layers[-args.encoder_top:]:
                layer.requires_grad_(True)
            for part in (model.encoder.ln_post, model.encoder.proj1, model.encoder.proj2):
                part.requires_grad_(True)
        else:
            model.encoder.eval().bfloat16()
    if args.spelling_only:
        model.requires_grad_(False)
        model.spelling.requires_grad_(True)
    if args.response_only:
        model.decoder.requires_grad_(False)
        if args.text_weight > 0:
            model.embed.requires_grad_(True)
    if args.freeze_decoder:
        model.decoder.requires_grad_(False)
        model.embed.requires_grad_(True)
    if args.decoder_top is not None:
        if not 0 < args.decoder_top <= len(model.decoder.layers):
            raise ValueError("Choose at least one decoder layer within the checkpoint")
        model.decoder.layers[:-args.decoder_top].requires_grad_(False)
    if args.freeze_embeddings:
        model.embed.requires_grad_(False)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            lr = args.encoder_lr
        elif name.startswith("spelling."):
            lr = args.spelling_lr
        elif name.startswith("response."):
            lr = args.response_lr
        elif name.endswith(".mlp.router.weight"):
            lr = args.router_lr
        elif name == "decoder.embed_tokens.weight":
            lr = args.embedding_lr
        else:
            lr = args.decoder_lr
        decay = .02 if p.ndim > 1 and name != "decoder.embed_tokens.weight" else 0
        groups[lr, decay].append(p)
    data = [{"params": params, "initial_lr": lr, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in groups.items()]
    return torch.optim.AdamW(data, betas=(.9, .95), eps=1e-8, fused=True)


def process_batch(model, args, audio, text, mel, recovery, corruption, *, speech, scale):
    weights = None
    if speech:
        waves, refs, languages, contexts = audio.batch()
        if recovery is not None:
            converted = [recovery.answer(lang, txt, corruption=corruption if (
                args.recovery_rate and corruption.random() < args.recovery_rate) else None)
                for lang, txt in zip(languages, refs, strict=True)]
            prompts, scales = zip(*converted, strict=True)
            weights = torch.tensor([w for seq in scales for w in seq], device=mel.device)
        else:
            prompts = [speech_answer(model.tok, lang, txt) for lang, txt in zip(languages, refs, strict=True)]
        # The FFT and dynamic-range clamp need 32-bit accumulation.
        fb, valid = mel.batch_wavs_to_mels(waves, model.encoder.subsampler.conv1.weight.dtype)
        lens = mel.compute_post_cnn_lens_cpu(waves)
    else:
        ids, ix, labels = text.batch(args.text_batch, mel.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if speech:
            feats = model.encoder(fb, causal=False, valid_lengths=valid)["audio_embeds"]
            x, ix, labels = model.audio_inputs(feats, lens, contexts, prompts)
        else:
            x = model.embed(ids)
        outputs, gate = model.supervised(x, ix, speech_labels=labels if speech else None, return_gate=True)
        logits = outputs.float()
        if args.vocab_schedule:
            logits[:, recovery.cut:] += recovery.penalty
    if speech and args.match_speech_decoding:
        predicted = constrain_speech_logits(logits, labels, model.text_rows, model.lang_rows)
        weights = predicted.float() if weights is None else weights * predicted
    costs = F.cross_entropy(logits, labels, reduction="none")
    ce = costs.mean()
    log_z = torch.logsumexp(logits, -1)
    if gate is not None and weights is not None:
        from songyan_omni.resegmentation import spelling_loss
        loss = spelling_loss(logits, labels, weights, gate, model.text_rows)
    else:
        loss = ce if weights is None else (costs * weights).sum() / weights.sum()
    if not speech:
        loss = loss + args.z_weight * log_z.square().mean()
    if "experts" in model.spec:
        loss = loss + .01 * routing_loss(model)
    (loss * scale).backward()
    with torch.no_grad():
        if not speech and not args.preflight:
            # A common offset leaves probabilities unchanged. Learn its level from training only.
            model.logit_offset.sub_(.12 * log_z.mean())
        valid = (weights > 0) if weights is not None else torch.ones_like(labels, dtype=torch.bool)
        stats = torch.stack(((costs * valid).sum(), (log_z.abs() * valid).sum(),
                             ((logits.argmax(1) == labels) & valid).sum(), valid.sum()))
        return stats, (sum(map(len, waves)) / 16000 if speech else 0)


def store(model, args, step, stats, curriculum):
    name = f"step_{step:06}.pt"
    dest = args.out / name
    state = {k: v.detach().to("cpu", dtype=torch.bfloat16) if v.ndim >= 2 else v.detach().cpu()
             for k, v in model.state_dict().items()}
    payload = dict(step=step, model=state, spec=model.spec, metrics=stats, encoder_top=args.encoder_top,
                   encoder_window_mode="noncausal_104", encoder_lora_active=False, speech_text_ffn_dim=0)
    if curriculum is not None and curriculum.remaining:
        payload["temporary_pieces"] = [p.hex() for p in curriculum.remaining]
        payload["spec"] = dict(model.spec, temporary_tokens=len(payload["temporary_pieces"]))
    torch.save(payload, dest.with_suffix(".partial"))
    dest.with_suffix(".partial").replace(dest)
    print("Saved", dest, dest.stat().st_size, flush=True)


def train(model, args, speech, typing):
    device = torch.device("cuda")
    mel = MelExtractor(device)
    recovery = curriculum = None
    corruption = random.Random(args.seed + 2921)
    if args.source_tokenizer:
        from transformers import Qwen2TokenizerFast
        from songyan_omni.resegmentation import PieceRecovery
        tokenizer = Qwen2TokenizerFast.from_pretrained(args.source_tokenizer, local_files_only=True)
        if args.vocab_schedule:
            from songyan_omni.vocabulary_curriculum import VocabularyCurriculum, retirement_plan
            plan = retirement_plan(args.source_tokenizer, model.tok, args.vocab_counts)
            recovery = curriculum = VocabularyCurriculum(tokenizer, model.tok, args.unchanged_weight,
                                                         plan, args.vocab_schedule, args.seed)
            curriculum.attach(model, args.init)
        else:
            recovery = PieceRecovery(tokenizer, model.tok, args.unchanged_weight)
    model.to(device).train()
    optim = optimizer_for(model, args)
    parameters = [p for p in model.parameters() if p.requires_grad]
    print("Trainable", sum(p.numel() for p in parameters), "encoder top", args.encoder_top, "lora", False,
          "audio windows", 104, "peak initial GB", torch.cuda.max_memory_allocated()/1e9, flush=True)
    begin = time.monotonic()
    metrics, seconds = {}, 0.
    for step in range(1, args.steps + 1):
        if curriculum is not None:
            curriculum.begin_step(step)
        if "experts" in model.spec:
            fraction = min(1., step / max(1, args.sparsify_steps))
            set_expert_fraction(model, fraction)
        lr_scale = cosine_warmup_lr_scale(step, args.steps, args.warmup, min_scale=.20)
        for g in optim.param_groups:
            g["lr"] = g["initial_lr"] * lr_scale
        optim.zero_grad(set_to_none=True)
        do_text = not speech or (args.text_weight > 0 and (step % args.text_every == 0 or step == 1))
        tasks = []
        if speech:
            tasks.append(("speech", 1.0 - args.text_weight if do_text else 1.0))
        if do_text:
            tasks.append(("typing", args.text_weight if speech else 1.0))
        for task, scale in tasks:
            values, duration = process_batch(model, args, speech, typing, mel, recovery, corruption,
                                             speech=task == "speech", scale=scale)
            metrics[task] = metrics.get(task, 0) + values
            seconds += duration
        if args.response_only and model.embed.weight.grad is not None:
            from songyan_omni.response import freeze_speech_rows
            freeze_speech_rows(model.embed.weight.grad)
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., foreach=True)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Non-finite gradient at step {step}")
        if not args.preflight:
            optim.step()
            if "experts" in model.spec:
                for layer in model.decoder.layers:
                    layer.mlp.update_balance_bias(.0005)
        transition = curriculum is not None and curriculum.finish_step(model, step)
        save = step == args.steps or (step % args.save_every == 0 and (
            curriculum is None or transition or not curriculum.remaining))
        if step in (1, 5, 15) or step % args.log_every == 0 or transition or save:
            elapsed = time.monotonic() - begin
            report = dict(step=step, elapsed=round(elapsed, 2), step_s=round(elapsed/step, 3),
                          grad=round(norm.item(), 3), peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 2),
                          hours=round(seconds/3600, 3))
            if curriculum is not None:
                report.update(vocab_rows=curriculum.size, keep_probability=round(curriculum.prob, 4))
            for task, v in metrics.items():
                ce, z, ok, n = v.tolist()
                report[task] = dict(ce=round(ce/n, 4), abs_log_z=round(z/n, 3), acc=round(ok/n, 4), tokens=int(n))
            if "experts" in model.spec:
                loads = torch.stack([layer.mlp.last_load for layer in model.decoder.layers]).mean(0)
                report.update(sparse_fraction=round(fraction, 4),
                              load=[round(n, 4) for n in loads.tolist()])
            metrics.clear()
            print(json.dumps(report), flush=True)
            if step == 15 or step % 250 == 0 or step == args.steps:
                print("Typing shares", shares(typing.counts), flush=True)
                if speech:
                    print("Speech shares", shares(speech.counts), "sources", dict(speech.sources), flush=True)
                    print("Mixed speech", speech.mix_stats(), flush=True)
        if not args.preflight and save:
            store(model, args, step, report, curriculum)


def main():
    parser = argparse.ArgumentParser()
    for name in ("init", "tokenizer", "typing", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--match-speech-decoding", action="store_true",
                        help="Train only on the legal language and transcript choices at inference")
    parser.add_argument("--native-control", action="store_true",
                        help="ASR-only comparison with the full source text vocabulary")
    parser.add_argument("--typing-tokenizer", type=Path, help="Read cached typing examples encoded with an older tokenizer")
    parser.add_argument("--source-tokenizer", type=Path, help="Split removed tokens inside their original boundaries")
    parser.add_argument("--vocab-counts", type=Path, help="Source BPE frequencies on training transcripts")
    parser.add_argument("--vocab-schedule", type=json.loads,
                        help="Shrink tied rows after each [step, size] in this JSON array")
    parser.add_argument("--unchanged-weight", type=float, default=1.,
                        help="Relative CE weight for speech tokens unaffected by the vocabulary change")
    parser.add_argument("--recovery-rate", type=float, default=0.,
                        help="Teach the correct continuation after a repeated prefix on this fraction of utterances")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--text-batch", type=int, default=160)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--text-every", type=int, default=2)
    parser.add_argument("--text-weight", type=float, default=.30)
    parser.add_argument("--freeze-decoder", action="store_true", help="Adapt only token rows in the decoder")
    parser.add_argument("--decoder-top", type=int, help="Keep the lower decoder layers frozen during adaptation")
    parser.add_argument("--freeze-embeddings", action="store_true", help="Keep both the input and output rows fixed")
    parser.add_argument("--embedding-lr", type=float, default=2.e-4)
    parser.add_argument("--decoder-lr", type=float, default=3.e-5)
    parser.add_argument("--spelling-width", type=int, default=0,
                        help="Add a gated correction at the transcript readout")
    parser.add_argument("--spelling-only", action="store_true", help="Freeze the whole decoder and acoustic tower")
    parser.add_argument("--spelling-lr", type=float, default=.0008)
    parser.add_argument("--response-width", type=int, default=0,
                        help="Add a parallel MLP active only on transcript and keyboard inputs")
    parser.add_argument("--response-only", action="store_true", help="Lock speech prefill during response training")
    parser.add_argument("--response-lr", type=float, default=.0002)
    parser.add_argument("--router-lr", type=float, default=2.e-4)
    parser.add_argument("--sparsify-steps", type=int, default=0,
                        help="Fade out unselected FFN groups during the first training steps")
    parser.add_argument("--encoder-lr", type=float, default=3.e-6)
    parser.add_argument("--encoder-top", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--z-weight", type=float, default=.0005)
    parser.add_argument("--seed", type=int, default=56130)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--long-form", type=float, default=0.)
    parser.add_argument("--speech-shares", type=json.loads)
    parser.add_argument("--dense-csw", type=float, default=0.)
    parser.add_argument("--concat", type=float, default=.15)
    parser.add_argument("--silence", type=float, default=.05)
    parser.add_argument("--hotwords", type=float, default=.12)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--preflight", action="store_true", help="Forward and backward without an optimizer update")
    args = parser.parse_args()
    if args.vocab_schedule is not None:
        if (not args.vocab_schedule or not args.vocab_counts or not args.source_tokenizer
                or not args.init.is_dir() or not args.speech or not args.freeze_embeddings
                or args.text_weight or args.recovery_rate or args.spelling_width or args.response_width
                or args.vocab_schedule[-1][0] > args.steps):
            parser.error("Use a speech initialization, source tokenizer and counts, frozen embeddings, "
                         "zero text weight and a schedule ending within the training run")
    if not 0 <= args.recovery_rate <= 1 or (args.recovery_rate and not args.source_tokenizer):
        parser.error("Repetition recovery needs a source tokenizer and probability from 0 to 1")
    if args.spelling_only and (args.text_weight or args.encoder_top or args.freeze_decoder or args.response_only
                              or not args.speech or not args.source_tokenizer or args.unchanged_weight >= 1.):
        parser.error("For spelling-only training use speech, a source tokenizer and a reduced unchanged weight")
    if args.response_only and (args.encoder_top or args.decoder_top or args.freeze_decoder):
        parser.error("Use the original speech tower and decoder for fixed-prefix training")
    if args.freeze_decoder and (args.decoder_top or args.freeze_embeddings):
        parser.error("Embedding-only training requires trainable embeddings and a fully frozen decoder")
    if not 0 < args.unchanged_weight <= 1 or (args.unchanged_weight != 1 and not args.source_tokenizer):
        parser.error("Select a source tokenizer and a positive weight at most 1 for unchanged tokens")
    if args.sparsify_steps > min(args.save_every, args.steps) and not args.preflight:
        parser.error("Finish the transition to sparse routing before saving a checkpoint")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(args, flush=True)
    if args.native_control and (not args.speech or args.text_weight or args.source_tokenizer):
        parser.error("Use the full vocabulary for a speech-only comparison without resegmentation")
    tok = NativeTranscriptControl(args.tokenizer) if args.native_control else SongyanUnifiedTokenizer.load(args.tokenizer)
    speech = None
    if args.speech:
        speech = SpeechStream(args.speech, args.batch, workers=args.workers, noise=args.noise, seed=args.seed,
                              concat=args.concat, silence=args.silence, hotwords=args.hotwords,
                              dense_csw=args.dense_csw, long_form=args.long_form, speech_shares=args.speech_shares)
    try:
        torch.manual_seed(args.seed)
        recode = (SongyanUnifiedTokenizer.load(args.typing_tokenizer), tok) if args.typing_tokenizer else None
        typing = TypingStream(args.typing, seed=args.seed, retokenize=recode)
        load = AlignedModel.from_source if args.init.is_dir() else AlignedModel.from_checkpoint
        model = load(args.init, tok)
        if args.spelling_width:
            model.add_spelling(args.spelling_width)
        if args.spelling_only and model.spelling is None:
            parser.error("Select a checkpoint with a spelling adapter or add one with --spelling-width")
        if args.response_width:
            model.add_response(args.response_width)
        if args.response_only and model.response is None:
            parser.error("Select a checkpoint with response channels or add them with --response-width")
        if (model.encoder is None) != (speech is None):
            raise ValueError("Supply speech data for a speech initialization, and omit it for a text initialization.")
        train(model, args, speech, typing)
    finally:
        if speech:
            speech.close()


if __name__ == "__main__":
    main()
