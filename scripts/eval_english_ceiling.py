#!/usr/bin/env python3
"""Measure a replacement English recognizer with language decisions fixed before scoring.

Usage: PYTHONPATH=src python scripts/eval_english_ceiling.py --golden DIR --decisions DIR \
    --model DIR --out DIR [--batch 8]
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import torch

from eval_ctc_refinement import write_predictions
from songyan_omni.golden import load_clips, score


@torch.inference_mode()
def recognize(root, clips, batch):
    from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

    processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(
        root, local_files_only=True, dtype=torch.float32, use_kernels=False).cuda().eval()
    print("Parameters", sum(v.numel() for v in model.parameters()), flush=True)
    decoded = {}
    for start in range(0, len(clips), batch):
        chunk = clips[start:start+batch]
        inputs = processor([c.load() for c in chunk], sampling_rate=16000,
                           padding=True, return_attention_mask=True, return_tensors="pt").to("cuda")
        cap = max(10, int(inputs.attention_mask.sum(-1).max().item()*6.5/16000))
        ids = model.generate(**inputs, max_length=cap, do_sample=False)
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        for c, hyp in zip(chunk, texts, strict=True):
            decoded[c.split, c.uid] = hyp.strip()
        if start % (8*batch) == 0:
            print(len(decoded), "of", len(clips), "tokens", ids.shape[1], "cap", cap, flush=True)
    return decoded


@torch.no_grad()
def round_weights(net, bits):
    """Measure sensitivity to the current mobile matrix formats. Activations stay BF16."""
    matrix_values = 0
    size = 0
    for weight in net.parameters():
        if weight.ndim != 2 or weight.size(1)%32 or bits == 16:
            size += weight.numel()*2
            continue
        matrix_values += weight.numel()
        limit, width, tiny = (7, 32, 1e-6) if bits==4 else (127, weight.size(1), 1e-8)
        values = weight.float().reshape(-1,width)
        peak = values.abs().amax(dim=-1,keepdim=True)
        scale = torch.where(peak>tiny, peak/limit, 1.)
        quant = torch.round(values/scale).clamp(-limit,limit)
        if bits==4:
            scale = scale.half().float()
        weight.copy_((quant*scale).view_as(weight))
        size += weight.numel()*bits//8+scale.numel()*(2 if bits==4 else 4)
    return matrix_values, size


@torch.inference_mode()
def alternate(args, clips):
    if args.canary:
        from compare_english_acoustics import CanaryEnglish
        transcribe = CanaryEnglish(args.model, args.canary)
    else:
        if args.compact or args.plan:
            from train_compact_conformer import compress, recovered
            from train_speech_bridge import TranscriptionGuide
            torch.set_float32_matmul_precision("high")
            guide = TranscriptionGuide(args.model)
            if args.plan:
                plan = json.loads(args.plan.read_text())
                guide.net.model.encoder = compress(guide, plan, args.books, args.width)
            else:
                guide.net.model.encoder = recovered(guide, args.compact, args.books)
            net = guide.net
        else:
            from transformers import AutoModelForSpeechSeq2Seq
            net = AutoModelForSpeechSeq2Seq.from_pretrained(
                args.model, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16).cuda().eval()
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        if args.whole:
            processor.feature_extractor.overlap_chunk_second = 0.
        if net.config.model_type != 'cohere_asr_v2':
            raise ValueError("Expected the Cohere Transcribe 2 speech model")
        if args.distilled:
            from train_english_distillation import restore_branch
            restore_branch(net.model,args.distilled)
        count, size = round_weights(net, args.bits)
        print("Branch precision", args.bits, "parameters",sum(p.numel() for p in net.parameters()),
              "rounded",count,"estimated bytes",size,flush=True)

        def transcribe(waves):
            batch = processor.apply_transcription_request(waves,language="en").to(net.device,dtype=net.dtype)
            ids = net.generate(**batch, do_sample=False, num_beams=1)
            return processor.decode(ids, skip_special_tokens=True, audio_chunk_index=batch.audio_chunk_index)

    decoded = {}
    for i in range(0,len(clips),args.batch):
        chunk = clips[i:i+args.batch]
        paths = transcribe([c.load() for c in chunk])
        for clip, text in zip(chunk,paths,strict=True):
            decoded[clip.split,clip.uid] = text.strip()
        if not i or i%(args.batch*8)==0:
            print("Branch progress",len(decoded),len(clips),flush=True)
    return decoded


def run(args):
    clips = load_clips(args.golden)
    with (args.decisions/"predictions.jsonl").open() as f:
        frozen = {(r["split"], r["id"]): r for r in map(json.loads, f)}
    selected = {(c.split, c.uid) for c in clips if frozen[c.split, c.uid]["english"]}
    # Extra English clips are scored in isolation, never routed by split or transcript.
    english = [c for c in clips if c.split in ("ascend_en", "contextasr_en")]
    to_measure = selected | {(c.split, c.uid) for c in english}
    start = monotonic()
    required = [c for c in clips if (c.split,c.uid) in to_measure]
    if args.cohere or args.canary:
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.18)
        decoded = alternate(args, sorted(required,key=lambda c:-c.seconds))
    else:
        decoded = recognize(args.model, required, args.batch)
    elapsed = monotonic()-start
    direct = score(english, [decoded[c.split, c.uid] for c in english])
    text = [decoded[c.split, c.uid] if (c.split, c.uid) in selected else frozen[c.split, c.uid]["hyp"]
            for c in clips]
    stats = [dict(english=(c.split, c.uid) in selected) for c in clips]
    write_predictions(args.out, clips, text, stats, elapsed)
    report = json.loads((args.out/"metrics.json").read_text())
    # The base pass was cached, so a full-pipeline RTF cannot be inferred.
    del report["rtf"], report["seconds"]
    report.update(expert_seconds=elapsed, measured_clips=len(decoded), routed_clips=len(selected),
                  independent_english=direct)
    (args.out/"metrics.json").write_text(json.dumps(report, indent=2))
    print("Branch frozen", args.out.name, round(report["clean7_mer_pct"],4),
          {s:round(row.get("mer_pct",row.get("nonempty")),4) for s,row in report["splits"].items()},flush=True)
    print("Direct", {sp: round(d["mer_pct"], 3) for sp, d in direct["splits"].items()}, "routed", len(selected))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("golden", "decisions", "model", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--cohere",action="store_true")
    model.add_argument("--canary",type=Path,help="Parakeet feature configuration for Canary 180M")
    parser.add_argument("--whole", action="store_true", help="Use the full 35-second encoder window for complete clips")
    parser.add_argument("--bits",type=int,choices=(4,8,16),default=16)
    compact = parser.add_mutually_exclusive_group()
    compact.add_argument("--compact", type=Path, help="Fold a reduced acoustic checkpoint before scoring")
    compact.add_argument("--distilled", type=Path, help="Fold the paired English speech updates")
    compact.add_argument("--plan", type=Path, help="Apply calibrated channel selection without any supervised update")
    parser.add_argument("--width", type=int, help="Hidden feed-forward width for --plan")
    parser.add_argument("--books", type=Path, help="Isolated training source for channel selection")
    opts = parser.parse_args()
    if opts.distilled and not opts.cohere:
        parser.error("Use --cohere for the English vocabulary transfer")
    if opts.whole and not opts.cohere:
        parser.error("The 35-second window requires --cohere")
    if bool(opts.plan) != bool(opts.width):
        parser.error("Use --plan and --width together")
    if (opts.compact or opts.plan or opts.books) and not (opts.cohere and (opts.compact or opts.plan) and opts.books):
        parser.error("A compact encoder needs --cohere, --books and a plan or checkpoint")
    if not opts.cohere and opts.bits!=16:
        parser.error("Matrix rounding is implemented for the Cohere branch only")
    run(opts)
