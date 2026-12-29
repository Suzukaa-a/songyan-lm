#!/usr/bin/env python3
"""Evaluate full recordings without language or reference hints.

Usage: PYTHONPATH=src python scripts/eval_unified_asr.py --model FireRedTeam/FireRedASR2-AED --golden DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from songyan_omni.golden import load_clips, score
from songyan_omni.utterance import transcribe_batch


def transplant_encoder(asr, checkpoint):
    """Evaluate the fine-tuned tower through the original pretrained projection and decoder."""
    from songyan_asr.qwen3_bridge import build_key_mapping
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if state["spec"]["indices"] != list(range(18)):
        raise ValueError("Compare the full 18-layer encoder before and after training")
    weights = state["model"]
    tower = asr.model.thinker.audio_tower
    params = tower.state_dict()
    for source, key in build_key_mapping(18, 0).items():
        if key.startswith("encoder.") and not key.startswith(("encoder.proj1.", "encoder.proj2.")):
            params[source.removeprefix("thinker.audio_tower.")] = weights[key]
    tower.load_state_dict(params, strict=True)
    print("Evaluating source decoder with encoder from", checkpoint, "step", state["step"])


def mask_source_rows(asr, ids_path):
    """Measure output-vocabulary loss with all original acoustic and text layers intact."""
    ids = json.loads(ids_path.read_text())
    head = asr.model.thinker.lm_head
    forbidden = torch.ones(head.weight.shape[0], dtype=torch.bool, device=head.weight.device)
    forbidden[ids] = False

    def restrict(module, inputs, output):
        return output.masked_fill_(forbidden, float("-inf"))

    head.register_forward_hook(restrict)
    print("Active source rows", len(ids))


def dolphin_model(root, method, beam):
    from dolphin.transcribe import _filter_nonspecial_tokens, extract_feats, init_tokenizer, load_model

    checkpoint, = root.glob("*.cn.pt")
    model = load_model(checkpoint.stem, model_dir=root, device="cuda")
    tokenizer = init_tokenizer(model.model_configs)
    print("Dolphin", checkpoint.stem, method, sum(p.numel() for p in model.parameters()),
          {k: sum(p.numel() for p in v.parameters()) for k,v in model.named_children()}, flush=True)

    def run(waves, contexts):
        batch = extract_feats([torch.as_tensor(w)[None, :] for w in waves], model.model_configs)
        infos = dict(tokenizer=tokenizer, langs=None, regions=None, need_timestamp=False, word_timestamp=False)
        rows = model.decode(methods=[method], speech=batch["feats"].cuda(),
                            speech_lengths=batch["feats_lengths"].cuda(), beam_size=beam, infos=infos)[method]
        return [tokenizer.detokenize(_filter_nonspecial_tokens(r.tokens, tokenizer))[0] for r in rows]

    return run


def external_model(model: str, batch: int, beam: int, encoder_from=None, source_rows=None):
    config_file = Path(model) / "config.json"
    if config_file.exists():
        kind = json.loads(config_file.read_text()).get("model_type")
        if kind == "qwen3_asr":
            return official_reference(model, batch, encoder_from, source_rows)
        if kind not in ("fun_asr_nano", "cohere_asr_v2"):
            raise ValueError(f"Unsupported speech reference: {kind}")
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        engine = AutoModelForSpeechSeq2Seq.from_pretrained(
            model, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
        print("Reference", kind, sum(p.numel() for p in engine.parameters()), flush=True)

        def native(waves, contexts):
            if any(contexts):
                raise ValueError("Use unprompted recordings for the native control")
            if kind == "cohere_asr_v2":
                batch = processor.apply_transcription_request(waves, language=None)
                inputs = batch.to(engine.device, dtype=engine.dtype)
                ids = engine.generate(**inputs, do_sample=False, num_beams=beam)
                return processor.decode(ids, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
            inputs = processor.apply_transcription_request(
                audio=waves, language=None,
                processor_kwargs={"return_tensors": "pt", "text_kwargs": {"padding": True},
                                  "audio_kwargs": {"sampling_rate": 16000}})
            inputs = inputs.to(engine.device, dtype=engine.dtype)
            ids = engine.generate(**inputs, do_sample=False, max_new_tokens=512, num_beams=beam)
            return processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

        return native
    if model == "zai-org/GLM-ASR-Nano-2512":
        from transformers import GlmAsrForConditionalGeneration, AutoProcessor

        processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        processor.tokenizer.padding_side = "left"
        engine = GlmAsrForConditionalGeneration.from_pretrained(
            model, dtype=torch.bfloat16, local_files_only=True).cuda().eval()

        def glm(waves, contexts):
            inputs = processor.apply_transcription_request(waves)
            inputs = inputs.to(engine.device, dtype=engine.dtype)
            ids = engine.generate(**inputs, do_sample=False, max_new_tokens=512, num_beams=beam)
            return processor.batch_decode(ids[:, inputs.input_ids.size(1):], skip_special_tokens=True)

        return glm
    if model.startswith("FireRedTeam/"):
        from clean_and_distill_phase1 import _build_firered_transcribe_fn
        run = _build_firered_transcribe_fn(model, batch, beam_size=beam)
        return lambda waves, contexts: run(waves)
    return official_reference(model, batch, encoder_from, source_rows)


def official_reference(model, batch, encoder_from=None, source_rows=None):
    from qwen_asr import Qwen3ASRModel

    asr = Qwen3ASRModel.from_pretrained(
        model, dtype=torch.bfloat16, device_map="cuda:0",
        max_inference_batch_size=batch, max_new_tokens=512,
    )

    if encoder_from:
        transplant_encoder(asr, encoder_from)
    if source_rows:
        mask_source_rows(asr, source_rows)

    def run(waves, contexts):
        res = asr.transcribe(audio=[(w, 16000) for w in waves], language=None, context=contexts)
        return [s.text for s in res]

    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    ctc = parser.add_mutually_exclusive_group()
    ctc.add_argument("--sensevoice", action="store_true", help="Evaluate a local SenseVoiceSmall checkpoint")
    ctc.add_argument("--aed-ctc", action="store_true", help="Read only the original FireRedASR2-AED CTC head")
    ctc.add_argument("--dolphin", choices=("attention", "attention_rescoring"), help="Use a local Dolphin-CN-Dialect reference")
    parser.add_argument("--native-control", action="store_true", help="Use all native text pieces with the aligned decoder")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--golden", type=Path)
    source.add_argument("--switch-panel", type=Path, help="Extra mixed-language recordings, scored separately")
    source.add_argument("--speech", type=Path, help="Use held-out recordings and held-out concatenations")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--per-split", type=int, default=0)
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--audio", type=Path, help="Optional audio weights for a split keyboard checkpoint")
    parser.add_argument("--mobile", action="store_true")
    parser.add_argument("--neutral-language", action="store_true", help="Remove learned per-language router adjustments for a matched control")
    parser.add_argument("--audio-routing", choices=["learned", "uniform", "swap", "off"], default="learned",
                        help="Compare learned acoustic weights to equal, Mandarin-English swapped, or shared only")
    parser.add_argument("--source-rows", type=Path, help="Constrain the original ASR decoder to these vocabulary rows")
    parser.add_argument("--encoder-from", type=Path, help="Swap only the acoustic encoder for a matched ablation")
    parser.add_argument("--cache", action="store_true", help="Capture the mobile greedy decoder on CUDA")
    parser.add_argument("--guard", action="store_true", help="Constrain repetitions and token rate during ASR")
    parser.add_argument("--max-new", type=int, default=512)
    parser.add_argument("--segment", type=float, default=0., help="Aim for this many seconds between pauses")
    args = parser.parse_args()
    if args.neutral_language and not (args.mobile and args.tokenizer):
        parser.error("Neutral routing requires a mobile model with language adjustments")
    if args.audio_routing != "learned" and not (args.mobile and args.tokenizer):
        parser.error("Choose a mobile checkpoint with acoustic language experts")
    if args.source_rows and (args.tokenizer or args.model != "Qwen/Qwen3-ASR-0.6B"):
        parser.error("Select the original 0.6B ASR decoder for the vocabulary control")
    if args.encoder_from and not (args.mobile or args.model == "Qwen/Qwen3-ASR-0.6B"):
        parser.error("Use the 18-layer Songyan or matched 0.6B ASR baseline for encoder ablation")
    if args.guard and not args.cache:
        parser.error("Select --cache to constrain acoustic decoding")
    if args.cache and (not args.mobile or args.beam != 1 or not args.tokenizer):
        parser.error("The fixed cache needs a mobile model and greedy decoding")
    if (args.sensevoice or args.aed_ctc) and (args.tokenizer or args.context or args.beam != 1):
        parser.error("Select an unprompted greedy run for a CTC model")
    if args.context and args.model.startswith(("FireRedTeam/", "zai-org/")):
        parser.error("The selected evaluation backend has no hotword prompt.")
    if args.beam != 1 and args.model.startswith("Qwen/"):
        parser.error("The Qwen backend uses its default decoder.")
    if args.switch_panel:
        from songyan_omni.golden import load_switch_panel
        if args.per_split or args.context:
            parser.error("Use the full switch panel without hints")
        clips = load_switch_panel(args.switch_panel)
    elif args.speech:
        from songyan_omni.utterance import development_clips
        if args.per_split or args.context:
            parser.error("The speech validation set uses full groups without hints")
        clips = development_clips(args.speech)
    else:
        clips = load_clips(args.golden, context=args.context, per_split=args.per_split)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dolphin:
        if args.context or args.tokenizer:
            parser.error("Use unprompted audio with the native Dolphin vocabulary")
        run = dolphin_model(Path(args.model), args.dolphin, args.beam)
    elif args.sensevoice:
        from songyan_omni.acoustic_ctc import AcousticCTC
        run = AcousticCTC(args.model, torch.device("cuda")).transcribe
    elif args.aed_ctc:
        from songyan_omni.cross_tokenizer import FireRedAcoustics
        run = FireRedAcoustics(args.model, torch.device("cuda")).transcribe_ctc
    elif args.tokenizer:
        from songyan_omni.aligned import AlignedModel, NativeTranscriptControl
        from songyan_omni.tokenizer import SongyanUnifiedTokenizer
        from songyan_omni.train_utils import MelExtractor
        if args.beam != 1 and not args.mobile:
            parser.error("Select a mobile checkpoint for local beam search")
        tok = (NativeTranscriptControl(args.tokenizer) if args.native_control
               else SongyanUnifiedTokenizer.load(args.tokenizer))
        checkpoint = Path(args.model)
        load = AlignedModel.from_source if checkpoint.is_dir() else AlignedModel.from_checkpoint
        if args.mobile:
            from songyan_omni.mobile import MobileModel
            load = MobileModel.from_checkpoint
        model = load(checkpoint, tok, args.audio) if args.audio else load(checkpoint, tok)
        if args.neutral_language:
            if not model.net.cfg.language_layers:
                parser.error("The selected checkpoint has no language gates")
            for layer in model.net.layers:
                layer.moe.language_gate = None
        if args.audio_routing != "learned":
            front = model.net.audio_frontend
            if front is None or front.experts is None:
                parser.error("The selected checkpoint has no acoustic language experts")
            if args.audio_routing == "off":
                front.experts = None
            else:
                # Intervene on the weights without changing any expert projections.
                with torch.no_grad():
                    w = front.experts.language.weight
                    if args.audio_routing == "uniform":
                        w.zero_()
                    else:
                        w.copy_(w[[1, 0, 2]])
        if args.encoder_from:
            from songyan_omni.mobile import acoustic_tower
            model.encoder = acoustic_tower(model.spec["indices"], args.encoder_from)
        model.to(device="cuda", dtype=torch.bfloat16).eval()
        mel = MelExtractor(torch.device("cuda"))
        if args.cache:
            from songyan_omni.greedy import CachedGreedy
            decoder = CachedGreedy(model, args.batch, args.max_new, max_prompt=1024 if args.context else 8,
                                   guard=args.guard)

        def run(waves, contexts):
            if args.beam > 1 or args.cache:
                from songyan_omni.beam import beam_search
                from songyan_omni.mobile import speech_prompt
                memory, _, _ = model.from_audio(waves, mel)
                prompts = [speech_prompt(tok, ctx) for ctx in contexts]
                if args.cache:
                    from songyan_omni.speech_decode import speech_limits
                    return decoder.generate(prompts, memory, limits=speech_limits(waves) if args.guard else None)
                groups = beam_search(model, prompts, memory=memory, beam=args.beam, max_new=args.max_new)
                return [g[0][0] for g in groups]
            return model.transcribe(waves, contexts, mel, max_new=args.max_new)
    else:
        run = external_model(args.model, args.batch, args.beam, args.encoder_from, args.source_rows)
    start = time.monotonic()
    hyps = []
    with (args.out / "predictions.jsonl").open("w") as f, torch.inference_mode():
        for offset in range(0, len(clips), args.batch):
            rows = clips[offset:offset + args.batch]
            texts = transcribe_batch(run, [c.load() for c in rows], [c.context for c in rows], args.segment)
            for c, text in zip(rows, texts, strict=True):
                f.write(json.dumps(dict(split=c.split, id=c.uid, hyp=text), ensure_ascii=False) + "\n")
                hyps.append(text)
            f.flush()
            print(f"{len(hyps)}/{len(clips)} {time.monotonic() - start:.1f}s", flush=True)
    elapsed = time.monotonic() - start
    result = score(clips, hyps)
    result.update(model=args.model, beam=args.beam, seconds=elapsed, context=args.context, segment=args.segment, cache=args.cache, guard=args.guard,
                  rtf=elapsed / sum(c.seconds for c in clips), per_split=args.per_split)
    if args.dolphin:
        result["dolphin"] = args.dolphin
    if args.neutral_language:
        result["neutral_language"] = True
    if args.audio_routing != "learned":
        result["audio_routing"] = args.audio_routing
    if args.switch_panel:
        from analyze_unified_csw import errors, summarize
        from songyan_omni.data_utils import tokenize_for_mer
        for split, entry in result["splits"].items():
            items = [errors(tokenize_for_mer(c.text), tokenize_for_mer(h))
                     for c, h in zip(clips, hyps, strict=True) if c.split == split]
            entry["switches"] = summarize(items)
    if args.source_rows:
        result["source_rows"] = str(args.source_rows)
    if args.encoder_from:
        result["encoder_from"] = str(args.encoder_from)
    out = json.dumps(result, indent=2, ensure_ascii=False)
    (args.out / "metrics.json").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
