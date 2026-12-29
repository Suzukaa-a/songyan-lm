#!/usr/bin/env python3
"""Test how much English information a fixed multilingual trunk retains for an independent decoder.

Usage: python scripts/train_speech_bridge.py --pool pool --speech spokenR4 --acoustic sense_small \
    --teacher experts/cohere2nano --out bridge --steps 1000 --save-every 500
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from train_deliberation import load_models
from train_long_speech import heldout
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.speech_bridge import (
    SpeechBridge, attention_readout, feedback_loss, frame_transfer, generated_positions, readout_alignment,
)
from songyan_omni.unified_batches import SpeechStream
from songyan_omni.unified_moe import compute_ratio_gated_distill_loss

REVISION = "d99838e261282b5198596c33d7a106ca66230ff0"


class TranscriptionGuide:
    def __init__(self, root):
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
        self.processor = AutoProcessor.from_pretrained(root,local_files_only=True)
        # The feature extractor reserves five seconds for finding a cut by default.
        # Paired clips already have exact boundaries and fit in the 35-second encoder window.
        self.processor.feature_extractor.overlap_chunk_second = 0.
        self.net = AutoModelForSpeechSeq2Seq.from_pretrained(
            root, local_files_only=True, dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
        if self.net.config.model_type != "cohere_asr_v2" or len(self.net.model.decoder.layers) != 4:
            raise ValueError("This probe uses the four-layer Cohere Transcribe 2 Nano ASR decoder.")
        self.language = "en"

    def output(self, features, mask):
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput
        return CohereAsrV2EncoderModelOutput(last_hidden_state=features.to(torch.bfloat16), attention_mask=mask)

    @torch.no_grad()
    def inputs(self, waves, texts=None):
        p = self.processor
        if max(map(len, waves)) > 35*16000:
            raise ValueError("Use complete paired clips of at most 35 seconds.")
        if texts is None:
            data = p.apply_transcription_request(waves, language=self.language)
        else:
            prompts = p.apply_transcription_request(waves, language=self.language, tokenize=False)
            lines = [x + text.strip() + "<|endoftext|>" for x,text in zip(prompts,texts,strict=True)]
            data = p(audio=waves, text=lines, output_labels=True, padding=True)
        return data.to("cuda", dtype=torch.bfloat16)

    def read(self, enc, batch):
        return self.net(encoder_outputs=enc,decoder_input_ids=batch.decoder_input_ids,use_cache=False).logits

    @torch.no_grad()
    def decode(self, enc, batch):
        ids = self.net.generate(encoder_outputs=enc, decoder_input_ids=batch.decoder_input_ids,
                                attention_mask=batch.attention_mask, max_length=256)
        return self.processor.decode(ids, skip_special_tokens=True, audio_chunk_index=batch.audio_chunk_index)

    @torch.no_grad()
    def reference(self, batch, retain):
        encoder = self.net.model.encoder
        if not retain:
            return encoder(batch.input_features, attention_mask=batch.attention_mask), None
        cut = []
        with encoder.layers[-retain].register_forward_pre_hook(lambda _, xs: cut.append(xs[0])):
            target = encoder(batch.input_features, attention_mask=batch.attention_mask)
        return target, cut[0]

    def complete(self, hidden, mask, retain):
        """Resume inside the frozen encoder at the original frame rate and positions."""
        from transformers.masking_utils import create_bidirectional_mask

        encoder = self.net.model.encoder
        hidden = hidden.to(torch.bfloat16)
        positions = torch.arange(hidden.size(1), device=hidden.device)[None]
        rotation = encoder.rotary_emb(hidden, positions)
        attention = create_bidirectional_mask(config=encoder.config, inputs_embeds=hidden,
                                              attention_mask=mask)
        for layer in encoder.layers[-retain:]:
            hidden = layer(hidden, attention_mask=attention, conv_mask=mask[:, None, None, :],
                           position_embeddings=rotation)
        return encoder.out_norm(hidden)

    def mel_mask(self, batch):
        # Centered STFT can append a masked mel frame at the right edge.
        width = (batch.input_features.shape[1]+7)//8
        return self.net.model.encoder._get_output_attention_mask(batch.attention_mask, target_length=width)


@torch.no_grad()
def encode(draft, waves):
    end, _, lengths, _ = draft.speech.encode(waves)
    return [*(draft.taps.states[k] for k in (16,32,50)), end], lengths


def projection(bridge, guide, states, lengths, mask, intermediate=None):
    x = bridge(states, lengths, mask)
    if not bridge.retain:
        return x, x.new_zeros(())
    match = bridge.match_channels(x, intermediate, mask) if intermediate is not None else None
    return guide.complete(bridge.restore_channels(x, mask), mask, bridge.retain), match


def feedback(bridge, guide, draft, waves, *, attention_weight):
    """Train on actual greedy prefixes. A wrong guess is never used as a reference label."""
    with torch.no_grad():
        states, lengths = encode(draft, waves)
        inputs = guide.inputs(waves)
        source, intermediate = guide.reference(inputs, bridge.retain)
        mask = source.attention_mask.bool()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction, match = projection(bridge, guide, states, lengths, mask, intermediate)
        projected = guide.output(prediction, mask)
    with torch.no_grad():
        ids = guide.net.generate(encoder_outputs=projected, decoder_input_ids=inputs.decoder_input_ids,
                                 attention_mask=inputs.attention_mask, max_length=256)
        pos = generated_positions(ids, inputs.decoder_input_ids.size(1), guide.net.generation_config.eos_token_id)
        history = SimpleNamespace(decoder_input_ids=ids[:, :-1].contiguous())
        reference, target = attention_readout(guide, source, history)
        teacher = reference[pos]
        del reference
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw, trace = attention_readout(guide, projected, history)
        student = raw[pos]
        del raw
    distill = feedback_loss(student, teacher)
    divergence, context, seconds = readout_alignment(target, trace, mask, pos)
    frames = frame_transfer(prediction, source.last_hidden_state, mask)
    align = frames + match + attention_weight * (divergence + context)
    with torch.no_grad():
        wrong = student.argmax(-1).ne(teacher.argmax(-1)).float().mean()
        count = pos.sum(-1).float().mean()
    return align, distill, dict(align=frames, free_kl=distill, disagree=wrong, tokens=count,
                                 focus=divergence, context=context, seconds=seconds)


def losses(bridge, guide, draft, waves, texts, use_decoder, *, attention_weight=0.):
    with torch.no_grad():
        states, lengths = encode(draft, waves)
        data = guide.inputs(waves, texts)
        target, intermediate = guide.reference(data, bridge.retain)
        mask = target.attention_mask.bool()
        labels = data.labels
        valid = labels.ne(-100)
        if attention_weight:
            teacher, expected = attention_readout(guide,target,data)
            teacher = teacher[valid]
        elif use_decoder:
            teacher = guide.read(target, data)[valid]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        pred, match = projection(bridge, guide, states, lengths, mask, intermediate)
        align = frame_transfer(pred, target.last_hidden_state, mask) + match
        if use_decoder:
            projected = guide.output(pred, mask)
            if attention_weight:
                student, actual = attention_readout(guide, projected, data)
                student = student[valid]
            else:
                student = guide.read(projected, data)[valid]
            blend, truth, kl, trust = compute_ratio_gated_distill_loss(
                student, teacher, labels[valid], temperature=1.4, kl_max_weight=.65)
            reference = F.cross_entropy(teacher.float(), labels[valid])
        else:
            blend = truth = kl = trust = reference = align.new_zeros(())
    values = dict(align=align, ce=truth, reference=reference, kl=kl, trust=trust)
    if bridge.retain:
        values["intermediate"] = match
    if attention_weight:
        divergence, context, seconds = readout_alignment(expected, actual, mask, valid)
        values.update(focus=divergence, context=context, seconds=seconds)
        align = align + attention_weight * (divergence + context)
    return align, blend, values


@torch.no_grad()
def validate(bridge, draft, guide, samples, step, *, check=False):
    scores = defaultdict(list)
    bridge.eval()
    for i in range(0,len(samples),16):
        sub = samples[i:i+16]
        waves = [p[0] for p in sub]
        data = guide.inputs(waves)
        mask = guide.mel_mask(data)
        states, lengths = encode(draft, waves)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _ = projection(bridge, guide, states, lengths, mask)
        decoded = guide.decode(guide.output(pred, mask), data)
        if check:
            target = guide.net.model.encoder(data.input_features, attention_mask=data.attention_mask)
            torch.testing.assert_close(mask,target.attention_mask.bool())
            teacher = guide.decode(target,data)
            plain = draft.speech.decode(draft.speech.logits(states[-1]),lengths)
        for j,(text,(_,ref,lang,group))in enumerate(zip(decoded,sub,strict=True)):
            def score(hyp):
                return compute_normalized_mer(ref,hyp,lang=lang,yue_semantic_parity=False)
            scores[group].append(score(text))
            if check:
                scores[group+"_encoder"].append(score(plain[j]))
                scores[group+"_reference"].append(score(teacher[j]))
    print("Development",step,{k:(len(v),round(100*float(np.mean(v)),3))for k,v in scores.items()},flush=True)
    bridge.train()


def english_batch(stream):
    # The sampler groups similar durations. Some groups contain only long dialect recordings.
    while True:
        waves, texts, _, _ = stream.batch()
        selected = [i for i,records in enumerate(stream.current_records) if records and
                    all(r["lang"] == "en" and not r["is_csw"] for r in records)]
        if selected:
            return [waves[i] for i in selected], [texts[i] for i in selected]


def train(args, stream):
    draft = load_models(args.pool,args.acoustic)
    guide = TranscriptionGuide(args.teacher)
    bridge = SpeechBridge(args.width,args.layers).cuda()
    spec = dict(**bridge.spec, encoder_window_mode="full", encoder_lora_active=False,
                speech_text_ffn_dim=0, base_layers=70, reference="CohereLabs/cohere-transcribe-2.0-nano",
                revision=REVISION, input_depths=(16,32,50,70), trial="en", frame_only=args.frame_only)
    print("Architecture",spec,sum(p.numel()for p in bridge.parameters()),flush=True)
    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, betas=(.9,.97), weight_decay=.02, fused=True)
    initial = 0
    if args.resume:
        ck = torch.load(args.resume, weights_only=True, map_location="cpu")
        if (ck["spec"],ck["schedule"],ck["seed"],ck["batch"],ck["shares"]) != (
                spec,args.steps,args.seed,args.batch,args.shares):
            raise ValueError("Restore with the original model, data shares and schedule.")
        bridge.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        initial = ck["step"]
        for _ in range(initial):
            english_batch(stream)
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["gpu_rng"])
        print("Restored",initial,len(opt.state),flush=True)
    samples = [p for p in heldout(args.speech,args.dev_per_group)
               if p[3] in ("en","en_long","narrated_en") and len(p[0]) <= 35*16000]
    timer = monotonic()
    stats = Counter()
    for step in range(initial+1,args.steps+1):
        wave,text = english_batch(stream)
        opt.zero_grad(set_to_none=True)
        ratio = min(step/args.warmup,1.)*(.1+.9*math.cos(math.pi*.5*step/args.steps)**2)
        opt.param_groups[0]["lr"] = ratio*args.lr
        use_decoder = not args.frame_only and (args.preflight or step>args.frame_warmup)
        align,seq,values = losses(bridge,guide,draft,wave,text,use_decoder)
        weight = min(max(step-args.frame_warmup,0)/args.warmup,1.) if not args.preflight else 1.
        loss = align + args.weight*weight*seq
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.,error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        stats.update({k:float(v.detach())for k,v in values.items()})
        stats.update(steps=1,english=len(wave))
        if step in (1,16,args.steps) or step%100==0:
            data = {k:round(stats[k]/stats["steps"],4)for k in values}
            print(json.dumps(dict(step=step,elapsed=round(monotonic()-timer,1),
                  norm=round(float(norm),4),english=stats["english"],
                  peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2),**data)),flush=True)
            stats.clear()
        if step!=args.steps and step%args.save_every:
            continue
        n = sum(stream.counts.values())
        print("Actual shares",{k:round(100*v/n,2)for k,v in stream.counts.items()},flush=True)
        print("Actual sources",dict(stream.sources),flush=True)
        if not args.preflight:
            dest = args.out/f"step_{step:06}.pt"
            tmp = dest.with_suffix(".partial")
            torch.save(dict(step=step, spec=spec, model=bridge.state_dict(), optimizer=opt.state_dict(),
                            schedule=args.steps, seed=args.seed, batch=args.batch,shares=args.shares,
                            rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),tmp)
            tmp.replace(dest)
            print("Saved",dest,dest.stat().st_size,flush=True)
        if not args.preflight or not args.frame_only:
            validate(bridge,draft,guide,samples,step,check=args.preflight or step==args.steps)
    draft.close()


def run(opts):
    torch.manual_seed(opts.seed)
    torch.set_float32_matmul_precision("high")
    if not opts.resume:
        opts.out.mkdir(parents=True)
        (opts.out/"config.json").write_text(json.dumps(vars(opts),default=str,indent=2))
    elif opts.resume.resolve().parent != opts.out.resolve():
        raise ValueError("Restore in the original training directory.")
    stream = SpeechStream(opts.speech,opts.batch,seed=opts.seed,workers=6,silence=0.,hotwords=0.,
                          concat=.12,long_form=.24,limit_seconds=34.,speech_shares=opts.shares)
    try:
        train(opts,stream)
    finally:
        stream.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("pool","speech","acoustic","out","teacher"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--frame-only",action="store_true")
    p.add_argument("--resume",type=Path)
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--save-every",type=int,default=600)
    p.add_argument("--dev-per-group",type=int,default=200)
    p.add_argument("--seed",type=int,default=4751)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--layers",type=int,default=3)
    p.add_argument("--warmup",type=int,default=100)
    p.add_argument("--frame-warmup",type=int,default=120)
    p.add_argument("--lr",type=float,default=.0015)
    p.add_argument("--weight",type=float,default=.18)
    opts=p.parse_args()
    opts.shares=dict(cmn=5,csw=6,en=80,regional_cmn=4,yue=5)
    run(opts)
