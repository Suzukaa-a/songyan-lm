#!/usr/bin/env python3
"""Fit low-rank attention corrections on the actual calibrated Mandarin branch.

Usage: python scripts/train_mandarin_reader.py --reader readProjection --experiment lectureTransfer \
    --out accurateReader --batch 16 --preflight
"""
from argparse import ArgumentParser, Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
from time import monotonic

import torch
from torch.nn import functional as F

from calibrate_mandarin_reader import selected, speech_inputs
from speech_training_audio import (
    indexed_replies, packed_recordings, permitted, read, reference_audio, reference_recordings, spoken_turns,
)
from eval_mandarin_reader import network
from songyan_omni.attention_adaptation import AttentionAdapters
from songyan_omni.tokenizer import BYTE_OFFSET, EOS_ID
from songyan_omni.train_utils import MelExtractor, cosine_warmup_lr_scale
from songyan_omni.unified_batches import bucket
from train_bilingual_transfer import AudioBatches
from train_compact_conformer import snapshot
from train_switch_density import setup


def dataset(reader,experiment,conversation=False,*,extended=False,eligible=None):
    recipe = json.loads((reader/"recipe.json").read_text())
    paths = Namespace(**{k:Path(recipe[k]) for k in ("aishell","thchs","articles","rows")})
    rows = selected(paths)
    original = AudioBatches(setup(experiment))
    # Reuse the screened corpus labels, including reviewed captions. Never
    # turn the reader's own predictions into new supervision.
    for name,source in (("cmn","fsicoli/common_voice_22_0:zh-CN"),
                        ("regional_cmn","liugztat/Southwestern_Mandarin_Dialectal_Expressions_Speech")):
        rows[name] = [[(root,r)] for root,r in original.samples[name] if r["source"]==source
                      and permitted(r) and bucket(r)==name and r["duration"]<=32.]
    if extended:
        # Taiwan Mandarin provides many short readings. Use the original
        # conversational recordings as well, including their discourse markers.
        extra = {"fsicoli/common_voice_22_0:zh-TW":"taiwan", "TTS-AGI/emilia-yodas:ZH":"spoken"}
        for root,r in original.samples["cmn"]:
            if (r["source"] in extra and permitted(r) and bucket(r)=="cmn" and
                    r["duration"]<=32. and not re.search(r"[<>\[\]{}]",r["text"])):
                rows[extra[r["source"]]].append([(root,r)])
    if conversation:
        # Pull complete, uncut training turns from the same approved pools as
        # the first pass. Preserve genuine switches and the reviewed fillers.
        for key in ("wild","continuous","switch","course","dialogue"):
            rows[key] = [[(root,r)] for root,r in original.samples[key]
                         if permitted(r) and bucket(r) in ("cmn","csw") and 1.<=r["duration"]<=34.
                         and r.get("review") not in ("rejected","filtered_batch")
                         and not re.search(r"[<>\[\]{}]",r["text"])]
    groups,shares = Counter(),Counter()
    keep = []
    for key,items in rows.items():
        for clips in items:
            if not conversation and any(re.search("[A-Za-z]",r["text"]) for _,r in clips):
                continue
            if eligible is not None and any((r["source"],r["id"]) not in eligible for _,r in clips):
                continue
            length = sum(r["duration"] for _,r in clips)
            keep.append((length,clips))
            groups[key] += 1
            shares[bucket(clips[0][1])] += 1
    print("Reader targets",dict(shares),flush=True)
    print("Reader mixture",dict(groups),"examples",len(keep),"hours",round(sum(x for x,_ in keep)/3600,2),flush=True)
    return keep


def attention(net,rank):
    paths = [name for name,_ in net.named_modules() if name.startswith("decoder.layers.") and
             name.endswith((".self_attn.q_proj",".self_attn.v_proj"))]
    return AttentionAdapters(net,rank,False,paths=paths).cuda()


def restore(net,reader,path,*,encoder_bits=4,decoder_bits=4):
    s = torch.load(path,map_location="cpu",weights_only=True)
    from songyan_omni.mandarin import reader_precision
    if (s["spec"]["reader"]!=reader.name or s["spec"]["emissions"]!=net.spec["emission_units"]
            or s["spec"]["quantization"]!=reader_precision(encoder_bits,decoder_bits)):
        raise ValueError("Select the same calibrated projection used for training")
    adapter = attention(net,s["spec"]["rank"])
    weights = s["model"]
    if s["spec"].get("qat") in ("scales", "joint"):
        from songyan_omni.mobile_qat import restore_scales
        restore_scales(net, reader, weights, decoder=s["spec"]["qat"] == "joint")
        weights = {key:value for key,value in weights.items() if not key.startswith("scales.")}
    adapter.load_state_dict(weights)
    adapter.bfloat16().eval()
    return adapter


def epoch_batches(rows,seed,size,passes):
    rng = random.Random(seed)
    batches = []
    for _ in range(passes):
        rng.shuffle(rows)
        rows.sort(key=lambda t:round(t[0]))
        epoch = [rows[j:j+size] for j in range(0,len(rows),size)]
        rng.shuffle(epoch)
        batches.extend(epoch)
    return batches


def written_samples(root):
    with (root/"train.jsonl").open() as f:
        items = []
        for r in map(json.loads,f):
            if (r["source"] != "google/fleurs:cmn_hans_cn/train" or not permitted(r)
                    or not re.search("[0-9０-９]",r["text"])):
                raise ValueError("Expected isolated Mandarin training readings with written numbers")
            items.append(r)
    return items


def add_written_numbers(batches, root, seed, size):
    items = [(r["duration"],[(root,r)]) for r in written_samples(root)]
    if len(items) < size:
        raise ValueError("The number readings do not fill one batch")
    # Keep the other seven batches identical to the replay control. Group by
    # duration to avoid padding a long lecture to a batch of short sentences.
    rng = random.Random(seed+67)
    pending = []
    for i in range(7,len(batches),8):
        if not pending:
            filled = items + rng.sample(items,(-len(items)) % size)
            pending = epoch_batches(filled,rng.getrandbits(32),size,1)
        batches[i] = pending.pop()[:len(batches[i])]
    print("Written readings",len(items),"draws",sum(map(len,batches[7::8])),flush=True)


def adaptation_batches(rows, index, seed, size, steps, *, numbers=None, aligned_turns=None,
                       min_turn_units=4):
    # Draw the same original utterances at the same steps in both arms.
    # The control keeps all four batches, the treatment replaces every fourth.
    batches = epoch_batches(list(rows), seed, size, 1)[:steps]
    if len(batches) < steps:
        raise ValueError("The adaptation run exceeds one pass through the source recordings")
    if aligned_turns:
        from songyan_omni.mandarin import caption_units
        turns = [row for row in indexed_replies(rows,aligned_turns)
                 if min_turn_units <= len(caption_units(row[1][0][1]["text"])[0]) <= 16]
        # A short-turn batch replaces every second full-recording batch.
        # The other half has exactly the same context as in the control run.
        groups = epoch_batches(turns,seed+47,size,1)
        if len(groups) < steps//2:
            raise ValueError("Use at most one pass over the aligned turns")
        batches[1::2] = groups[:steps//2]
        print("Aligned turns",len(turns),"used",sum(map(len,batches[1::2])),flush=True)
    if index:
        from songyan_omni.mandarin import DISCOURSE_MARKERS as MARKERS
        replies = list(indexed_replies(rows, index))
        brief = [r for r in replies if len(r[1][0][1]["text"]) <= 2]
        marked = [r for r in replies if not MARKERS.isdisjoint(r[1][0][1]["text"])]
        print("Verified short turns", len(replies), "up to two characters", len(brief),
              "with discourse markers", len(marked), flush=True)
        rng = random.Random(seed+31)
        for k in range(3, steps, 4):
            group = (brief, marked, replies, replies)[k//4 % 4]
            batches[k] = rng.sample(group, size)
    if numbers:
        add_written_numbers(batches,numbers,seed,size)
    counts = Counter(bucket(clips[0][1]) for batch in batches for _, clips in batch)
    hours = sum(seconds for batch in batches for seconds, _ in batch)/3600.
    print("Adaptation", dict(counts), "hours", round(hours, 2), flush=True)
    return batches


def reader_slices(tok, texts, microbatch):
    """Keep token-normalized CE and utterance-normalized risk on the full batch."""
    size = len(texts)
    if not microbatch or size <= microbatch:
        yield slice(None), 1., 1.
        return
    # Transcript tokens and the stop symbol are scored. Every alternative for
    # one utterance must remain in the same forward pass as its reference.
    lengths = [len(tok.encode(text)) + 1 for text in texts]
    total = sum(lengths)
    for start in range(0, size, microbatch):
        part = slice(start, start + microbatch)
        yield part, sum(lengths[part]) / total, len(lengths[part]) / size


def train(args):
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.manual_seed(args.seed)
    net = network(args.reader,encoder_bits=args.encoder_bits,decoder_bits=args.decoder_bits)
    if args.subword_targets:
        net.tok.use_subword_targets()
    mel = MelExtractor(torch.device("cuda"))
    from select_training_speech import selected_ids
    eligible = selected_ids(args.eligible) if args.eligible else None
    if args.packed:
        selected_shards = json.loads(args.packed.read_text())
        data = packed_recordings(args.packed.parent, selected_shards, eligible)
        if args.references_only:
            data = reference_recordings(data)
        elif args.spoken_only:
            data = spoken_turns(data, args.spoken_only)
    else:
        data = dataset(args.reader,args.experiment,args.conversation,extended=args.extended,eligible=eligible)
    choices = None
    if args.edit_choices:
        from songyan_omni.sequence_risk import ReaderChoices, sequence_objectives
        choices = ReaderChoices(args.edit_choices, args.reader, selected_shards)
        required = {(r["source"], r.get("choice_id", r["id"])) for _, clips in data for _, r in clips
                    if args.spoken_only or reference_audio(r)}
        if not args.preflight and required != choices.groups.keys():
            raise ValueError("Complete candidate collection on this training split before fitting the reader")
        print("Read-speech targets", len(choices.groups), "of", len(required), flush=True)
    if args.steps:
        batches = adaptation_batches(data,args.replies,args.seed,args.batch,args.steps,numbers=args.numbers,
                                     aligned_turns=args.aligned_turns,min_turn_units=args.min_turn_units)
    else:
        batches = epoch_batches(data,args.seed,args.batch,args.passes)
    from songyan_omni.mandarin import reader_precision
    spec = dict(reader=args.reader.name,rank=args.rank,encoder_window_mode="noncausal_104",
                encoder_lora_active=False,speech_text_ffn_dim=0,emissions=net.spec["emission_units"],
                decoder_layers=len(net.decoder.layers),quantization=reader_precision(args.encoder_bits,args.decoder_bits))
    if args.conversation:
        spec["conversation"] = True
    if args.eligible:
        spec.update(eligible=args.eligible.name,extended=args.extended)
    if args.qat:
        from songyan_omni.mobile_qat import prepare_activations
        prepare_activations(net)
        spec['qat'] = args.qat
    scale_training = args.qat in ("scales", "joint")
    if scale_training:
        from songyan_omni.mobile_qat import train_group_scales
        scales = train_group_scales(net, args.reader, decoder=args.qat == "joint")
    # Install LoRA after replacing the matrices. Otherwise the attention
    # hooks would stay on modules that no longer participate in the forward.
    adapter = attention(net,args.rank)
    if args.keep_decoder:
        adapter.requires_grad_(False)
    groups = [dict(params=list(adapter.parameters()))]
    if scale_training:
        adapter.scales = scales.requires_grad_(True)
        for part in ("encoder_", "decoder_"):
            selected = [t for k, t in scales.items() if k.startswith(part)]
            if selected:
                groups.append(dict(params=selected, weight_decay=0.))
                print("Learned group scales", part, sum(t.numel() for t in selected), flush=True)
    if args.initial:
        if not args.resume:
            state = torch.load(args.initial,weights_only=True,map_location="cpu")
            # A new schedule can move a reader trained on the original corpus
            # to the screened subset. Optimizer resume still checks the full spec.
            parent = state["spec"]
            target = spec.copy()
            if args.eligible and "eligible" not in parent:
                target.pop("eligible")
                target.pop("extended")
            if parent != target:
                raise ValueError("Use the same quantization, speech inventory and reader architecture")
            adapter.load_state_dict(state["model"])
            print("Starting weights", args.initial, state["step"], state["spec"], flush=True)
            del state
        spec.update(initial=str(args.initial), replies=str(args.replies) if args.replies else None)
        if args.numbers:
            spec["numbers"] = str(args.numbers)
    optimizer = torch.optim.AdamW(groups,lr=args.lr,betas=(.9,.98),weight_decay=.01,fused=True)
    schedule = dict(steps=len(batches),lr=args.lr,passes=args.passes,warmup=100)
    if args.packed:
        schedule["packed"] = selected_shards
    if args.references_only:
        schedule["references_only"] = True
    if args.spoken_only:
        schedule["spoken_only"] = str(args.spoken_only)
    if args.aligned_turns:
        schedule.update(aligned_turns=str(args.aligned_turns), min_turn_units=args.min_turn_units)
    if args.subword_targets:
        schedule["subword_targets"] = True
    if choices:
        schedule.update(edit_choices=str(args.edit_choices), edit_weight=args.edit_weight)
        if args.optional_stops:
            schedule["optional_stops"] = True
        if args.conditional:
            schedule["conditional"] = True
    channel = None
    if args.acoustic_bank:
        from songyan_omni.acoustic_channel import MobileChannel
        channel = MobileChannel.load(args.acoustic_bank, "train")
        print("Acoustic channel", {k:len(v) for k,v in vars(channel).items()}, flush=True)
        schedule["acoustic_bank"] = str(args.acoustic_bank)
    if args.keep_decoder:
        schedule["keep_decoder"] = True
    def combine(group, step):
        # Preserve the short-answer distribution and the complete source
        # order. Half of the eligible batches become multi-turn audio.
        return args.join_turns and step % 2 == 0 and 2. <= group[0][0] <= 15.
    if args.join_turns:
        schedule["join_turns"] = True
        print("Joined batches", sum(combine(g, i) for i,g in enumerate(batches, 1)),
              "of", len(batches), flush=True)
    teacher = None
    if args.speech_aed:
        from songyan_omni.cross_tokenizer import FireRedTeacher
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            teacher = FireRedTeacher(args.speech_aed, net.tok, torch.device("cuda"),
                                     text_end=len(net.text_rows))
        schedule.update(speech_aed=str(args.speech_aed), teacher_weight=args.teacher_weight)
    spellings = None
    if args.sequence_risk or args.omission_risk:
        from songyan_omni.mandarin import han_alternatives, omission_loss, sequence_spelling_loss
        spellings = han_alternatives([net.tok.raw[k] for k in net.tok.ids]).cuda()
        if args.sequence_risk:
            schedule["sequence_risk"] = args.sequence_risk
        if args.omission_risk:
            schedule["omission_risk"] = args.omission_risk
    competitors = None
    if args.homophone_weight:
        from songyan_omni.mandarin import homophone_choices, homophone_loss
        candidates = homophone_choices([net.tok.raw[k] for k in net.tok.ids])
        print("Homophone competition", int((candidates[:, 1:] >= 0).any(1).sum()),
              "vocabulary rows, max choices", candidates.shape[1], flush=True)
        competitors = candidates.cuda()
        schedule["homophone_weight"] = args.homophone_weight
    start = 0
    if args.resume:
        s = torch.load(args.resume,weights_only=True,map_location="cpu")
        if s["spec"]!=spec or s["schedule"]!=schedule or (s["seed"],s["batch"])!=(args.seed,args.batch):
            raise ValueError("Use the saved reader, data order and learning rate schedule")
        adapter.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"])
        torch.cuda.set_rng_state(s["gpu_rng"])
        start = s["step"]
    print("Attention",start,spec,adapter.n,schedule,"GPU",torch.cuda.mem_get_info(),flush=True)
    if args.preflight:
        # Exercise a real short crop as well as the most expensive original batch.
        checks = [max(batches,key=lambda group:sum(row[0] for row in group)),batches[start]]
        if args.join_turns:
            checks[1] = max((g for g in batches if combine(g, 2)), key=lambda g:g[0][0])
        if args.replies and len(batches) >= 4:
            checks.append(batches[3])
        if args.aligned_turns:
            checks.append(batches[1])
        if args.numbers:
            checks.append(batches[7])
        if choices:
            expanded = sorted((entry for entry in data if choices.lookup(entry[1])),
                              key=lambda entry: entry[0]*(1+len(choices.lookup(entry[1]))))
            checks.append(expanded[-args.batch:])
        batches = checks
        start = 0
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        config = dict(vars(args), schedule=schedule, spec=spec)
        if not args.aligned_turns:
            config.pop("aligned_turns")
            config.pop("min_turn_units")
        for option in ("acoustic_bank", "keep_decoder", "join_turns", "packed", "omission_risk", "subword_targets",
                       "references_only", "spoken_only", "optional_stops"):
            if not config[option]:
                config.pop(option)
        if not choices:
            config.pop("edit_choices")
            config.pop("edit_weight")
        if not args.numbers:
            config.pop("numbers")
        if not args.speech_aed:
            config.pop("speech_aed")
            config.pop("teacher_weight")
        if not args.sequence_risk:
            config.pop("sequence_risk")
        if not args.homophone_weight:
            config.pop("homophone_weight")
        if not args.initial:
            for key in ("initial","replies"):
                config.pop(key)
            if not args.steps:
                config.pop("steps")
        if not args.eligible:
            for key in ("eligible","extended"):
                config.pop(key)
        (args.out/"config.json").write_text(json.dumps(config,default=str))
    begin = monotonic()
    elapsed_audio = 0.
    totals = torch.zeros(4,device="cuda")
    with ThreadPoolExecutor(1) as pool:
        def submit(i):
            return pool.submit(read, batches[i], channel=channel, seed=args.seed, step=i+1,
                               turns=combine(batches[i], i+1))
        future = submit(start)
        for i in range(start,len(batches)):
            step = i+1
            waves,texts = future.result()
            if step<len(batches):
                future = submit(step)
            if args.preflight and args.join_turns:
                print("Foreground turns", len(batches[i]), "recordings in", len(waves), "examples",
                      "longest", round(max(map(len,waves))/16000, 3), flush=True)
            elapsed_audio += sum(map(len,waves))/16000
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step,schedule["steps"],schedule["warmup"],.08)
            if scale_training:
                optimizer.param_groups[1]["lr"] = 5.*optimizer.param_groups[0]["lr"]
                if args.qat == "joint":
                    optimizer.param_groups[2]["lr"] = optimizer.param_groups[0]["lr"]
            for part, token_weight, utterance_weight in reader_slices(net.tok, texts, args.microbatch):
                wave_part, text_part = waves[part], texts[part]
                if teacher is not None:
                    targets = teacher.targets(wave_part,text_part)
                with torch.set_grad_enabled(scale_training):
                    if choices:
                        x, ids, labels, info = choices.batch(net, mel, wave_part, text_part, batches[i][part],
                                                            optional_stops=args.optional_stops)
                    else:
                        x,ids,labels = speech_inputs(net,mel,wave_part,text_part)
                        live = (labels>=BYTE_OFFSET)|(labels==EOS_ID)
                        ids,labels = ids[live],labels[live]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits = net.supervised(x,ids).masked_fill(~net.text_rows,-torch.inf)
                    if choices:
                        path, counts, errors, reference = info
                        costs = F.cross_entropy(logits, labels, reduction="none")
                        ce_loss, risk, prob = sequence_objectives(costs.float(), path, counts, errors, 1.5,
                                                                 equivalent=args.optional_stops,
                                                                 conditional=args.conditional)
                        loss = token_weight*ce_loss + utterance_weight*args.edit_weight*risk
                        if args.preflight or step == start+1 or step%200 == 0:
                            print("Ranking" if args.conditional else "Edits", step, "paths", sum(counts),
                                  "conditional NLL" if args.conditional else "expected", round(risk.item(), 4),
                                  "reference probability", round(prob.item(), 4), flush=True)
                    elif teacher is None:
                        ce_loss = F.cross_entropy(logits,labels)
                        loss = token_weight*ce_loss
                    else:
                        loss,ce_loss,kl,trust = targets.loss(logits,labels,args.teacher_weight)
                        if args.preflight:
                            gold = [i for t in texts for i in (*net.tok.encode(t),EOS_ID)]
                            if gold != labels.tolist():
                                raise ValueError("Teacher alignment and acoustic transcript order differ")
                        if args.preflight or step == start+1 or step%100 == 0:
                            print("AED",step,"aligned",len(targets.index),"of",len(labels),
                                  "trust",round(trust.item(),4),"KL",round(kl.item(),5),flush=True)
                    if args.omission_risk:
                        penalty, pairs = omission_loss(net, x, ids, logits, labels, spellings)
                        loss = loss + args.omission_risk*penalty
                        if args.preflight or step == start+1 or step%200 == 0:
                            print("Omissions", step, "compared", pairs, "of", len(waves),
                                  "risk", round(penalty.item(), 5), flush=True)
                    if args.sequence_risk:
                        penalty, pairs = sequence_spelling_loss(net, x, ids, logits, labels, spellings)
                        loss = loss+args.sequence_risk*penalty
                        if args.preflight or step == start+1 or step%200 == 0:
                            print("Sequence", step, "compared", pairs, "of", len(waves),
                                  "risk", round(penalty.item(), 5), flush=True)
                    if competitors is not None:
                        loss = loss + args.homophone_weight*homophone_loss(logits,labels,competitors)
                loss.backward()
                wrong = logits.detach().argmax(-1) != labels
                if choices:
                    wrong = wrong[reference]
                totals[0] += ce_loss.detach()*wrong.numel()
                totals[1] += wrong.sum()
                totals[3] += wrong.numel()
                del logits, loss, ce_loss, x
            norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), .5, error_if_nonfinite=True)
            # Include Adam's lazy allocations in the capacity check, without a weight update.
            if args.preflight:
                for group in optimizer.param_groups:
                    group["lr"] = 0.
            optimizer.step()
            totals[2] += norm
            if step in (start+1,32,len(batches)) or step%100==0:
                ce,wrong,grad,n = totals.tolist()
                print("Reader",step,"CE",round(ce/n,4),"error",round(100*wrong/n,3),"grad",round(grad/(step-start),3),
                      "hours",round(elapsed_audio/3600,3),"s",round(monotonic()-begin,2),
                      "peak GiB",round(torch.cuda.max_memory_allocated()/2**30,2),
                      "reserved GiB",round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)
            if not args.preflight and (step in (250,len(batches)) or step%args.save_every==0):
                snapshot(args,step,adapter,optimizer,spec,schedule)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("reader","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--experiment", type=Path)
    sources.add_argument("--packed", type=Path,
                         help="JSON mapping isolated training pools to tar filenames, beside the pool directories")
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--initial",type=Path,help="Initialize a new adaptation schedule from a trained reader")
    parser.add_argument("--steps",type=int,help="Adaptation steps, including replay of the original data")
    parser.add_argument("--replies",type=Path,help="Short training spans selected by mine_short_replies.py")
    parser.add_argument("--aligned-turns",type=Path,help="Screened short spans in the selected packed training audio")
    parser.add_argument("--spoken-only", type=Path, help="Use only the independently verified training spans")
    parser.add_argument("--min-turn-units",type=int,default=4,choices=range(4,17))
    parser.add_argument("--numbers",type=Path,help="Pre-screened Mandarin train shard from pack_reading_audio --numbers")
    parser.add_argument("--conversation",action="store_true")
    parser.add_argument("--subword-targets", action="store_true",
                        help="Split removed speech pieces into retained subwords before falling back to bytes")
    parser.add_argument("--extended",action="store_true",help="Include Taiwan Mandarin and natural spoken captions")
    parser.add_argument("--eligible",type=Path,help="Training IDs from select_training_speech.py")
    parser.add_argument("--qat",choices=("activations","scales","joint"))
    parser.add_argument("--encoder-bits", choices=(4,8), type=int, default=4)
    parser.add_argument("--decoder-bits", choices=(4,8), type=int, default=4)
    parser.add_argument("--speech-aed",type=Path,help="FireRedASR2 AED directory for soft targets")
    parser.add_argument("--teacher-weight",type=float,default=0.,
                        help="Maximum soft-target weight at a shared transcript boundary")
    parser.add_argument("--edit-choices", type=Path, help="Complete paths from prepare_mandarin_risk.py")
    parser.add_argument("--references-only", action="store_true",
                        help="Train only on isolated read speech with published references")
    parser.add_argument("--edit-weight", type=float, default=0., help="Weight per expected whole-transcript edit")
    parser.add_argument("--optional-stops", action="store_true",
                        help="Marginalize equivalent transcripts and supply missing sentence endings")
    parser.add_argument("--conditional", action="store_true",
                        help="Optimize conditional probability of any correct transcript within each beam")
    parser.add_argument("--sequence-risk", type=float, default=0.,
                        help="Compare an ambiguous Han piece and the next five labelled tokens")
    parser.add_argument("--omission-risk", type=float, default=0.,
                        help="Contrast the labelled sentence with one missing Han character")
    parser.add_argument("--homophone-weight", type=float, default=0.,
                        help="Extra conditional spelling loss over same-pronunciation acoustic units")
    parser.add_argument("--acoustic-bank", type=Path, help="Training room responses and background sounds")
    parser.add_argument("--join-turns", action="store_true", help="Mix level and turn boundaries in screened speech")
    parser.add_argument("--keep-decoder", action="store_true", help="Update only the encoder quantization scales")
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--rank",type=int,default=8)
    parser.add_argument("--seed",type=int,default=17035)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--microbatch", type=int, help="Utterances per forward pass within one optimizer batch")
    parser.add_argument("--gpu-memory-fraction", type=float, default=.45,
                        help="CUDA allocator fraction. Use 0.8 for one training job on a 16 GiB card")
    parser.add_argument("--lr",type=float,default=1.4e-4)
    parser.add_argument("--passes",type=int,default=1)
    parser.add_argument("--save-every",type=int,default=800)
    args = parser.parse_args()
    if not 0 < args.gpu_memory_fraction <= 1:
        parser.error("GPU memory fraction must be in (0, 1]")
    if args.batch < 1 or (args.microbatch is not None and not 1 <= args.microbatch <= args.batch):
        parser.error("Use positive batch sizes with --microbatch at most --batch")
    if args.microbatch and (args.speech_aed or args.homophone_weight or args.sequence_risk or args.omission_risk):
        parser.error("Microbatches support transcript CE and whole-utterance edit objectives")
    if (bool(args.speech_aed) != bool(args.teacher_weight) or not 0 <= args.teacher_weight <= 1):
        parser.error("Use --speech-aed with a positive --teacher-weight up to 1")
    if args.keep_decoder and args.qat != "scales":
        parser.error("Use --qat scales when the decoder is frozen")
    if args.packed and (not args.conversation or not args.eligible or args.extended):
        parser.error("Supply --eligible and --conversation with the isolated --packed selection")
    if args.references_only and (not args.packed or args.aligned_turns or args.numbers or args.replies):
        parser.error("Use --references-only with intact recordings from --packed")
    if args.spoken_only and (not args.packed or args.aligned_turns or args.numbers or
                             args.replies or args.references_only):
        parser.error("Use --spoken-only with a single training crop index and its packed parents")
    if args.aligned_turns and (not args.packed or not args.steps or args.steps < 2 or args.replies or
                               args.numbers or args.edit_choices or args.join_turns):
        parser.error("Interleave aligned turns with full packed recordings for at least two steps")
    if bool(args.edit_choices) != bool(args.edit_weight) or args.edit_weight < 0:
        parser.error("Use --edit-choices together with a positive --edit-weight")
    if args.optional_stops and not args.edit_choices:
        parser.error("Use --optional-stops with --edit-choices")
    if args.conditional and not args.optional_stops:
        parser.error("Use --conditional with --optional-stops to group equivalent spellings")
    if args.edit_choices and (not args.packed or args.sequence_risk or args.omission_risk or args.speech_aed
                              or args.homophone_weight or args.join_turns or args.numbers):
        parser.error("Use edit risk with the original packed utterances and cross-entropy targets")
    if args.omission_risk < 0:
        parser.error("Use a nonnegative omission risk weight")
    if args.sequence_risk < 0:
        parser.error("Use a nonnegative sequence risk weight")
    if args.homophone_weight < 0:
        parser.error("Use a nonnegative homophone weight")
    if ((args.initial and not args.steps) or
            (args.steps is not None and (args.steps < 1 or args.passes != 1 or not (args.initial or args.packed)))):
        parser.error("Adapt a checkpoint or a packed corpus with a positive --steps and one pass")
    if ((args.qat in ("scales","joint") and args.encoder_bits != 4) or
            (args.qat == "joint" and args.decoder_bits != 4)):
        parser.error("Only group-quantized four-bit matrices have trainable group scales")
    if args.numbers and (not args.initial or not args.eligible or args.steps < 8 or args.replies):
        parser.error("Use written numbers with screened replay, at least eight steps and no short-reply replacement")
    if args.replies and not (args.initial and args.extended and args.conversation):
        parser.error("Use short replies with --initial, --extended and --conversation")
    if args.extended and not args.eligible:
        parser.error("Pass the screened training IDs with --eligible to use additional recordings")
    train(args)
