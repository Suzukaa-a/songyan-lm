#!/usr/bin/env python3
"""Adapt the shared audio weights on independently labelled whole utterances and real switches.

Usage: python scripts/train_bilingual_transfer.py --pool pool --acoustic sense_small --source experts/funCTC \
    --base turnRouted/step_001400.pt --duration activeDepth/step_001000.pt \
    --frozen-route temporalRoute/step_002000.pt phraseDepth/step_007500.pt --speech variedRouteSpeech \
    --passages spokenPassage --wild wildPassage --articles articleSpeech --selected jointReadings \
    --dev /dev/shm/songyan/zhValidation --fleurs /dev/shm/songyan/fleurs --data sourceDev \
    --golden public_eval --out bilingualTransfer
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch

from collect_phonetic_evidence import development
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.depth_training import perturb_features, recording_gradients, shared_projections
from songyan_omni.routed_acoustic import acoustic_forward, sampled_mer
from songyan_omni.speech_curriculum import caption_changes, revised_record
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import bucket, read_record
from train_compact_conformer import snapshot
from train_deliberation import validation
from train_shared_readout import fixed_speech
from train_shared_speech import supervision
from validate_fleurs import entries, comparison_text
from validate_source_speech import conversation

# Sample complete recordings. The order interleaves long batches and shorter speech
# and each group has its own duration buckets.
SCHEDULE = ("switch", "cmn", "continuous", "switch", "yue", "read", "wild", "switch",
            "regional_cmn", "en", "switch", "cmn", "read", "switch", "wild", "yue",
            "switch", "continuous", "cmn", "en")


def speech_schedule(supplements):
    if not supplements:
        return SCHEDULE
    # Draw complete conversations sparsely: the whole-dialogue partition is much
    # smaller than the general switch pool. Keep each of the five language groups.
    sequence = []
    for cycle in range(8):
        part = list(SCHEDULE)
        part[0] = "course"
        if cycle % 2:
            part[10] = "course"
        if cycle == 0:
            part[13] = "dialogue"
        part[1] = part[12] = "mandarin"
        if cycle % 2:
            part[14] = "mandarin"
        sequence.extend(part)
    return tuple(sequence)


def packed_speech_pools(archive, selection, eligible, corrections):
    """Keep long dictation and switches in independent duration buckets."""
    from pack_training_backup import packed_records

    pools = defaultdict(list)
    for root, row in packed_records(archive, selection):
        key = row["source"], row["id"]
        if (key not in eligible or row.get("review") in ("rejected", "filtered_batch")
                or not .4 <= row["duration"] <= 34.):
            continue
        group = bucket(row)
        if group == "csw":
            if key in corrections:
                row = revised_record(row, corrections[key])
            group = "course" if root.name == "courseSpeech" else "switch"
        elif group == "cmn" and row["duration"] >= 15.:
            group = "continuous"
        pools[group].append((root, row))
    return pools


class AudioBatches:
    def __init__(self, args, *, recovered=None):
        self.batch = args.batch
        self.seed = args.seed
        self.channel = None
        self.meeting = False
        self.peer_speech = False
        if recovered is not None:
            self.samples = recovered
            # Repeat natural switches more often than the short lecture crops.
            # Keep the less frequent languages active even in a short run.
            self.sequence = (
                "switch", "cmn", "continuous", "course", "yue", "cmn", "switch", "regional_cmn",
                "continuous", "cmn", "switch", "en", "course", "cmn", "yue", "switch",
            )
            for key in dict.fromkeys(self.sequence):
                if len(self.samples.get(key, ())) < self.batch:
                    raise ValueError(f"Restore at least one screened batch of {key} speech")
                self.samples[key].sort(key=lambda pair: pair[1]["duration"])
            return
        rows = defaultdict(list)
        with gzip.open(args.selected/"selected.jsonl.gz", "rt") as f:
            for key, idx, pool in map(json.loads, f):
                rows[key].append((idx,pool))
        edits = caption_changes(args.switch_additions)
        applied = Counter()
        self.samples = defaultdict(list)
        for key, selected in rows.items():
            root = getattr(args,key)
            include = dict(selected)
            with (root/"train.jsonl").open() as f:
                for idx, line in enumerate(f):
                    if idx in include:
                        group = include.pop(idx)
                        record = json.loads(line)
                        if group == "switch" and (record["source"], record["id"]) in edits:
                            change = edits.pop((record["source"], record["id"]))
                            record = revised_record(record, change)
                            applied["rows"] += 1
                            for _, words, kind in change[2]:
                                applied[kind] += len(words)
                        self.samples[group].append((root, record))
            if include:
                raise ValueError("Missing entries in paired speech archive")
        if edits:
            raise ValueError("The corrected transcripts must belong to the selected training utterances")
        if args.switch_additions:
            print("Restored speech in switches", dict(applied), flush=True)
        self.sequence = speech_schedule(getattr(args, 'supplements', None))
        if getattr(args, 'supplements', None):
            self.include_public_audio(args.supplements)
        for items in self.samples.values():
            items.sort(key=lambda pair:pair[1]["duration"])
        if set(self.samples)!=set(self.sequence):
            raise ValueError("A speech group is missing. Rebuild the selected training index.")
        print("Speech pools",{k:len(v)for k,v in self.samples.items()},flush=True)

    def include_public_audio(self, folders):
        from pack_course_speech import COURSE, REPOSITORY
        from pack_mandarin_readings import SOURCES
        for root in folders:
            with (root/"train.jsonl").open() as f:
                for row in map(json.loads, f):
                    if row.get("val_bucket") or row.get("is_synth"):
                        raise ValueError("Expected original training audio")
                    if row["source"] in SOURCES.values():
                        group = "mandarin"
                    elif row["source"] in (COURSE, REPOSITORY) and row["is_csw"]:
                        group = "course" if row["source"] == COURSE else "dialogue"
                    else:
                        raise ValueError("Unexpected source for additional bilingual training")
                    self.samples[group].append((root, row))

    def select(self, step):
        rng = random.Random(self.seed+step)
        key = self.sequence[(step-1)%len(self.sequence)]
        pool = self.samples[key]
        # Draw a uniformly selected duration quantile, then sample from its
        # disjoint bin. Every clip has the same marginal sampling probability.
        span = max(128, (len(pool)+11)//12)
        start = rng.randrange(len(pool))//span*span
        if len(pool)-start<span and len(pool)-start<self.batch:
            start = max(0,start-span)
        stop = min(len(pool),start+span)
        if len(pool)-stop<self.batch:
            stop = len(pool)
        return rng.sample(pool[start:stop],self.batch)

    def combine_turns(self, step, selected):
        # Randomize independently of the repeating order of language groups.
        return (self.meeting and random.Random(self.seed+step+51671).random() < .5
                and max(r["duration"] for _, r in selected) <= 15.)

    def read(self,step):
        selected = self.select(step)
        waves = [read_record(root,r)for root,r in selected]
        texts = [r["text"] for _,r in selected]
        if self.combine_turns(step, selected):
            from songyan_omni.acoustic_channel import join_turns
            waves, texts = join_turns(waves, texts, self.seed, step, rooms=self.channel.rooms)
        elif self.channel is not None:
            waves = self.channel.augment(waves, self.seed, step)
        return waves,texts,Counter(bucket(r)for _,r in selected)


def held_samples(args, batches=None):
    held = [item for item,_ in conversation(args.data,args.golden)]
    blocked = {comparison_text(t) for _, t, _ in entries(args.fleurs/"cmn_hans_cn").values()}
    held.extend((w,t,"cmn","read_zh") for w,t,_,_ in development(args.dev,blocked))
    for folder in (args.speech,args.passages,args.wild):
        for row in validation(folder, args.dev_limit):
            if row.get("review","keep") in ("rejected","filtered_batch"):
                continue
            held.append((read_record(folder,row),row["text"],row["lang"],folder.name+"_"+bucket(row)))
    if getattr(args, "course_dev", None):
        from pack_course_speech import development_mixed
        training = (row["text"] for rows in batches.samples.values() for _, row in rows)
        held.extend(development_mixed(args.course_dev, 2*args.dev_limit, training))
    print("Validation audio",dict(Counter(r[-1] for r in held)),flush=True)
    return sorted(held,key=lambda r:len(r[0]))


@torch.inference_mode()
def measure(draft, cases, folder, step):
    errors = defaultdict(list)
    for start in range(0,len(cases),32):
        part = cases[start:start+32]
        logits, lengths, _, _ = acoustic_forward(draft,[r[0] for r in part])
        transcripts = draft.speech.decode(logits,lengths)
        for (_,ref,lang,key),hyp in zip(part,transcripts,strict=True):
            errors[key].append(100*compute_normalized_mer(ref,hyp,lang=lang,yue_semantic_parity=False))
        del logits
    np.savez(folder/f"dev_{step:06d}.npz",**errors)
    print("Validation",step,{k:round(float(np.mean(v)),4)for k,v in sorted(errors.items())},flush=True)

def run(args):
    start = monotonic()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.62)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    cfg = {k:v for k,v in vars(args).items() if k not in ("resume","until","dev","golden","fleurs","data","course_dev")}
    if args.clip_recording is None:
        del cfg["clip_recording"]
    elif not 0 < args.clip_recording < float("inf"):
        raise ValueError("Use a finite positive clipping norm")
    if not args.switch_additions:
        del cfg["switch_additions"]
    if not args.supplements:
        del cfg["supplements"]
    cfg["sequence"] = list(speech_schedule(args.supplements))
    cfg = json.dumps(cfg,default=str,indent=2)
    args.out.mkdir(exist_ok=True,parents=True)
    config = args.out/"config.json"
    if args.resume:
        if json.loads(config.read_text())!=json.loads(cfg):
            raise ValueError("Use the same training setup")
    else:
        with config.open("x") as file:
            file.write(cfg)
    batches = AudioBatches(args)
    with fixed_speech(args) as draft, ThreadPoolExecutor(4) as pool:
        updates = shared_projections(draft.speech.encoder,args.rank,after=args.after).cuda()
        spec = dict(**updates.spec,encoder_window_mode="full",encoder_lora_active=True,
                    speech_text_ffn_dim=0,transfer=(1,50,.25),parent="activeDepth",version=1)
        optimize(args, draft, batches, updates, spec, pool, start)


def supervised_audio(graph, z, sizes, texts, teacher, waves, switch_weight, homophones=None):
    # Only request the marginal alignment on batches that can use it.
    mixed = switch_weight and any(
        any("\u3400" <= c <= "\u9fff" for c in text)
        and any(c.isascii() and c.isalpha() for c in text) for text in texts
    )
    if teacher or mixed or homophones:
        alignment, valid, positions = supervision(graph, z, sizes, texts, align=True)
    else:
        alignment, valid = supervision(graph, z, sizes, texts)
    auxiliary = graph.switch_loss(z, positions) if mixed else z.new_zeros(())
    guidance = teacher.loss(z, waves, texts, positions) if teacher else None
    contrast = homophones.loss(z, positions) if homophones else None
    return alignment, valid, auxiliary, guidance, contrast


def reading_contrast(batches, step):
    if not hasattr(batches, "homophones"):
        return None
    group = batches.sequence[(step-1) % len(batches.sequence)]
    if group in ("voice_cn", "voice_tw", "read", "numbers", "aishell1", "thchs30"):
        return batches.homophones


def training_audio(draft, batches, step, waves):
    prompts = getattr(batches, "normalization_prompts", None)
    if prompts is not None:
        group = batches.sequence[(step-1) % len(batches.sequence)]
        written = group in ("read", "numbers")
        draft.speech.query[3].copy_(prompts[int(written)])
    return acoustic_forward(draft, waves)


def microphone_batch(batches, step, foreground=None):
    waves, texts, counts = batches.read(step)
    # The aligned clean recording gives the teacher an unambiguous speaker.
    # No predicted word ever replaces a human label.
    heard = (foreground.augment(waves, batches.seed, step, foreground=True,
                                peers=batches.peer_speech)
             if foreground is not None else waves)
    return heard, texts, counts, waves


def optimize(args, draft, batches, updates, spec, pool, start, *, teacher=None, foreground=None):
    graph = SurfaceCTC(draft.speech.pieces, partial_han=True)
    schedule = dict(steps=args.steps,lr=args.lr,warmup=args.warmup,mask=args.mask,risk=args.risk)
    switch_weight = getattr(args, "switch_weight", 0.)
    if switch_weight:
        schedule["switch_weight"] = switch_weight
        print("Mixed recordings, script-balanced weight", switch_weight, flush=True)
    if getattr(args, "homophone_weight", 0.):
        schedule["homophone_weight"] = args.homophone_weight
        print("Same-tone spelling weight", args.homophone_weight, flush=True)
    if args.clip_recording:
        schedule["clip_recording"] = args.clip_recording
    if teacher:
        schedule.update(speech_aed=str(args.speech_aed), aed_weight=args.aed_weight)
        print("AED metrics: divergence, alignment-weighted trust, characters per recording", flush=True)
    if getattr(args,"beam",0):
        from songyan_omni.ctc_beam_risk import beam_risk
        schedule.update(beam=args.beam,beam_temperature=args.beam_temperature)
        print("CTC beam",args.beam,"temperature",args.beam_temperature,
              "metrics: excess MER, spans per recording, informative fraction",flush=True)
    if "span" in spec:
        print("Calibrate",spec["span"],"groups",updates.n,"GPU",torch.cuda.mem_get_info(),flush=True)
    else:
        print("Adapt",args.after+1,spec["layers"],"rank",args.rank,"projections",len(updates.paths),
              "weights",updates.n,"full attention, frozen keyboard",torch.cuda.mem_get_info(),flush=True)
    opt = torch.optim.AdamW((p for p in updates.parameters() if p.requires_grad),lr=args.lr,betas=(.9,.98),weight_decay=.02,fused=True)
    # The reference run uses the original weights before loading any update.
    validate = 0 < args.validate_every <= (args.until or args.steps)
    cases = held_samples(args, batches) if validate else None
    if cases is not None and not (args.out/"dev_000000.npz").exists():
        measure(draft,cases,args.out,0)
    first = 0
    if args.resume:
        state = torch.load(args.resume,map_location="cpu",weights_only=True)
        if (state["spec"],state["schedule"],state["batch"],state["seed"])!=(spec,schedule,args.batch,args.seed):
            raise ValueError("The acoustic model and training plan do not match")
        first = state["step"]
        updates.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        print("Restored",first,len(opt.state),"Adam entries",flush=True)
    last = args.until or args.steps
    if not first<last<=args.steps:
        raise ValueError("Choose a step beyond the restored checkpoint")
    work = {i:pool.submit(microphone_batch,batches,i,foreground) for i in range(first+1,min(last,first+4)+1)}
    totals = Counter()
    stats = []
    hours = 0.
    for step in range(first+1,last+1):
        waves,texts,seen,original = work.pop(step).result()
        if step+4<=last:
            work[step+4] = pool.submit(microphone_batch,batches,step+4,foreground)
        totals.update(seen)
        hours += sum(map(len,waves))/57600000
        lr = args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup,.07)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        scope = recording_gradients(updates, len(waves)) if args.clip_recording else nullcontext()
        with scope as reduce_gradients:
            with perturb_features(draft.speech.frontend,args.mask) if args.mask else nullcontext():
                z, sizes, _, _ = training_audio(draft, batches, step, waves)
            alignment, valid, mixed, guided, contrast = supervised_audio(
                graph, z, sizes, texts, teacher, original, switch_weight, reading_contrast(batches, step))
            if getattr(args,"beam",0):
                risk,mer,spread = beam_risk(z,sizes,texts,draft.speech.pieces,args.beam,args.beam_temperature)
            else:
                risk,mer,spread = sampled_mer(z,sizes,texts,draft.speech.pieces,args.samples,1.,window=40)
            loss = alignment + args.risk*risk
            if contrast is not None:
                loss = loss + args.homophone_weight*contrast
            if switch_weight:
                loss = loss + switch_weight*mixed
            if guided:
                guidance, trust, matches = guided
                loss = loss + args.aed_weight*guidance
                del guided
            if reduce_gradients:
                lengths = reduce_gradients(loss, args.clip_recording)
            else:
                loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(updates.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        measures = [alignment,valid,risk,mer,spread,norm]
        if switch_weight:
            measures.append(mixed.detach())
            del mixed
        if teacher:
            measures += [guidance.detach(),trust,matches]
            del guidance
        if getattr(args, "homophone_weight", 0.):
            measures.append(contrast.detach() if contrast is not None else alignment.new_zeros(()))
            del contrast
        if args.clip_recording:
            measures += [(lengths > args.clip_recording).float().mean(), lengths.max()]
        stats.append(torch.stack(measures).detach())
        del z,alignment,loss,risk
        if step <= first+3 or step%50==0 or step==last:
            values = torch.stack(stats).mean(0).cpu().tolist()
            stats.clear()
            print("Speech step",step,[round(v,5) for v in values],"lr",round(lr,7),
                  "hours",round(hours,3),"draws",dict(totals),"peak GiB",round(torch.cuda.max_memory_allocated()/2**30,3),
                  "elapsed",round(monotonic()-start,1),flush=True)
        if step%args.save_every==0 or step==last:
            snapshot(args,step,updates,opt,spec,schedule)
        if cases is not None and (step%args.validate_every==0 or step==args.steps):
            measure(draft,cases,args.out,step)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("pool","acoustic","source","base","duration","speech","wild","articles","passages",
                "selected","dev","fleurs","data","golden","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--frozen-route",nargs=2,type=Path,required=True)
    p.add_argument("--supplements", type=Path, nargs="+",
                   help="Packed ML2021, NSC full conversations and isolated Mandarin recordings")
    p.add_argument("--course-dev", type=Path, help="Official development lectures, evaluation only")
    p.add_argument("--switch-additions", type=Path,
                   help="Use only jointly verified insertions from the same selected bilingual training examples")
    p.add_argument("--resume",type=Path)
    p.add_argument("--until",type=int)
    for key,default in (("rank",8),("after",20),("batch",16),("steps",8000),("warmup",240),("samples",4),
                        ("validate-every",500),("dev-limit",140),("save-every",500),("seed",73419)):
        p.add_argument("--"+key,type=int,default=default)
    p.add_argument("--lr",type=float,default=.00012)
    p.add_argument("--mask",type=float,default=.25)
    p.add_argument("--risk",type=float,default=.75)
    p.add_argument("--clip-recording", type=float, help="Clip each recording before averaging gradients")
    run(p.parse_args())
