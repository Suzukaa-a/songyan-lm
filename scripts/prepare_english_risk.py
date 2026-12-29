#!/usr/bin/env python3
"""Collect English training alternatives and score them against their original human transcripts.

Usage: python scripts/prepare_english_risk.py --model experts/cohere2nano --books approvedBooks \
    --speeches vpApproved --articles articleSpeech --speech variedRouteSpeech --passages spokenPassage \
    --wild wildPassage --data sourceDev --fleurs /dev/shm/songyan/fleurs \
    --dev /dev/shm/songyan/zhValidation --singapore holdoutSG --golden public_eval \
    --meeting /dev/shm/songyan/meetingOnly --reserved-evaluations /dev/shm/songyan --out wordRisk --limit 48
Keep the transient N-best lists on the training host. Never use hypotheses as reference labels.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch

from profile_conformer_speech import approved_audio
from songyan_omni.english_risk import mobile_base, word_errors
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.eval_isolator import is_blacklisted_source,uses_qwen_asr_transcript
from songyan_omni.speech_bridge import generated_positions
from songyan_omni.unified_batches import read_record
from train_speech_bridge import TranscriptionGuide,REVISION


SOURCES = {"speech":"fsicoli/common_voice_22_0:en","articles":"google/fleurs:en_us/train",
           "speeches":"facebook/voxpopuli:en/train"}


def eligible(args):
    from pack_mandarin_readings import blocked_samples

    hold = blocked_samples(args)
    counts = Counter()
    selected = defaultdict(list)
    for name in ("books","speech","articles","speeches"):
        folder = getattr(args,name)
        rows = approved_audio(folder) if name=="books" else map(json.loads,(folder/"train.jsonl").open())
        for r in rows:
            source = r["source"]
            if name!="books" and source!=SOURCES[name]:
                continue
            if (r.get("val_bucket") or r.get("is_synth") or r.get("is_csw") or r["lang"]!="en"
                    or r["group"] not in ("book_en","en","parliament")
                    or is_blacklisted_source(source) or uses_qwen_asr_transcript(r)):
                counts["excluded"]+=1
                continue
            if not 3.<=r["duration"]<=34. or not tokenize_for_mer(r["text"],lang="en"):
                counts["invalid"]+=1
                continue
            leak,why = hold.is_leaked(r["text"],source,r["id"])
            # Books and parliamentary speech already passed speaker and phrase
            # checks. Additional sources must also pass exact 12-gram isolation.
            if leak and not (name in ("books","speeches") and why=="ngram12_overlap"):
                counts[name+"_"+why.partition(":")[0]]+=1
                continue
            selected[name].append(r)
    print("Sources",dict(counts),{k:(len(v),round(sum(t["duration"]for t in v)/3600,2))
                                   for k,v in selected.items()},flush=True)
    for name,rows in selected.items():
        Random(args.seed).shuffle(rows)
        if args.limit:
            rows = rows[:args.limit]
        yield from ((name,r) for r in rows)


@torch.no_grad()
def decode(guide,waves,width):
    batch = guide.inputs(waves)
    memory,_ = guide.reference(batch,0)
    prompt = batch.decoder_input_ids
    engine = guide.net
    ids = engine.generate(encoder_outputs=memory,decoder_input_ids=prompt,
                          attention_mask=batch.attention_mask,num_beams=width,num_return_sequences=width,
                          do_sample=False,max_length=240)
    n = prompt.size(1)
    if not torch.equal(ids[:,:n],prompt.repeat_interleave(width,dim=0)):
        raise ValueError("The decoder inserted extra prompt tokens")
    eos = engine.generation_config.eos_token_id
    stop = eos if isinstance(eos,list) else [eos]
    end = generated_positions(ids,n,stop).sum(1)+n
    strings = guide.processor.tokenizer.batch_decode(ids,skip_special_tokens=True)
    sequences = [s[:k] for s,k in zip(ids.tolist(),end.tolist(),strict=True)]
    return n,strings,sequences,stop


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.24)
    start = monotonic()
    available = list(eligible(args))
    data = sorted(available,key=lambda r:r[1]["duration"],reverse=True)
    guide = TranscriptionGuide(args.model)
    if args.mobile:
        mobile_base(guide.net.model)
    proposal = str(args.proposal) if args.proposal else None
    if args.proposal:
        from train_english_distillation import restore_branch
        restore_branch(guide.net.model,args.proposal)
    folder = args.out
    folder.mkdir(exist_ok=True,parents=True)
    valid = Counter()
    def read(pair):
        return read_record(getattr(args,pair[0]),pair[1])
    with ThreadPoolExecutor(4) as jobs:
        for i in range(0,len(data),args.batch):
            sample = data[i:i+args.batch]
            path = folder/f"batch_{i:06d}.json"
            if path.exists():
                info = json.loads(path.read_text())
                if (info["revision"],info["width"],info.get("proposal"),info.get("mobile",False),
                        [(s[0],s[1]) for s in info["rows"]])!=(
                        REVISION,args.width,proposal,args.mobile,[(a,b["id"]) for a,b in sample]):
                    raise ValueError("Choose a separate folder for another search")
            else:
                n,strings,ids,stop = decode(guide,list(jobs.map(read,sample)),args.width)
                rows = []
                for j,(name,row) in enumerate(sample):
                    group = slice(j*args.width,(j+1)*args.width)
                    count,costs = word_errors(row["text"],strings[group])
                    rows.append([name,row["id"],count,costs,ids[group]])
                info = dict(revision=REVISION,width=args.width,prompt=n,stop=stop,rows=rows,
                            proposal=proposal,mobile=args.mobile)
                partial = path.with_suffix(".partial")
                partial.write_text(json.dumps(info,separators=(",",":")))
                partial.replace(path)
            for name,uid,count,costs,candidates in info["rows"]:
                valid["total"]+=1
                valid["words"]+=count
                valid["first"]+=costs[0]
                valid["minimum"]+=min(costs)
                valid["worse"]+=int(max(costs)>costs[0])
                valid["better"]+=int(min(costs)<costs[0])
                valid["informative"]+=int(min(costs)<max(costs))
                valid["unfinished"]+=int(any(y[-1] not in info["stop"] for y in candidates))
            if i%(args.batch*12)==0 or i+args.batch>=len(data):
                print("Search",i+len(sample),"of",len(data),dict(valid),
                      "peak",round(torch.cuda.max_memory_allocated()/2**30,3),
                      "seconds",round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("model","books","speeches","articles","out","speech","passages","wild","data","dev","golden",
                "fleurs","meeting","singapore","reserved-evaluations"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--mobile",action="store_true",help="Use the exported base weight precision")
    p.add_argument("--proposal",type=Path,help="Search with a previously optimized English update")
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--limit",type=int)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--seed",type=int,default=27814)
    run(p.parse_args())
