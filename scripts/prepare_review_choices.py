#!/usr/bin/env python3
"""Match real training pronunciations to the choices proposed by the frozen recognizer.

Usage: python scripts/prepare_review_choices.py --pool pool --out alignedReview --sources spellings \
    reviewRead reviewSchool reviewNews --speech variedRouteSpeech --passages spokenPassage --wild wildPassage \
    --data sourceDev --dev /dev/shm/songyan/zhValidation --golden public_eval --fleurs /dev/shm/songyan/fleurs \
    --meeting /dev/shm/songyan/meetingOnly --singapore holdoutSG --reserved-evaluations /dev/shm/songyan
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
from time import monotonic

from calibrate_reading_fusion import labeled_slots
from evaluate_spoken_spellings import canonical, rows
from pack_mandarin_readings import SOURCES, blocked_samples
from songyan_omni.eval_isolator import normalize_for_isolation
from songyan_omni.keyboard_review import Pronunciations
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, UNK_ID
from train_keyboard_review import separate_neighbors, windows


RECORDED = {"fsicoli/common_voice_22_0:zh-CN","fsicoli/common_voice_22_0:zh-TW",
            "google/fleurs:cmn_hans_cn/train",*SOURCES.values()}
DISTANCE = 3
CUTOFF = 7.


def choices(text,acoustic,ref,tok,table):
    # The recognizer controls the candidate set and the mask. Supervision can
    # only choose between existing readings, never reveal the answer as input.
    labels = labeled_slots(text,ref)
    if not labels:
        return
    for x,options in windows(text,acoustic,tok.unicode_char_to_id,table,cutoff=CUTOFF):
        for group in separate_neighbors(options,DISTANCE):
            output = []
            for offset,pos,origin,proposed in group:
                chars = [text[pos],*[c for c,_,_ in proposed]]
                ids = [origin,*[k for _,k,_ in proposed]]
                gaps = [0.,*[float(d) for _,_,d in proposed]]
                ref_char = labels.get(pos)
                label = chars.index(ref_char) if ref_char in chars else -100
                output.append((offset,ids,gaps,label))
            if any(y!=-100 for _,_,_,y in output):
                yield x,output


@lru_cache(maxsize=30000)
def simple(char):
    return canonical(char)


def acoustic_windows(text,acoustic,ids):
    # The output stays in the keyboard vocabulary. The target can be a different
    # syllable, but it must be in the untouched acoustic proposal list.
    for start in range(0,len(text),48):
        stop = min(len(text),start+48)
        a,b = max(0,start-8),min(stop+8,len(text))
        words = [ids.get(c,UNK_ID) for c in text[a:b]]
        slots = []
        for pos in range(start,stop):
            observed = text[pos]
            if not "一"<=observed<="鿿" or observed not in ids:
                continue
            values = {}
            for raw,cost in acoustic[pos].items():
                ch = simple(raw)
                if ch!=observed and ch in ids and len(ch)==1 and "一"<=ch<="鿿":
                    values[ch] = min(float(cost),values.get(ch,float("inf")))
            if not values:
                continue
            order = [observed,*sorted(values,key=values.get)[:7]]
            slots.append((pos-a,pos,order,[ids[c] for c in order],[0.,*[values[c] for c in order[1:]]]))
        if slots:
            yield words,slots


def sound_choices(text,acoustic,ref,tok,table):
    labels = labeled_slots(text,ref)
    if not labels:
        return
    for seq,slots in acoustic_windows(text,acoustic,tok.unicode_char_to_id):
        targets = []
        for j,pos,order,proposed,gaps in slots:
            ch = labels.get(pos)
            targets.append((j,proposed,gaps,order.index(ch) if ch in order else -100))
        if any(y!=-100 for _,_,_,y in targets):
            yield seq,targets


def recordings(args):
    import torch
    from collect_phonetic_evidence import collect
    from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
    from train_shared_readout import fixed_speech
    from train_switch_density import setup

    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.13)
    torch.set_float32_matmul_precision("high")
    sources = {"reviewRead":"google/fleurs:cmn_hans_cn/train","reviewSchool":SOURCES["thchs30"],
               "reviewNews":SOURCES["aishell1"]}
    cfg = setup(args.recognizer)
    with fixed_speech(cfg) as model:
        for src,where in zip(args.recordings,args.sources[1:],strict=True):
            where.mkdir(exist_ok=True,parents=True)
            if (where/"training.jsonl").exists():
                continue
            items = []
            for r in map(json.loads,(src/"train.jsonl").open()):
                if (r["source"]!=sources[where.name] or r.get("is_synth") or r.get("is_csw") or
                        r.get("val_bucket") or not 2<=r["duration"]<=34):
                    continue
                if is_blacklisted_source(r["source"]) or uses_qwen_asr_transcript(r):
                    raise ValueError("Unexpected recording source")
                items.append(dict(r,group="cmn"))
            if not items:
                raise ValueError("No matching training recordings")
            collect(model,where/"training.jsonl",src,sorted(items,key=lambda r:r["duration"]))


def prepare(args):
    if args.recordings:
        recordings(args)
    build = sound_choices if args.all_alternatives else choices
    t0 = monotonic()
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    table = Pronunciations.from_tokenizer(tok)
    held = blocked_samples(args)
    seen = set()
    args.out.mkdir(exist_ok=True,parents=True)
    for path in args.sources:
        summary = Counter()
        kept = Counter()
        target = args.out/(path.name+".jsonl.gz")
        temp = target.with_suffix(".tmp")
        with gzip.open(temp,"wt",compresslevel=2) as out:
            for lang,hyp,ref,_,source,evidence in rows(path/"training.jsonl"):
                if lang!="cmn" or source not in RECORDED:
                    summary["excluded"]+=1
                    continue
                key = normalize_for_isolation(ref)
                if key in seen:
                    summary["duplicate"]+=1
                    continue
                if held.is_leaked(ref,source)[0]:
                    summary["reserved"]+=1
                    continue
                seen.add(key)
                summary["clips"]+=1
                for x,options in build(hyp,evidence,ref,tok,table):
                    out.write(json.dumps([x,options],separators=(",",":"))+"\n")
                    kept[source]+=1
                    summary["windows"]+=1
                    for _,_,_,label in options:
                        summary["slots"]+=int(label!=-100)
                        summary["corrections"]+=int(label>0)
                if summary["clips"]%25000==0:
                    print("Aligned training",path,dict(summary),round(monotonic()-t0,2),flush=True)
        temp.replace(target)
        print("Aligned examples",path,dict(summary),dict(kept),target.stat().st_size,
              round(monotonic()-t0,2),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--sources",type=Path,nargs="+",required=True)
    for key in ("pool","out","speech","passages","wild","data","dev","golden","fleurs","meeting",
                "singapore","reserved-evaluations"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--all-alternatives",action="store_true")
    p.add_argument("--recordings",type=Path,nargs=3,metavar=("FLEURS","THCHS","AISHELL"))
    p.add_argument("--recognizer",type=Path,default=Path("lectureTransfer"))
    prepare(p.parse_args())
