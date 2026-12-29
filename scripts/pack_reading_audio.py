#!/usr/bin/env python3
"""Pack approved readings of the official Google FLEURS train split for joint acoustic training.

Usage: python scripts/pack_reading_audio.py --input spokenArticles --speech variedRouteSpeech \
    --passages spokenPassage --data sourceDev --fleurs /dev/shm/songyan/fleurs \
    --dev /dev/shm/songyan/zhValidation --singapore holdoutSG --golden public_eval --out articleSpeech
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
import re
import tarfile

import pyarrow.parquet as pq
import soundfile as sf

from mine_dialogue_turns import parse_dialogue
from pack_dialogue_training import protected
from songyan_omni.data_utils import check_audio_hygiene, to_simplified
from songyan_omni.golden import load_clips
from songyan_omni.unified_batches import read_record
from validate_fleurs import REVISION, LANGS


def reservation(args):
    hold = protected(args.speech, args.data)
    for item in map(json.loads, (args.passages/"dev.jsonl").open()):
        hold.add_sample(item["text"],item["member"])
    for clip in load_clips(args.golden):
        hold.add_sample(clip.text)
    for f in args.singapore.glob("test-*.parquet"):
        for row in pq.read_table(f,columns=["answer"]).to_pylist():
            hold.add_sample(" ".join(parse_dialogue(row["answer"])[0]))
    ids = set()
    for f in [args.dev/"dev.tsv", *(args.fleurs/key/"test.tsv" for key in LANGS)]:
        for line in f.read_text().splitlines():
            uid,name,raw,norm,_,_,_ = line.split("\t")
            ids.add(uid)
            hold.add_sample(raw,name)
            hold.add_sample(norm)
    return hold, ids


def encode_sample(data, expected):
    wave,rate = sf.read(io.BytesIO(data), dtype="float32")
    if wave.shape != (expected,) or rate != 16000:
        raise ValueError("Unexpected shape or sample rate in FLEURS train")
    good, reason, _ = check_audio_hygiene(wave,min_dur=2.,max_dur=35.)
    if not good:
        return None,reason
    buf = io.BytesIO()
    sf.write(buf,wave,16000,format="FLAC",subtype="PCM_16")
    return buf.getvalue(),None


def selected(root, subset, ids, held, reserved, counts, *, numbers=False):
    lang = LANGS[subset]
    source = f"google/fleurs:{subset}/train"
    items = {}
    for i,line in enumerate((root/"train.tsv").read_text().splitlines()):
        if i not in ids:
            continue
        uid, name, raw, norm, _, n, _ = line.split("\t")
        text = to_simplified(raw.strip()) if lang == "cmn" else raw.strip()
        if uid in reserved or any(held.is_leaked(t,source,name)[0] for t in (raw,norm,text)):
            counts["held"] += 1
            continue
        # The literal CTC objective and the reader require different written forms.
        if bool(re.search("[0-9０-９]",text)) != numbers:
            counts["ordinary" if numbers else "display_form"] += 1
            continue
        mixed = lang=="cmn" and bool(re.search("[A-Za-z]{2}",text))
        items[name] = dict(id="read_"+subset+"_"+name,source=source,group="csw" if mixed else lang,
                           duration=int(n)/16000,text=text,lang=lang,is_csw=mixed,is_regional=False,
                           prompt=uid,subset=subset,source_index=i)
    with tarfile.open(root/"train.tar.gz","r|gz") as src:
        for part in src:
            name = Path(part.name).name
            if not part.isfile() or name not in items:
                continue
            yield items.pop(name),src.extractfile(part).read()
    if items:
        raise ValueError("FLEURS training index refers to absent recordings")


def pack(args):
    allow = json.loads(gzip.decompress((args.input/"approved_train.json.gz").read_bytes()))
    if (allow["source"], allow["revision"], allow["split"]) != ("google/fleurs", REVISION, "train"):
        raise ValueError("Use the isolated FLEURS training selection")
    if args.numbers:
        # These TRAIN indices were screened on both the raw and normalized
        # transcriptions before the literal model discarded written numbers.
        from songyan_omni.eval_isolator import EvalIsolator
        held = EvalIsolator.load(args.exclude)
        reserved = held.audio_ids
    else:
        held,reserved = reservation(args)
    store = args.out/"real_shards"
    store.mkdir(parents=True,exist_ok=True)
    hours = Counter()
    counts = Counter()
    with ThreadPoolExecutor(6) as pool, (args.out/"train.jsonl").open("w") as index:
        for subset in (["cmn_hans_cn"] if args.numbers else LANGS):
            rows = selected(args.input/subset,subset,set(allow["rows"][subset]),held,reserved,counts,
                            numbers=args.numbers)
            archive = store/(subset+".tar")
            with tarfile.open(archive,"w") as out:
                pending = []
                def write_one(row, result):
                    encoded,reason = result.result()
                    if reason:
                        counts[reason] += 1
                        return
                    member = f"{row['source_index']:06d}.flac"
                    info = tarfile.TarInfo(member)
                    info.size = len(encoded)
                    row.update(tar=archive.name,member=member,offset=out.offset+512,size=info.size)
                    out.addfile(info,io.BytesIO(encoded))
                    counts[row["group"]] += 1
                    hours[row["group"]] += row["duration"]/3600
                    print(json.dumps(row,separators=(",",":"),ensure_ascii=False),file=index)
                for row,data in rows:
                    pending.append((row,pool.submit(encode_sample,data,round(row["duration"]*16000))))
                    if len(pending)>=18:
                        write_one(*pending.pop(0))
                for item in pending:
                    write_one(*item)
            print("Training archive",archive,archive.stat().st_size,dict(counts),flush=True)
    records = (args.out/"train.jsonl").read_text().splitlines()
    for line in records[::97]:
        read_record(args.out,json.loads(line))
    print("Packed",len(records),{k:round(v,3)for k,v in hours.items()},(args.out/"train.jsonl").stat().st_size,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for arg in ("input","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    checks = ("speech","passages","data","fleurs","dev","singapore","golden")
    for arg in checks:
        p.add_argument("--"+arg,type=Path)
    p.add_argument("--numbers",action="store_true",
                   help="Pack only the previously isolated Mandarin train rows with written numbers")
    p.add_argument("--exclude",type=Path,help="Previously prepared exclusion index")
    args = p.parse_args()
    if args.numbers and not args.exclude:
        p.error("Supply the exclusion index for the approved training split")
    if not args.numbers and not all(getattr(args,k) for k in checks):
        p.error("Supply the reservation inputs when packing literal readings")
    pack(args)
