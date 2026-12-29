#!/usr/bin/env python3
"""Pack pre-screened, adjacent LibriSpeech utterances and mix them into the speech training stream.

Usage: python scripts/prepare_read_speech.py --books books --base pairedWild --out pairedBooks \
  --splits 100 360 --share .60
"""
import argparse
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
import soundfile as sf

from songyan_omni.eval_isolator import normalize_for_isolation


def chapters(source,split):
    import pyarrow.parquet as pq
    selection=json.loads(gzip.decompress((source/f"book_train_{split}.json.gz").read_bytes()))
    if selection["repository"]!="openslr/librispeech_asr" or selection["subset"]!=f"clean/train.{split}":
        raise ValueError("Use a training partition from OpenSLR 12")
    allowed=selection["selection"].copy()
    for file in sorted((source/selection["subset"]).glob("*.parquet")):
        chunk=pq.ParquetFile(file)
        for batch in chunk.iter_batches(batch_size=128,columns=["id","text","audio"]):
            for row in batch.to_pylist():
                uid=row["id"]
                if uid not in allowed:
                    continue
                join=allowed.pop(uid)
                audio=row["audio"]["bytes"]
                wave,sr=sf.read(io.BytesIO(audio),dtype="int16")
                if sr!=16000 or wave.ndim!=1 or not .30<=len(wave)/sr<=34:
                    raise ValueError(f"Invalid training audio in {uid}")
                yield uid,wave,row["text"].strip(),bool(join)
    if allowed:
        raise ValueError(f"Missing {len(allowed)} selected recordings")


def passages(parts,limit):
    group=[]
    length=0
    for uid,wave,text,join in parts:
        name,order=uid.rsplit("-",1)
        if group:
            last,j=group[-1][0].rsplit("-",1)
            if name!=last or int(order)!=int(j)+1 or not join or length+len(wave)>limit:
                yield group
                group=[]
                length=0
        group.append((uid,wave,text))
        length+=len(wave)
    if group:
        yield group


def add_readings(books,folder,split,held,f,report):
    archive=f"libri_train_{split}.tar"
    group="book_en"
    source=f"openslr/librispeech_asr:train.{split}"
    totals=Counter()
    with tarfile.open(folder/archive,"w",format=tarfile.GNU_FORMAT) as pack:
        for parts in passages(chapters(books,split),34*16000):
            text=" ".join(p[2] for p in parts)
            if normalize_for_isolation(text) in held:
                totals["held"]+=1
                continue
            wave=np.concatenate([p[1]for p in parts])
            length=len(wave)/16000
            uid=parts[0][0]
            buf=io.BytesIO()
            sf.write(buf,wave,16000,format="FLAC",subtype="PCM_16")
            info=tarfile.TarInfo(uid+".flac")
            # The FLAC encoder can leave the cursor in the header after updating metadata.
            info.size=buf.getbuffer().nbytes
            buf.seek(0)
            start=pack.offset+512
            pack.addfile(info,buf)
            row=dict(tar=archive,member=info.name,id=uid,group=group,lang="en",is_csw=False,
                     is_regional=False,source=source,text=text,duration=length,size=info.size,offset=start,
                     recordings=[p[0]for p in parts])
            print(json.dumps(row,separators=(",",":")),file=f)
            totals.update(samples=len(parts),passages=1,seconds=length,long=int(length>=18.),
                          words=len(text.split()),connected=int(len(parts)>1))
    from songyan_omni.unified_batches import read_record
    with (folder.parent/"train.jsonl").open() as check:
        # Flush the appended block before exercising the normal random access reader.
        f.flush()
        for idx,line in enumerate(check):
            if not idx%256:
                sample=json.loads(line)
                if sample["tar"]==archive:
                    read_record(folder.parent,sample)
    read_record(folder.parent,row)
    for field,key,value in [("counts",source,totals["passages"]),("groups",group,totals["passages"]),
                             ("hours",group,totals["seconds"]/3600),("shards",archive,totals["passages"])]:
        report[field][key]=report[field].get(key,0)+value
    print("Training",split,totals,"hours",round(totals["seconds"]/3600,3),flush=True)


def prepare(args):
    dst=args.out/"real_shards"
    dst.mkdir(parents=True)
    report=json.loads((args.base/"speech.json").read_text())
    for file in (args.base/"real_shards").glob("*.tar"):
        (dst/file.name).symlink_to(file.resolve(strict=True))
    for name in ("dev.jsonl","train.jsonl"):
        shutil.copyfile(args.base/name,args.out/name)
    held={normalize_for_isolation(json.loads(row)["text"]) for row in (args.out/"dev.jsonl").open()}
    with (args.out/"train.jsonl").open("a") as f:
        for split in args.splits:
            add_readings(args.books,dst,split,held,f,report)
    share=report["weights"]["en"]
    report["weights"]["en"]=share*(1.-args.share)
    report["weights"]["book_en"]=share*args.share
    (args.out/"speech.json").write_text(json.dumps(report,indent=2))
    print(report["hours"],"groups",report["groups"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("books","base","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--splits",nargs="+",choices=("100","360"),default=["100","360"])
    p.add_argument("--share",type=float,default=.60)
    prepare(p.parse_args())
