#!/usr/bin/env python3
"""Repack just the indexed training recordings into independently recoverable tar files.

Usage: python scripts/pack_training_backup.py --input courseSpeech --out trainingBackup/courseSpeech
   or: python scripts/pack_training_backup.py --experiment lectureTransfer --eligible eligible.jsonl.gz --out trainingBackup
   or: python scripts/pack_training_backup.py --acoustic-bank roomBank17 --out recovery/training/channel
   or: python scripts/pack_training_backup.py --restore recovery --out recovered
   or: python scripts/pack_training_backup.py --restore-keys recovery/training/key_contrast --out work
   or: python scripts/pack_training_backup.py --restore-reader recovery/experiments/bilingualReader \
       --reader-source q06 --out recovered/bilingualReader
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from collections import Counter
import gzip
import io
import json
import re
import shutil
from pathlib import Path
import tarfile

from songyan_omni.eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from songyan_omni.unified_batches import read_record


def require_training(row):
    if (is_blacklisted_source(row["source"]) or uses_qwen_asr_transcript(row)
            or row.get("val_bucket") or row.get("is_synth")):
        raise ValueError("Expected an isolated training recording")


def packed_records(archive, selection):
    """Restore a subset without a second copy of the original audio."""
    for name, names in selection.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Expected a packed training pool")
        root = archive/name
        allowed = set(names)
        for filename in allowed:
            if not re.fullmatch(r"train_[0-9]+\.tar", filename) or not (root/"real_shards"/filename).is_file():
                raise ValueError(f"Restore the selected training shard {name}/{filename}")
        checked = set()
        with gzip.open(root/"train.jsonl.gz", "rt") as source:
            for row in map(json.loads, source):
                if row["tar"] not in allowed:
                    continue
                require_training(row)
                if row["tar"] not in checked:
                    read_record(root, row)
                    checked.add(row["tar"])
                yield root, row


def pack(root, out, *, selection=None):
    store = out/"real_shards"
    store.mkdir(parents=True,exist_ok=True)
    pending = out/"train.jsonl.gz.partial"
    counts = Counter()
    hours = 0.
    archive = None
    with ExitStack() as stack, (root/"train.jsonl").open() as src, pending.open("wb") as raw, \
            gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as dest:
        inputs = {}
        segment = 0
        rows = (r for i,r in enumerate(map(json.loads,src)) if selection is None or i in selection)
        for index,row in enumerate(rows):
            require_training(row)
            if row["tar"] not in inputs:
                inputs[row["tar"]] = stack.enter_context((root/"real_shards"/row["tar"]).open("rb"))
            f = inputs[row["tar"]]
            f.seek(row["offset"])
            data = f.read(row["size"])
            if len(data)!=row["size"]:
                raise ValueError("Source archive ended before the selected training recording")
            if archive is None or archive.offset+len(data)+16384 > 24<<20:
                if archive is not None:
                    archive.close()
                name = f"train_{segment:04d}.tar"
                archive = stack.enter_context(tarfile.open(store/name,"w",format=tarfile.USTAR_FORMAT))
                segment += 1
                first = True
            member = f"{index:07d}"+Path(row["member"]).suffix
            info = tarfile.TarInfo(member)
            info.size = len(data)
            row.update(tar=name,member=member,offset=archive.offset+512)
            archive.addfile(info,io.BytesIO(data))
            if first:
                archive.fileobj.flush()
                read_record(out,row)
                first = False
            dest.write((json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n").encode())
            hours += row["duration"]/3600
            counts[name] += 1
    table = [((store/k).stat().st_size,n) for k,n in counts.items()]
    pending.replace(out/"train.jsonl.gz")
    print("Packed train",root,segment,"shards",sum(counts.values()),"clips",round(hours,3),
          "hours",sum(size for size,n in table),"bytes","index",(out/"train.jsonl.gz").stat().st_size,flush=True)


def experiment_backup(experiment, eligible, out):
    """Preserve training order after leaving out non-training members of shared source tars."""
    from select_training_speech import selected_ids
    from train_switch_density import setup

    cfg = setup(experiment)
    allowed = selected_ids(eligible)
    index = {}
    with gzip.open(cfg.selected/"selected.jsonl.gz", "rt") as original:
        for key, i, group in map(json.loads, original):
            index.setdefault(key, {})[i] = group
    metadata = out/"expandedSpeech"
    metadata.mkdir(parents=True, exist_ok=True)
    chosen = {}
    with gzip.open(metadata/"selected.jsonl.gz", "wt") as output:
        for key, pool in index.items():
            parent = getattr(cfg, key)
            keep = set()
            with (parent/"train.jsonl").open() as records:
                for i, line in enumerate(records):
                    if i not in pool:
                        continue
                    r = json.loads(line)
                    if (r["source"], r["id"]) not in allowed:
                        continue
                    # Article audio already has a separate complete archive.
                    new_index = i if key == "articles" else len(keep)
                    print(json.dumps([key,new_index,pool[i]],separators=(",",":")),file=output)
                    keep.add(i)
            if key != "articles":
                chosen[parent] = keep
    with gzip.open(cfg.switch_additions,"rt") as source, gzip.open(metadata/"switches.jsonl.gz","wt") as dest:
        for line in source:
            source_id, item_id, *_ = json.loads(line)
            if (source_id,item_id) in allowed:
                dest.write(line)
    weights = json.loads((cfg.speech/"speech.json").read_text())["weights"]
    for parent, rows in chosen.items():
        pack(parent, out/parent.name, selection=rows)
    # Calibration uses the original sampling weights, never a validation manifest.
    with gzip.open(out/cfg.speech.name/"train.jsonl.gz","rt") as f:
        counts = Counter(r["group"] for r in map(json.loads,f))
    (metadata/"speech.json").write_text(json.dumps(dict(weights=weights,counts=counts)))


def restore_corpus(archive, out):
    """Keep audio in its packed shards and expand only the seek table."""
    out.mkdir()
    (out/"real_shards").symlink_to((archive/"real_shards").resolve(strict=True), target_is_directory=True)
    with gzip.open(archive/"train.jsonl.gz", "rb") as source, (out/"train.jsonl").open("xb") as dest:
        shutil.copyfileobj(source, dest)


def restore_keys(archive, out):
    """Restore text windows and spoken references without any search predictions."""
    text = out/"reviewText"
    text.mkdir(parents=True)
    for source in ("keyboard", "article"):
        with tarfile.open(archive/(source+".tar.gz")) as tar:
            for member in tar:
                path = Path(member.name)
                if (not member.isfile() or path.parent != Path("reviewText") or
                        not (path.name == source+".json" or path.match(source+"_[0-9][0-9].u16"))):
                    raise ValueError(f"Unexpected training window file: {member.name}")
                with tar.extractfile(member) as src, (text/path.name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    labels = out/"keyboardChoices9"
    labels.mkdir()
    with gzip.open(archive/"screened_training_labels.jsonl.gz", "rb") as src, (labels/"groups.jsonl").open("xb") as dst:
        shutil.copyfileobj(src, dst)


def restore_channels(training, runs, out):
    # Both the original bank and the smaller training-only copy have the same
    # ordered subset. Resume each run under the directory name in its schedule.
    if not (training/"channel"/"training.pt").is_file():
        return
    names = set()
    for path in runs.rglob("config.json"):
        bank = json.loads(path.read_text()).get("acoustic_bank")
        if bank:
            names.add(Path(bank).name)
    for name in names:
        (out/name).symlink_to(training/"channel", target_is_directory=True)


def restore_audio(backup, out, *, reader_source=None):
    """Recreate the training paths, keeping the original recording and batch order.

    The upstream acoustic weights and keyboard still use their experiment paths.
    Run from the training workspace after restoring those models separately.
    """
    backup = backup.resolve()
    training = backup/"training"
    packed = training/"packed"
    runs = backup/"experiments"
    experiment = json.loads((runs/"lectureTransfer"/"config.json").read_text())
    reader = json.loads((runs/"bilingualReader"/"recipe.json").read_text())
    out = out.resolve()
    out.mkdir(parents=True)
    restore_channels(training, runs, out)
    folders = {}
    for index in sorted(packed.glob("*/train.jsonl.gz")):
        name = index.parent.name
        restore_corpus(index.parent, out/name)
        folders[name] = str(out/name)

    # The compact training selection uses new offsets, whereas the longer
    # Mandarin recordings still refer to their original ordered speaker rows.
    selection = packed/"expandedSpeech"
    expanded = out/"expandedSpeech"
    expanded.mkdir()
    for path in (runs/"expandedSpeech"/"eligible.jsonl.gz", selection/"replies.jsonl.gz",
                 selection/"exchanges.jsonl.gz"):
        (expanded/path.name).symlink_to(path.resolve(strict=True))
    for key in ("speech", "articles", "wild", "passages"):
        experiment[key] = folders[Path(experiment[key]).name]
    experiment["supplements"] = [folders[Path(name).name] for name in experiment["supplements"]]
    experiment["selected"] = str(selection)
    experiment["switch_additions"] = str(selection/"switches.jsonl.gz")
    shutil.copyfile(selection/"speech.json", Path(experiment["speech"])/"speech.json")
    (out/"lectureTransfer").mkdir()
    (out/"lectureTransfer"/"config.json").write_text(json.dumps(experiment, indent=2))
    for key in ("speech", "articles", "aishell", "thchs"):
        reader[key] = folders[Path(reader[key]).name]
    reader["rows"] = str((training/"conversation"/"long_route_rows.jsonl.gz").resolve(strict=True))
    restore_reader(runs/"bilingualReader", out/"bilingualReader", reader_source, recipe=reader)
    print("Recovered training corpora", len(folders), "under", out, flush=True)


def restore_reader(archive, target, reader_source, *, recipe=None):
    """Recover only the inference matrices when no training audio is needed."""
    reader = recipe if recipe is not None else json.loads((archive/"recipe.json").read_text())
    if reader_source:
        reader["source"] = str(reader_source.resolve(strict=True))
    target.mkdir(parents=True)
    (target/"recipe.json").write_text(json.dumps(reader))
    (target/"matrices").mkdir()
    with tarfile.open(archive/"matrices.tar") as tar:
        for member in tar:
            path = Path(member.name)
            if not member.isfile() or path.parent != Path("matrices") or path.suffix != ".pt":
                raise ValueError(f"Unexpected projection file: {member.name}")
            with tar.extractfile(member) as source, (target/path).open("xb") as dest:
                shutil.copyfileobj(source, dest)
    print("Restored Mandarin projections", target, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input",type=Path)
    mode.add_argument("--restore", type=Path, help="Downloaded recovery tree containing training and experiments")
    mode.add_argument("--restore-reader", type=Path, help="Mandarin recipe and calibrated weights only")
    mode.add_argument("--restore-keys", type=Path, help="Training windows and transcripts in training/key_contrast")
    mode.add_argument("--experiment",type=Path)
    mode.add_argument("--acoustic-bank", type=Path, help="Pack training rooms and background sounds")
    p.add_argument("--reader-source",type=Path,help="Local initialization directory for the Mandarin reader after restore")
    p.add_argument("--eligible",type=Path)
    p.add_argument("--out",type=Path,required=True)
    opts = p.parse_args()
    if bool(opts.experiment) != bool(opts.eligible):
        p.error("Provide both --experiment and --eligible to repack a filtered training selection")
    if opts.reader_source and not (opts.restore or opts.restore_reader):
        p.error("--reader-source applies to --restore or --restore-reader")
    if opts.restore_reader:
        restore_reader(opts.restore_reader, opts.out, opts.reader_source)
    elif opts.restore:
        restore_audio(opts.restore,opts.out,reader_source=opts.reader_source)
    elif opts.restore_keys:
        restore_keys(opts.restore_keys, opts.out)
    elif opts.acoustic_bank:
        from songyan_omni.acoustic_channel import MobileChannel
        MobileChannel.pack_training(opts.acoustic_bank, opts.out)
    elif opts.experiment:
        experiment_backup(opts.experiment,opts.eligible,opts.out)
    else:
        pack(opts.input,opts.out)
