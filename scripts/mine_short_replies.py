#!/usr/bin/env python3
"""Extract short, verified utterances from the screened training recordings.

Usage: python scripts/mine_short_replies.py --experiment lectureTransfer --reader bilingualReader \
    --teacher experts/FireRed2 --eligible expandedSpeech/eligible.jsonl.gz --data sourceDev \
    --dev zhValidation --fleurs fleurs --golden public_eval --singapore holdoutSG --meeting meetingOnly \
    --reserved-evaluations reserved --out shortReplies.jsonl.gz
       python scripts/mine_short_replies.py --propose-from reviewAudio --max-units 3 \
    --teacher FireRedASR2-AED --out candidates.jsonl.gz
Add --books bookSpeech for short words from the English training readers.
Proposals from packed recordings exclude the held parents but still need
text isolation before training. Keep the evaluation references off the GPU.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
import re
from time import monotonic

import torch

from mine_dialogue_turns import aligned_pauses, batches
from mine_spoken_switches import quality, render
from select_training_speech import held_out, selected_ids
from songyan_omni.aed_transfer import AedGuide
from songyan_omni.data_utils import check_audio_hygiene
from songyan_omni.mandarin import DISCOURSE_MARKERS as MARKERS, caption_units as tokenize
from songyan_omni.unified_batches import read_record
from train_mandarin_reader import dataset
from train_switch_density import setup


def short_spans(tokens, edges, cuts, *, switches=False, max_units=18, english=False):
    # An unpunctuated caption needs a deeper acoustic gap to justify a cut.
    positions = [i for i, (_, noise) in sorted(cuts.items())
                 if noise < (.12 if i in edges else .025)]
    candidates = []
    for k, a in enumerate(positions):
        for b in positions[k+1:]:
            if b-a > max_units:
                break
            lo, left = cuts[a]
            hi, right = cuts[b]
            length = hi-lo
            if not 6400 <= length <= 64000 or (a == 0 and b == len(tokens)):
                continue
            span = tokens[a:b]
            han = sum(len(z) == 1 and "\u3400" <= z <= "\u9fff" for z in span)
            en = sum(bool(re.fullmatch("[a-z]+(?:'[a-z]+)*", z)) for z in span)
            if han+en != len(span) or bool(en) != (switches or english) or (english and han):
                continue
            if b-a == 1 and a not in edges and b not in edges:
                if not english or max(left, right) > .008:
                    continue
            if not .7 <= (b-a)*16000/length <= 9.5:
                continue
            marked = not MARKERS.isdisjoint(span)
            rank = 3*marked+(a in edges)+(b in edges)-4*(left+right)
            # Prefer intact short replies. For ordinary speech, keep enough context.
            rank += min(b-a, 5)*.08 if not marked else -.1*(b-a)
            if switches:
                # Prefer a whole change of language to an overlapping English fragment.
                rank = 4*bool(han)+(a in edges)+(b in edges)-4*(left+right)+.1*min(b-a, 6)
            if english:
                rank = 3*(b-a == 1)+(a in edges)+(b in edges)-4*(left+right)
            candidates.append((rank, a, b))
    occupied = set()
    for _, a, b in sorted(candidates, reverse=True):
        if occupied.isdisjoint(range(a, b)):
            occupied.update(range(a, b))
            yield cuts[a][0], cuts[b][0], render(tokens[a:b])


def recordings(args):
    if args.books:
        from prepare_long_aed import training_readers
        cfg = json.loads((args.propose_from/"training.json").read_text())
        training = training_readers(Path(cfg["packed"]).parent, args.books)
    elif args.propose_from:
        from select_verified_switches import inputs
        from train_mandarin_reader import packed_recordings
        root, selection, approved = inputs(args.propose_from)
        training = packed_recordings(root, selection, approved)
    elif args.switches:
        from train_bilingual_transfer import AudioBatches
        approved = selected_ids(args.eligible)
        pools = AudioBatches(setup(args.experiment)).samples
        training = ((r["duration"], [(root, r)]) for name in ("switch", "en")
                    for root, r in pools[name] if (r["source"], r["id"]) in approved)
    else:
        training = dataset(args.reader, args.experiment, True, extended=True, eligible=selected_ids(args.eligible))
    items = {}
    for seconds, clips in training:
        if not 4 <= seconds <= 34 or len(clips) != 1:
            continue
        root, r = clips[0]
        if not args.books and r["source"].startswith(("openslr/", "changelinglab/", "google/fleurs", "fsicoli/")):
            continue
        tokens, edges = tokenize(r["text"])
        boundaries = sorted(edges)
        brief = any(b-a <= 3 for a,b in zip(boundaries, boundaries[1:]))
        if args.focus and MARKERS.isdisjoint(tokens) and not brief:
            continue
        if len(tokens) >= 5:
            items[r["source"], r["id"]] = (root, r, tokens, edges)
    rows = list(items.values())
    random.Random(83271).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    print("Recordings", len(rows), "marked", sum(not MARKERS.isdisjoint(t) for _, _, t, _ in rows), flush=True)
    return sorted(rows, key=lambda z: z[1]["duration"])


def candidates(teacher, args, held, counts):
    with ThreadPoolExecutor(4) as pool:
        for batch in batches(recordings(args), args.batch):
            waves = list(pool.map(lambda x: read_record(*x[:2]), batch))
            for i, cuts in aligned_pauses(teacher, waves, [r[2] for r in batch], counts):
                _, row, tokens, edges = batch[i]
                for start, end, text in short_spans(tokens, edges, cuts, switches=args.switches,
                                                   max_units=args.max_units, english=bool(args.books)):
                    if held is not None and held.is_leaked(text, row["source"], row["id"])[0]:
                        counts["reserved"] += 1
                        continue
                    wave = waves[i][start:end]
                    if not check_audio_hygiene(wave)[0]:
                        counts["signal"] += 1
                        continue
                    yield wave, dict(source=row["source"], id=row["id"], start=start, end=end, text=text)
            counts["processed"] += len(batch)


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.14)
    held = None if args.propose_from else held_out(args, setup(args.experiment))
    counts, frequency = Counter(), Counter()
    teacher = AedGuide(args.teacher, torch.device("cuda"))
    begin = monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".pending")
    with gzip.open(tmp, "wt", compresslevel=5) as out:
        for i, batch in enumerate(batches(candidates(teacher, args, held, counts), 2*args.batch)):
            for row in quality(teacher, batch):
                text = row["text"]
                # Keep the original words, even if the teacher prefers a different spelling.
                if row["accuracy"] < .8 or row["nll"] > .65 or row["edge"] > 2.4 or row["eos"] > 1.6:
                    counts["disagreement"] += 1
                    continue
                if frequency[text] >= 32:
                    counts["common"] += 1
                    continue
                frequency[text] += 1
                counts["kept"] += 1
                counts["marked"] += int(not MARKERS.isdisjoint(text))
                counts["very_short"] += int(len(text) <= 2)
                if args.switches or args.books:
                    counts["en" if text.isascii() else "csw"] += 1
                counts["samples"] += row["end"]-row["start"]
                print(json.dumps(row, ensure_ascii=False, separators=(",",":")), file=out)
            if i % 50 == 0:
                print("Checked", dict(counts), "seconds", round(monotonic()-begin, 1), flush=True)
    if not counts["kept"]:
        raise ValueError("No complete short utterances survived acoustic review")
    tmp.replace(args.out)
    print("Proposals" if args.propose_from else "Short replies", dict(counts),
          "texts", len(frequency), "bytes", args.out.stat().st_size,
          "hours", round(counts["samples"]/57600000, 2), "peak GiB",
          round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--propose-from", type=Path, help="Build candidates from a packed training panel")
    p.add_argument("--books", type=Path, help="Use the isolated English training readers")
    p.add_argument("--max-units", type=int, choices=range(1,19), default=18)
    full = ("reader", "experiment", "eligible", "data", "dev", "fleurs", "golden",
            "singapore", "meeting", "reserved-evaluations")
    for key in (*full, "teacher", "out"):
        p.add_argument("--"+key, type=Path, required=key not in full)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--limit", type=int)
    p.add_argument("--focus", action="store_true", help="Use captions with short turns or discourse markers")
    p.add_argument("--switches", action="store_true", help="Select mixed phrases and English controls instead of Mandarin")
    opts = p.parse_args()
    if opts.books and (not opts.propose_from or opts.switches):
        p.error("--books uses --propose-from and its own English selection")
    if not opts.propose_from:
        missing = ["--"+key for key in full if not getattr(opts, key.replace("-", "_"))]
        if missing:
            p.error("Full screening requires " + ", ".join(missing))
    run(opts)
