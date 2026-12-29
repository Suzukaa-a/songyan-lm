#!/usr/bin/env python3
"""Score continuous AISHELL-4 test speech, whole and at annotated utterance boundaries.

Usage: python scripts/validate_meeting_duration.py --data meetingOnly --model styleRouteM \
    --native nativePaired --review extended --name paired

Use the first recorded channel without source separation. The segmented score is a
diagnostic with known timestamps. Only the whole-recording score is deployable.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import unicodedata

import soundfile as sf

from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from validate_fleurs import summarize


def turns(path):
    data = path.read_bytes()
    source = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    pattern = (r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([0-9.eE+-]+)\s*'
               r'xmax\s*=\s*([0-9.eE+-]+)\s*text\s*=\s*"((?:[^"]|"")*)"')
    rows = []
    for i, tier in enumerate(re.split(r'item\s*\[\d+\]:', source)[1:]):
        if 'IntervalTier' not in tier:
            continue
        intervals = re.findall(pattern, tier)
        expected = re.search(r'intervals:\s*size\s*=\s*(\d+)', tier)
        if not expected or len(intervals) != int(expected[1]):
            raise ValueError("Incomplete meeting intervals")
        for a, b, text in intervals:
            t = unicodedata.normalize("NFKC", text.replace('""', '"')).strip()
            if t:
                rows.append((round(float(a)*16000), round(float(b)*16000), i, t))
    if not rows:
        raise ValueError("No speech in the annotation")
    return sorted(rows)


def windows(rows, end, low=22, high=35):
    """Group whole turns without joining nonadjacent audio or dropping a word in between."""
    current = []
    previous = 0
    for j, (a, b, speaker, text) in enumerate(rows):
        following = rows[j+1][0] if j+1 < len(rows) else end
        # Any overlap or unresolved speech is a boundary for both neighbouring windows.
        left = a - min(2400, (a-previous)//2)
        right = b + min(2400, (following-b)//2)
        invalid = (a < previous or b > following or b <= a or re.search(r'[<>\[\]#*(){}]', text)
                   or not tokenize_for_mer(text, lang="cmn"))
        if invalid or a-previous > 2*16000 or (current and right-current[0][0] > high*16000):
            current = []
        previous = max(previous, b)
        if invalid:
            continue
        current.append((left, right, speaker, text, a, b))
        size = right-current[0][0]
        if low*16000 <= size <= high*16000:
            # Pick the nearest annotated gap to the middle; both halves hear
            # exactly the same samples as the continuous condition, in order.
            gaps = [(u[-1]+v[-2])//2 for u, v in zip(current, current[1:]) if v[-2]-u[-1] >= 1280]
            begin = current[0][0]
            middle = min(gaps, key=lambda g: abs(2*g-begin-right), default=None)
            if middle is not None and min(middle-begin, right-middle) < 6*16000:
                middle = None
            yield begin, right, middle, " ".join(x[3] for x in current), len({x[2] for x in current})
            current = []


def recordings(root):
    files = sorted(root.glob("*.textgrid"))
    if not files or len(files) != len(list(root.glob("*.wav"))):
        raise ValueError("Expected matched first-channel waveforms and TextGrid annotations")
    items = []
    for group, path in enumerate(files):
        with sf.SoundFile(path.with_suffix(".wav")) as f:
            if f.samplerate != 16000 or f.channels != 1:
                raise ValueError("Expected a 16 kHz single-channel waveform")
            for a, b, mid, text, count in windows(turns(path), len(f)):
                f.seek(a)
                wave = f.read(b-a, dtype="float32")
                items.append((group, wave, mid-a if mid else None, text, count))
    print("Meeting windows", len(files), len(items), "single", sum(n == 1 for *_, n in items),
          "paired", sum(t is not None for _, _, t, _, _ in items),
          "hours", round(sum(len(x[1]) for x in items)/57_600_000, 3), flush=True)
    return items


def describe(rows):
    for key, group in [("all", rows), ("single", [r for r in rows if r["speakers"] == 1]),
                       ("paired", [r for r in rows if "split" in r])]:
        if not group:
            continue
        fields = ("mer", "split", "gap") if key == "paired" else ("mer",)
        for field in fields:
            print("Meeting", key, field, summarize(group, field), flush=True)


def evaluate(args):
    items = recordings(args.data)
    if args.inspect:
        return
    work = []
    for i, (_, wave, t, _, _) in enumerate(items):
        work.append((i, 0, wave))
        if t is not None and not args.whole_only:
            work.extend(((i, 1, wave[:t]), (i, 2, wave[t:])))
    work.sort(key=lambda row: -len(row[-1]))
    cases = [(w, "", "cmn", "meeting") for _, _, w in work]
    if args.reference:
        import torch
        from validate_spontaneous_switches import reference
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        pred = reference(args.reference, cases, args.batch, official=True)
    else:
        from compare_acoustic_paths import native_texts
        _, pred = native_texts(args, args.model.resolve(), cases, review=args.review)
    outputs = {(i, part): guess for (i, part, _), guess in zip(work, pred, strict=True)}
    rows = []
    for i, (meeting, wave, t, text, count) in enumerate(items):
        def score(guess):
            return 100*compute_normalized_mer(text, guess, lang="cmn")
        r = dict(uid=meeting, speakers=count, samples=len(wave), mer=score(outputs[i, 0]))
        if t is not None and not args.whole_only:
            r["split"] = score(outputs[i, 1]+" "+outputs[i, 2])
            r["gap"] = r["mer"]-r["split"]
        rows.append(r)
    (args.data/(args.name+".json")).write_text(json.dumps(rows))
    describe(rows)


def compare(paths):
    rows, other = [json.loads(p.read_text()) for p in paths]
    for a, b in zip(rows, other, strict=True):
        if any(a[k] != b[k] for k in ("uid", "speakers", "samples")):
            raise ValueError("Different meeting windows")
        for k in ("mer", "split", "gap"):
            if k in a:
                a[k] -= b[k]
    describe(rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--model", type=Path)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--compare", nargs=2, type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--name")
    p.add_argument("--whole-only", action="store_true", help="Skip the diagnostic split at known silences")
    p.add_argument("--review", choices=("adaptive", "extended"), default="adaptive")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--memory-fraction", type=float, default=.10)
    p.set_defaults(ctc_width=12, lm_weight=.1, lm_bonus=8., speech_lm=False, ctc_gap=2.)
    args = p.parse_args()
    if args.compare:
        compare(args.compare)
    elif args.inspect or (args.name and (args.reference or args.native)):
        evaluate(args)
    else:
        p.error("Specify a run name and either an acoustic reference or a native runtime")

