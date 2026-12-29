#!/usr/bin/env python3
"""Compare native speech and official references on uncut FLEURS test recordings.

Usage: python scripts/validate_fleurs.py --data /dev/shm/songyan/fleurs --fetch
       python scripts/validate_fleurs.py --data DIR --audit --typing typing_fixed \
           --source-tokenizer artifacts/v10/tokenizer_v10.json --training readSpeech/train.jsonl
       python scripts/validate_fleurs.py --data DIR --native nativeSustained --model styleRouteM
       python scripts/validate_fleurs.py --data DIR --reference experts/reference06

Google FLEURS (CC BY 4.0), https://huggingface.co/datasets/google/fleurs
This is Songyan's equal-utterance MER with raw source text, not the FLEURS leaderboard WER.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import gzip
import json
from pathlib import Path
import re
import tarfile
from time import monotonic
import unicodedata

import numpy as np
import requests
import soundfile as sf

from songyan_omni.data_utils import compute_normalized_mer

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGS = {"cmn_hans_cn": "cmn", "en_us": "en"}


def fetch(root, subset):
    base = "https://huggingface.co/datasets/google/fleurs/resolve/" + REVISION
    out = root / subset
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("test.tsv", "audio/test.tar.gz"):
        path = out / Path(suffix).name
        if path.is_file():
            continue
        tmp = path.with_suffix(".partial")
        with requests.get(f"{base}/data/{subset}/{suffix}", stream=True, timeout=(20, 75)) as r:
            if not r.ok:
                raise OSError(f"{subset} {suffix} HTTP {r.status_code}")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            if "Content-Length" in r.headers and tmp.stat().st_size != int(r.headers["Content-Length"]):
                raise OSError(f"Incomplete download of {suffix}")
        tmp.replace(path)
        print("Received", subset, path.name, path.stat().st_size, flush=True)


def entries(folder):
    files = {}
    for line in (folder/"test.tsv").read_text().splitlines():
        uid, name, raw, _, _, samples, _ = line.split("\t")
        if name in files:
            raise ValueError(f"Repeated recording name in {folder.name}")
        files[name] = uid, raw, int(samples)
    return files


def recordings(root, excluded):
    for subset, lang in LANGS.items():
        folder = root / subset
        files = entries(folder)
        with tarfile.open(folder/"test.tar.gz", "r|gz") as archive:
            for item in archive:
                if not item.isfile():
                    continue
                name = Path(item.name).name
                uid, raw, samples = files.pop(name)
                if (subset, uid) in excluded:
                    continue
                w, rate = sf.read(BytesIO(archive.extractfile(item).read()), dtype="float32")
                if rate != 16000 or w.ndim != 1 or samples != len(w):
                    raise ValueError(f"Unexpected audio format in {subset} {rate} {w.shape} {samples}")
                yield (w, raw, lang, subset), uid, name
        if files:
            raise ValueError(f"Missing {len(files)} recordings from {subset}")


def download(root):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda code: fetch(root, code), LANGS))
    sizes = defaultdict(list)
    for (wave, _, lang, _), _, _ in recordings(root, set()):
        sizes[lang].append(len(wave)/16000)
    for lang, seconds in sizes.items():
        print("Verified uncut", lang, len(seconds), round(sum(seconds)/3600, 3),
              "hours", np.histogram(seconds, bins=[0, 8, 15, 22, np.inf])[0].tolist())


def comparison_text(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def audit(args):
    from audit_typing_context import training
    from songyan_omni.tokenizer import SongyanUnifiedTokenizer

    keys = defaultdict(set)
    for subset in LANGS:
        for uid, raw, _ in entries(args.data/subset).values():
            keys[comparison_text(raw)].add((subset, uid))
    matched = set()

    def check(label, texts):
        before = len(matched)
        n = 0
        for n, s in enumerate(texts, 1):
            match = keys.get(comparison_text(s))
            if match:
                matched.update(match)
        print("Audited", label, n, "new matches", len(matched)-before, flush=True)

    for path in args.training:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            check(str(path), (json.loads(row)["text"] for row in f))
    tok = SongyanUnifiedTokenizer.load(args.source_tokenizer)
    check("keyboard", training(args.typing, tok, None))
    (args.data/"excluded.json").write_text(json.dumps(sorted(matched)))
    print("Excluded prompts", Counter(lang for lang, _ in matched), flush=True)


def summarize(rows, key):
    # Group repeated readings of the same prompt in paired resamples.
    weights = defaultdict(lambda: [0., 0.])
    for row in rows:
        weights[row["uid"]][0] += row[key]
        weights[row["uid"]][1] += 1.
    pairs = np.array(list(weights.values()))
    rng = np.random.default_rng(76864)
    sums = pairs[rng.integers(len(pairs), size=(2500, len(pairs)))].sum(axis=1)
    ci = np.quantile(sums[:, 0]/sums[:, 1], [.025, .975])
    v = pairs.sum(axis=0)
    return [len(rows), len(weights), round(v[0]/v[1], 3), np.round(ci, 3).tolist()]


def describe(records, key):
    for lang in LANGS.values():
        rows = [r for r in records if r["lang"] == lang]
        for label, part in (
            ("all", rows),
            ("0-8", [r for r in rows if r["samples"] < 8*16000]),
            ("8-15", [r for r in rows if 8*16000 <= r["samples"] < 15*16000]),
            ("15-22", [r for r in rows if 15*16000 <= r["samples"] < 22*16000]),
            ("22+", [r for r in rows if r["samples"] >= 22*16000]),
            ("15+", [r for r in rows if r["samples"] >= 15*16000]),
            ("15+ without digits", [r for r in rows if r["samples"] >= 15*16000 and not r["digits"]]),
        ):
            if part:
                print(key, lang, label, summarize(part, key), flush=True)
        # Alternate speakers of the same sentence control content, not speaker identity.
        repeated = defaultdict(list)
        for row in rows:
            repeated[row["uid"]].append(row)
        diff = []
        for uid, readings in repeated.items():
            readings.sort(key=lambda r: r["samples"])
            first, last = readings[0], readings[-1]
            if last["samples"] - first["samples"] >= 32000:
                diff.append({"uid": uid, key: last[key] - first[key]})
        if diff:
            print(key, lang, "longest minus shortest on same prompt", summarize(diff, key))


def compare(paths):
    a, b = (json.loads(path.read_text()) for path in paths)
    if a.keys() != b.keys():
        raise ValueError("Recording sets differ")
    for k, v in a.items():
        v["delta"] = v["mer"] - b[k]["mer"]
    describe(list(a.values()), "delta")


def evaluate(args):
    excluded = set() if args.full_test else set(map(tuple, json.loads((args.data/"excluded.json").read_text())))
    items = sorted(recordings(args.data, excluded), key=lambda v: -len(v[0][0]))
    cases = [v[0] for v in items]
    print("Uncut", len(items), Counter(v[2] for v in cases), flush=True)
    start = monotonic()
    if args.reference:
        import torch
        from eval_unified_asr import external_model
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        run = external_model(str(args.reference), args.batch, beam=1)
        answers = []
        with torch.inference_mode():
            for i in range(0, len(items), args.batch):
                clip = [x[0] for x in cases[i:i+args.batch]]
                answers.extend(run(clip, [""]*len(clip)))
                if not i % (args.batch*16):
                    print("Scored", len(answers), "of", len(items), round(monotonic()-start, 1), flush=True)
    else:
        from compare_acoustic_paths import native_texts
        _, answers = native_texts(args, args.model.resolve(), cases, review=args.review)
    output = {}
    for ((wave, ref, lang, subset), uid, filename), hyp in zip(items, answers, strict=True):
        rate = compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False)
        output[subset+"/"+filename] = dict(uid=uid, lang=lang, samples=len(wave), digits=any(c.isdigit() for c in ref), mer=100*rate)
    suffix = "_"+args.review if args.model and args.review != "adaptive" else ""
    if args.full_test:
        suffix += "_full"
    path = args.data / ((args.reference or args.model).name + suffix + ".json")
    path.write_text(json.dumps(output))
    print("Scored in seconds", round(monotonic()-start, 2))
    describe(list(output.values()), "mer")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--fetch", action="store_true")
    kind.add_argument("--audit", action="store_true")
    kind.add_argument("--reference", type=Path)
    kind.add_argument("--model", type=Path)
    kind.add_argument("--compare", type=Path, nargs=2)
    p.add_argument("--native", type=Path)
    p.add_argument("--review", choices=("adaptive", "extended"), default="adaptive")
    p.add_argument("--training", type=Path, nargs="+")
    p.add_argument("--typing", type=Path)
    p.add_argument("--source-tokenizer", type=Path)
    p.add_argument("--full-test", action="store_true",
                   help="Evaluate the unfiltered official test set and save separate full-split scores.")
    p.add_argument("--memory-fraction", type=float, default=.064)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(ctc_width=12, lm_weight=.1, lm_bonus=8., speech_lm=False, ctc_gap=2.)
    args = p.parse_args()
    if args.fetch:
        download(args.data)
    elif args.audit:
        if not (args.training and args.typing and args.source_tokenizer):
            p.error("--audit requires speech manifests and the original keyboard corpus and tokenizer")
        audit(args)
    elif args.compare:
        compare(args.compare)
    else:
        if args.model and not args.native:
            p.error("--model requires --native")
        evaluate(args)
