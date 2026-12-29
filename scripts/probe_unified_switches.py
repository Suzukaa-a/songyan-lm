#!/usr/bin/env python3
"""Separate next-language, spelling, and history errors on fixed reference prefixes.

Usage: PYTHONPATH=src:../songyan-asr/src python scripts/probe_unified_switches.py \
  --model FILE --tokenizer FILE --golden DIR --out FILE

The reference script filter is a diagnostic counterfactual only. Never pass its
outputs to production decoding, training, or the unprompted ASR benchmark.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import re
from pathlib import Path

import torch

from songyan_omni.golden import CLEAN_SPLITS, load_clips
from songyan_omni.language_routing import language_targets, token_languages
from songyan_omni.mobile import MobileModel, speech_targets
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.train_utils import MelExtractor


def spaced_prefix(text):
    """Harmonize Han-to-Latin spacing for a separate teacher-forced diagnostic."""
    text = re.sub(r"(?<=[\u3400-\u9fff]) *(?=[a-zA-Z])", " ", text)
    return re.sub(r"(?<=[a-zA-Z]) *(?=[\u3400-\u9fff])", " ", text)


def measure(logits, target, lookup):
    """Return disjoint error categories and the possible gain from filtering by script."""
    reference = lookup[target]
    best = logits.argmax(-1)
    same_script = reference[:, None].eq(lookup[None, :])
    filtered = logits.masked_fill(~same_script, -torch.inf)
    chosen = filtered.argmax(-1)
    shift = logits.logsumexp(1) - filtered.logsumexp(1)
    nll = logits.logsumexp(1) - logits.gather(1, target[:, None]).squeeze(1)
    return torch.stack((best == target, (best != target) & (lookup[best] == reference),
                        (lookup[best] != reference) & (lookup[best] >= 0), lookup[best] < 0,
                        chosen == target, nll, shift), 1)


def summarize(stats):
    n, right, wrong, other, mark, filtered, nll, shift = stats.tolist()
    if not n:
        return {}
    return dict(n=int(n), correct=round(100*right/n, 3), within_script=round(100*wrong/n, 3),
                wrong_script=round(100*other/n, 3), non_lexical=round(100*mark/n, 3),
                correct_with_script=round(100*filtered/n, 3), nll=round(nll/n, 5),
                script_nll=round(shift/n, 5))


@contextmanager
def route_intervention(model, mode):
    """Neutralize or exchange the Mandarin and English probabilities without reference hints."""
    def replace(gate, inputs, outputs):
        delta, scores = outputs
        if mode == "neutral":
            return torch.zeros_like(delta), scores
        with torch.autocast(device_type=scores.device.type, enabled=False):
            alternatives = torch.nn.functional.linear(inputs[0].float(), gate.weight[3:].float())
            mass = scores.softmax(-1)[..., [1, 0, 2]] - 1./3
            swapped = (mass.unsqueeze(-1) * alternatives.unflatten(-1, (3, -1))).sum(-2)
        return swapped, scores

    hooks = []
    if mode in ("neutral", "swapped"):
        for layer in model.net.layers:
            if layer.moe.language_gate is not None:
                hooks.append(layer.moe.language_gate.register_forward_hook(replace))
        if not hooks:
            raise ValueError("Choose a checkpoint with language routing")
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[\u3400-\u9fff]")


def word_history(ref, hyp, tok, forced):
    """Pair aligned free words with the greedy spelling on the reference path.

    A multi-piece word must be correct on every gold prefix. Spaces, punctuation
    and numbers are not scored here. This diagnostic is not normalized MER.
    """
    from analyze_unified_csw import align
    matches = list(WORD.finditer(ref))
    words = [m.group().lower() for m in matches]
    free = [w.lower() for w in WORD.findall(hyp)]
    pos, extras, _ = align(words, free)
    spans = [(m.start(), m.end()) for m in matches]
    # Token piece offsets are in bytes. A rare Han character may use three IDs.
    marks = [0]
    for ch in ref:
        marks.append(marks[-1]+len(ch.encode()))
    owners = [i for i, tid in enumerate(tok.encode(ref)) for _ in tok.id_to_bytes[tid]]
    out = defaultdict(Counter)
    out["all"]["insertions"] += len(extras)
    previous = None
    for i, (a, b) in enumerate(spans):
        lo, hi = owners[marks[a]], owners[marks[b]-1]+1
        word = words[i]
        script = "en" if word.isascii() else "han"
        emitted = "".join(WORD.findall(tok.decode(forced[lo:hi]))).lower()
        fixed = emitted == word
        observed = pos[i] is not None and free[pos[i]] == word
        categories = ["all", script]
        if previous is not None and previous != script:
            categories.append("switch_"+script)
        previous = script
        for kind in categories:
            out[kind].update(n=1, free=int(observed), forced=int(fixed),
                             rescued=int(fixed and not observed), lost=int(observed and not fixed),
                             missed_both=int(not observed and not fixed))
    return out


@torch.inference_mode()
def compare_history(opts, tok, model, device, mel):
    path = opts.predictions / "predictions.jsonl"
    with path.open() as f:
        predictions = {(r["split"], r["id"]): r["hyp"] for r in map(json.loads, f)}
    rows = [c for c in load_clips(opts.golden) if c.split in CLEAN_SPLITS]
    report = defaultdict(lambda: defaultdict(Counter))
    for i in range(0, len(rows), opts.batch):
        batch = rows[i:i+opts.batch]
        refs = [spaced_prefix(c.text) if opts.spaced else c.text for c in batch]
        ids, ix, _ = speech_targets(tok, refs, [""]*len(batch), device)
        memory, _, _ = model.from_audio([c.load() for c in batch], mel)
        h = model.net(ids, audio_memory=memory, return_logits=False)["hidden"]
        scores = model.logits(h.flatten(0, 1).index_select(0, ix))
        chosen = scores.masked_fill_(~model.text_rows, -torch.inf).argmax(-1)
        sizes = torch.bincount(ix//ids.size(1), minlength=len(batch)).tolist()
        for c, ref, path_ids in zip(batch, refs, chosen.cpu().split(sizes), strict=True):
            free = predictions[c.split, c.uid]
            stats = word_history(ref, free, tok, path_ids[:-1].tolist())
            for name, counts in stats.items():
                report[c.split][name].update(counts)
    for split, by_group in report.items():
        print(split, dict(by_group["all"]), flush=True)
    opts.out.write_text(json.dumps(report, indent=2))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    for f in ("model", "tokenizer", "golden", "out"):
        ap.add_argument("--"+f, type=Path, required=True)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--predictions", type=Path, help="Compare the same model's unprompted output to reference histories")
    ap.add_argument("--spaced", action="store_true")
    ap.add_argument("--intervene", action="store_true", help="Compare learned, neutral and swapped routing")
    opts = ap.parse_args()
    tok = SongyanUnifiedTokenizer.load(opts.tokenizer)
    device = torch.device("cuda")
    model = MobileModel.from_checkpoint(opts.model, tok).eval().bfloat16().cuda()
    mel = MelExtractor(device)
    if opts.predictions:
        if opts.intervene:
            ap.error("Use the recorded routing for the paired history comparison")
        return compare_history(opts, tok, model, device, mel)
    lookup = token_languages(tok, device)
    rows = [c for c in load_clips(opts.golden) if c.split in
            ("ascend_csw", "cs_dialogue_test", "contextasr_en", "contextasr_cmn")]
    counts = defaultdict(lambda: torch.zeros(8, device=device))
    for i in range(0, len(rows), opts.batch):
        batch = rows[i:i+opts.batch]
        refs = [spaced_prefix(c.text) if opts.spaced else c.text for c in batch]
        ids, ix, target = speech_targets(tok, refs, [""]*len(batch), device)
        groups, switches, _ = language_targets(lookup, [c.lang for c in batch], ids.size(1), ix, target)
        memory, _, _ = model.from_audio([c.load() for c in batch], mel)
        origin = ix // ids.size(1)
        active = groups >= 0
        category = (groups+2*switches)[active]
        index = ix[active]
        target = target[active]
        filters = {}
        for split in {c.split for c in batch}:
            subset = torch.tensor([c.split == split for c in batch], device=device)[origin[active]]
            for k, label in enumerate(("continue_zh", "continue_en", "switch_zh", "switch_en")):
                filters[split, label] = (category == k) & subset
        # The shuffled run keeps a real memory at a comparable duration but breaks
        # the correspondence between the utterance and its text.
        modes = ("recording", "neutral", "swapped") if opts.intervene else ("recording", "shuffled")
        for mode in modes:
            if mode == "shuffled":
                memory = {k: tuple(x.roll(1, dims=0) for x in t) for k, t in memory.items()}
            with route_intervention(model, mode):
                h = model.net(ids, audio_memory=memory, return_logits=False)["hidden"]
            logits = model.logits(h.flatten(0, 1).index_select(0, index))
            metrics = measure(logits.masked_fill(~model.text_rows, -torch.inf), target, lookup)
            for (split, label), where in filters.items():
                counts[split, mode, label][0] += where.sum()
                counts[split, mode, label][1:] += (metrics * where[:, None]).sum(0)
    output = {}
    for (split, mode, label), stats in sorted(counts.items()):
        if result := summarize(stats):
            output.setdefault(split, {}).setdefault(mode, {})[label] = result
            if label.startswith("switch_"):
                print(split, mode, label, result)
    opts.out.write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
