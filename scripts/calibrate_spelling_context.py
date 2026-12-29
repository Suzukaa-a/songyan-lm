#!/usr/bin/env python3
"""Estimate how much neighbour evidence is needed to override the first acoustic choice.

Usage: python scripts/calibrate_spelling_context.py --pool smallTyping --context FILE \
  --cache contextRun/acoustic.pt --examples heardOptions --data reviewText --out contextRun/calibration \
  --validation spellings passageSpelling
"""
from argparse import ArgumentParser, Namespace
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, VOCAB_SIZE
from evaluate_spoken_spellings import rows as acoustic_rows
from prepare_review_choices import sound_choices
from train_keyboard_review import validation
from train_sound_choices import Observations, SoundCases, pack, read_examples
from train_spelling_context import build


def prepare(args):
    # These four inputs contain training examples only. The candidate slots
    # were fixed on the original acoustic output before aligning any labels.
    sources = ["spellings", "reviewRead", "reviewSchool", "reviewNews"]
    o = Observations(read_examples(Namespace(examples=args.examples, sources=sources)), "cpu")
    arrays = {k: getattr(o, k) for k in ("seq", "ids", "keys", "costs", "labels")}
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for source in ("keyboard", "article"):
        for k in json.loads((args.data/(source+".json")).read_text())["parts"]:
            x = np.memmap(args.data/(k+".u16"), dtype="<u2", mode="r")
            for pos in range(0, len(x), 4000000):
                counts += np.bincount(x[pos:pos+4000000], minlength=len(counts))
    arrays["counts"] = torch.from_numpy(counts)
    tmp = args.cache.with_suffix(".partial")
    torch.save(arrays, tmp)
    tmp.replace(args.cache)


def phone_table(chars):
    from pypinyin import lazy_pinyin, Style

    def code(style):
        mapping = {}
        entries = [lazy_pinyin(c, style=style)[0] for c in chars]
        return [0, *[mapping.setdefault(w, len(mapping)+1) for w in entries]]
    return torch.tensor([code(Style.NORMAL), code(Style.TONE3)]).T.contiguous()


def evidence(logits, gap, ids, log_freq, phones, lengths):
    """No transcription or correctness flag enters this computation."""
    valid = ids.ne(0)
    prior = log_freq[ids]
    sounds = phones[ids]
    same = sounds.eq(sounds[:, :1]).float()
    delta = (logits-logits[:, :1]).clamp(-22, 22)
    freq = (prior-prior[:, :1]).clamp(-12, 12)
    rank = torch.arange(ids.size(1), device=ids.device)[None].expand_as(gap)
    cost = gap.clamp(0, 12)
    confidence = (logits-logits.masked_fill(~valid, -torch.inf).amax(-1, keepdim=True)).clamp(-15, 0)
    columns = [cost/4., delta/5., freq/4., same[..., 0], same[..., 1], rank/7.,
               rank.eq(0).float(), (cost-2.).relu()/4., confidence/4., logits.clamp(-16, 28)/12.,
               prior/8., torch.log1p(lengths.float()[:, None]).expand_as(gap)/4.]
    return torch.stack(columns, -1)


class AcousticBalance(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, features, valid):
        energy = features[..., 1]*2.-features[..., 0]*4.+self.residual(features).squeeze(-1)
        return (energy-energy[:, :1]).masked_fill(~valid, -1.e4)


class Scorer:
    def __init__(self, args, counts, context):
        state = torch.load(context, map_location="cpu", weights_only=True)
        spec = state["spec"]
        self.model, self.chars, ids = build(args.pool, spec["width"], spec["depth"])
        if self.model.spec != spec:
            raise ValueError("Context and keyboard do not match")
        self.model.load_state_dict(state["model"])
        self.model.cuda().eval()
        self.step = state["step"]
        self.ids = torch.zeros(VOCAB_SIZE, dtype=torch.long)
        self.ids[list(ids)] = torch.arange(1, 1+len(ids))
        self.ids = self.ids.cuda()
        hist = torch.cat([torch.zeros(1), counts[list(ids)].float()])+1.
        self.freq = (hist/hist.sum()).log().cuda()
        self.phones = phone_table(self.chars).cuda()

    @torch.no_grad()
    def score(self, words, positions, options, gap):
        lengths = words.ne(0).sum(-1)
        ids = self.ids[options.long()]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = self.model.encode(self.ids[words.long()], lengths)
            q = q.flatten(0, 1).index_select(0, positions)
            keys = self.model.out(self.model.glyphs)+self.model.adjust
        logits = (q.float()[:, None]*keys[ids]).sum(-1)+self.model.bias[ids]
        features = evidence(logits, gap, ids, self.freq, self.phones, lengths[positions//words.size(1)])
        return features, ids.ne(0)


@torch.no_grad()
def extract(scorer, data):
    # Process similar lengths together. A missing label offers no signal,
    # even when the correct glyph is in the keyboard vocabulary.
    seq, slots, labels = (data[k] for k in ("seq", "keys", "labels"))
    lengths = seq.ne(0).sum(-1)
    chunks = []
    for subset in torch.argsort(lengths).split(256):
        width = int(lengths[subset[-1]])
        loc = slots[subset, :width].flatten()
        positions = loc.ge(0).nonzero().flatten()
        keys = loc[positions].long()
        use = labels[keys].ge(0)
        indices = keys[use]
        x, live = scorer.score(seq[subset, :width].cuda(), positions[use].cuda(),
                               data["ids"][indices].cuda(), data["costs"][indices].cuda())
        chunks.append((x, live, labels[indices].long().cuda()))
    return tuple(torch.cat(part) for part in zip(*chunks, strict=True))


def passages(args):
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")

    def windows():
        for group, hyp, ref, _, source, peaks in acoustic_rows(args.passages/"training.jsonl"):
            if group != "cmn" or source != "espnet/yodas2:zh000":
                raise ValueError("Expected the Mandarin training passages")
            for seq, items in sound_choices(hyp, peaks, ref, tok, None):
                yield seq, items, source

    bank = Observations(windows(), "cpu")
    return {k: getattr(bank, k) for k in ("seq", "ids", "keys", "costs", "labels")}


def fit(args, scorer, data, long_data):
    clock = monotonic()
    x, live, labels = extract(scorer, data)
    split = len(labels)
    if long_data is not None:
        x, live, labels = (torch.cat(t) for t in zip((x, live, labels), extract(scorer, long_data), strict=True))
        print("Long slots", len(labels)-split, int((labels[split:] > 0).sum()), flush=True)
    print("Training slots", len(labels), int((labels > 0).sum()), round(monotonic()-clock, 2), flush=True)
    model = AcousticBalance().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.015, fused=True)
    cost = torch.zeros((), device="cuda")
    for step in range(1, args.steps+1):
        # Long narrations have different acoustic margins and fewer
        # corrections. Give each domain equal influence, regardless of size.
        n = args.batch//2 if long_data is not None else 0
        ids = torch.randint(split, (args.batch-n,), device="cuda")
        if n:
            ids = torch.cat([ids, torch.randint(split, len(labels), (n,), device="cuda")])
        logits = model(x[ids], live[ids])
        loss = F.cross_entropy(logits, labels[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        cost += loss.detach()
        if step % 500 == 0:
            print("Calibrate", step, "CE", round(cost.item()/500, 5), flush=True)
            cost.zero_()
    return model.eval()


@torch.inference_mode()
def propose(scorer, fusion, tok, examples):
    cases = SoundCases(examples, tok, 1)
    proposed = [[] for _ in cases.examples]
    for start in range(0, len(cases.data), 160):
        batch = cases.data[start:start+160]
        tasks = [(idx, pos, order) for _, idx, group in batch for _, pos, order, _, _ in group]
        rows = [(seq, [(j, words, costs, -100) for j, _, _, words, costs in group], None)
                for seq, _, group in batch]
        words, slots, ids, costs, _ = pack(rows)
        positions = slots.ge(0).flatten().nonzero().flatten()
        x, live = scorer.score(words.cuda(), positions.cuda(), ids.cuda(), costs.cuda())
        gains, choices = fusion(x, live).max(-1)
        for (idx, pos, order), gain, choice in zip(tasks, gains.tolist(), choices.tolist(), strict=True):
            if choice:
                proposed[idx].append((pos, order[choice], gain))
    return proposed


@torch.inference_mode()
def measure(args, scorer, fusion):
    tok = SongyanUnifiedTokenizer.load(args.pool/"tokenizer.json")
    examples = list(validation(args.validation))
    proposed = propose(scorer, fusion, tok, examples)
    scores = defaultdict(list)
    margins = (0., .5, 1., 1.5)
    for (group, text, ref, _), changes in zip(examples, proposed, strict=True):
        lang = "yue" if group.endswith("_yue") else "cmn"
        def distance(hyp):
            return 100*compute_normalized_mer(ref, hyp, lang=lang, yue_semantic_parity=False)
        baseline = distance(text)
        row = [baseline]
        for margin in margins:
            out = list(text)
            for pos, c, gain in changes:
                if gain > margin:
                    out[pos] = c
            row.append(distance("".join(out)) if out != list(text) else baseline)
        scores[group].append(row)
    for group, values in scores.items():
        arr = np.array(values)
        delta = arr[:, 1:]-arr[:, :1]
        print("Validation", scorer.step, group, len(arr), arr.mean(0).round(4).tolist(),
              "improved", (delta < 0).sum(0).tolist(), "regressed", (delta > 0).sum(0).tolist(), flush=True)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.13)
    if not args.cache.is_file():
        prepare(args)
    data = torch.load(args.cache, map_location="cpu", weights_only=True, mmap=True)
    long_data = passages(args) if args.passages else None
    args.out.mkdir(exist_ok=True, parents=True)
    for path in args.context:
        torch.manual_seed(args.seed)
        scorer = Scorer(args, data["counts"], path)
        fusion = fit(args, scorer, data, long_data)
        target = args.out/f"balance_{scorer.step:06d}.pt"
        tmp = target.with_suffix(".partial")
        torch.save(dict(model=fusion.state_dict(), log_freq=scorer.freq.cpu(), phones=scorer.phones.cpu(),
                        context_step=scorer.step, steps=args.steps, batch=args.batch, seed=args.seed,
                        passages=long_data is not None), tmp)
        tmp.replace(target)
        print("Saved", target, target.stat().st_size, flush=True)
        if args.validation:
            measure(args, scorer, fusion)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("pool", "examples", "data", "cache", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--passages", type=Path)
    p.add_argument("--context", type=Path, nargs="+", required=True)
    p.add_argument("--validation", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--seed", type=int, default=887320)
    run(p.parse_args())
