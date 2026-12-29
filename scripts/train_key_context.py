#!/usr/bin/env python3
"""Train the standalone keyboard cloze scorer on screened text and Pinyin phrases.

Usage: python scripts/train_key_context.py --keys keySequences/training.npz \
    --typing typing_fixed --accepted selectedText.npz --tokenizer tokenizer.json \
    --out keySequences/context --preflight
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from songyan_omni.key_context import CharacterContext, context_loss
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, VOCAB_SIZE
from songyan_omni.train_utils import cosine_warmup_lr_scale


def sentences(ids, rows, glyphs, width=32):
    """Split only at non-Han symbols or row boundaries, then balance long runs."""
    offset, size, first, _ = rows.T.astype(np.int64)
    length = size - first
    dest = np.cumsum(length + 1)
    start = dest - length - 1
    stream = np.zeros(dest[-1], dtype=np.int16)
    # The last zero of each row separates consecutive documents.
    source = np.repeat(offset + first - start, length + 1) + np.arange(len(stream))
    source[dest-1] = 0
    stream[:] = glyphs[ids[source]]
    stream[dest-1] = 0
    edges = np.flatnonzero(np.diff(stream != 0, prepend=False))
    a, b = edges[::2], edges[1::2]
    counts = (b - a + width - 1) // width
    j = np.arange(counts.sum()) - np.repeat(counts.cumsum()-counts, counts)
    lengths = np.repeat(b-a, counts)
    parts = np.repeat(counts, counts)
    first = j*lengths // parts
    n = (j+1)*lengths // parts - first
    mask = n >= 3
    offsets = (np.repeat(a, counts) + first)[mask]
    n = n[mask]
    positions = np.arange(n.sum()) + np.repeat(offsets-(n.cumsum()-n), n)
    return stream[positions], n


def screened_text(opts, chars):
    tokenizer = SongyanUnifiedTokenizer.load(opts.tokenizer)
    meta = json.loads((opts.typing/"typing.json").read_text())
    table = np.memmap(opts.typing/"index.u32", mode="r", dtype="<u4").reshape(-1, 4)
    ids = np.memmap(opts.typing/"ids.u16", mode="r", dtype="<u2")
    with np.load(opts.accepted, allow_pickle=False) as selection:
        if tuple(selection["size"]) != (len(table), len(ids)):
            raise ValueError("Use the training selection for this corpus")
        eligible = np.cumsum(selection["deltas"], dtype=np.int64)
    if not len(eligible) or eligible[-1] >= len(table) or np.any(np.diff(eligible) <= 0):
        raise ValueError("Invalid typing row selection")
    rows = eligible[table[eligible, 3] == meta["groups"]["cmn"]]
    glyphs = np.zeros(VOCAB_SIZE, np.int16)
    # The keyboard vocabulary includes rare glyphs absent from the original
    # text tokenizer. Translate by character, never by equal numeric IDs.
    inventory = {ch: i for i, ch in enumerate(chars, 1)}
    for char, index in tokenizer.unicode_char_to_id.items():
        glyphs[index] = inventory.get(char, 0)
    print("Screened", len(eligible), "Mandarin text", len(rows),
          "shared glyphs", np.count_nonzero(glyphs), flush=True)
    for a in range(0, len(rows), 65536):
        yield sentences(ids, table[rows[a:a+65536]], glyphs)


class KeyboardText:
    def __init__(self, opts, device):
        with np.load(opts.keys, allow_pickle=False) as f:
            self.chars = "".join(f["chars"].tolist())
            labelled = f["tokens"][:, 1].astype(np.int16), f["lengths"].astype(np.int64)
        parts = [labelled, *screened_text(opts, self.chars)]
        ids, lengths = map(np.concatenate, zip(*parts))
        print("Aligned phrases", len(labelled[1]), "text spans", len(lengths)-len(labelled[1]),
              "characters", len(ids), "alphabet", len(self.chars), flush=True)
        starts = lengths.cumsum()-lengths
        # Keep duplicate queries and their variants in the same partition as
        # the other keyboard-only scorers, including repeats from plain text.
        split = lengths.copy()
        for j in range(19):
            split = (split*131+ids[starts+np.minimum(j, lengths-1)]) % 1000000007
        held = split % 503 == 0
        self.tokens = torch.from_numpy(ids).to(device)
        self.device = device
        self.groups = []
        low = 1
        places = np.stack((starts, lengths), 1).astype(np.int32)
        for high in (6, 10, 16, 24, 32):
            mask = (lengths > low) & (lengths <= high)
            train = torch.from_numpy(places[mask & ~held]).to(device)
            valid = torch.from_numpy(places[mask & held]).to(device)
            if len(train):
                self.groups.append((high, train, valid))
            low = high
        self.sizes = np.array([len(g) for _, g, _ in self.groups])
        print("Keyboard buckets", [(k, len(g), len(v)) for k, g, v in self.groups], flush=True)

    def fetch(self, examples, width):
        start, count = examples.long().unbind(1)
        t = torch.arange(width, device=self.device)[None]
        idx = start[:, None] + torch.minimum(t, count[:, None]-1)
        return self.tokens[idx].long().masked_fill(t >= count[:, None], 0)

    def sample(self, step, batch, seed):
        rng = np.random.default_rng([seed, step])
        k = np.searchsorted(self.sizes.cumsum(), rng.integers(self.sizes.sum()), side="right")
        width, examples, _ = self.groups[k]
        gen = torch.Generator(device=self.device).manual_seed(seed*1000000+step)
        i = torch.randint(len(examples), (batch,), device=self.device, generator=gen)
        return self.fetch(examples[i], width)


@torch.no_grad()
def evaluate(model, data, step):
    model.eval()
    total = torch.zeros(5, device=data.device)
    for width, _, rows in data.groups:
        for chunk in rows[:1024].split(256):
            if not len(chunk):
                continue
            words = data.fetch(chunk, width)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(words)
            nll = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), words.flatten(),
                                                     reduction="none").view_as(words)
            approx = model.center - logits.gather(-1, words.unsqueeze(-1)).squeeze(-1)
            valid = words != 0
            total += torch.stack([valid.sum(), ((logits.argmax(-1)==words) & valid).sum(),
                                  (nll*valid).sum(), ((approx-nll).square()*valid).sum(),
                                  (approx*valid).sum()])
    n, hits, cost, variance, approx = total.tolist()
    print("Held keyboard", step, "characters", int(n), "hit", round(hits/n, 5),
          "nll", round(cost/n, 4), "normalizer_rmse", round((variance/n)**.5, 4),
          "approx_nll", round(approx/n, 4), flush=True)
    model.train()


def run(opts):
    torch.set_num_threads(1)
    torch.manual_seed(opts.seed)
    data = KeyboardText(opts, "cuda")
    model = CharacterContext(len(data.chars), opts.width, opts.depth).cuda()
    spec = dict(task="keyboard_cloze", width=opts.width, depth=opts.depth, chars=data.chars,
                seed=opts.seed, penalty=opts.penalty, lr=opts.lr, batch=opts.batch, steps=opts.steps)
    opt = torch.optim.AdamW(model.parameters(), lr=opts.lr, betas=(.9, .98), weight_decay=.03, fused=True)
    step0 = 0
    if opts.resume:
        old = torch.load(opts.resume, map_location="cpu", weights_only=True)
        if old["spec"] != spec:
            raise ValueError("Use the same vocabulary, architecture and schedule when resuming")
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        step0 = old["step"]
        del old
    print("Context", step0, opts.width, opts.depth, sum(p.numel() for p in model.parameters()),
          "batch", opts.batch, "steps", opts.steps, "GPU", torch.cuda.mem_get_info(), flush=True)
    evaluate(model, data, step0)
    end = step0+12 if opts.preflight else opts.steps
    if not opts.preflight:
        opts.out.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    total = torch.zeros(2, device="cuda")
    count = 0
    for step in range(step0+1, end+1):
        x = data.sample(step, opts.batch, opts.seed)
        lr = opts.lr * cosine_warmup_lr_scale(step, opts.steps, 800, .08)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = context_loss(model, x, opts.penalty)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        total += stats
        count += 1
        if step == step0+1 or step % 250 == 0 or step == end:
            ce, variance = (total/count).tolist()
            if not np.isfinite(ce+variance):
                raise ValueError("Nonfinite character loss")
            print("Cloze", step, "nll", round(ce, 4), "normalizer_rmse", round(variance**.5, 4),
                  "norm", round(norm.item(), 3), "seconds", round(monotonic()-start, 1),
                  "GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            total.zero_()
            count = 0
        if not opts.preflight and (step == 2000 or step % opts.save_every == 0 or step == end):
            evaluate(model, data, step)
            path = opts.out/f"step_{step:06d}.pt"
            tmp = path.with_suffix(".partial")
            torch.save(dict(spec=spec, step=step, model=model.state_dict(), optimizer=opt.state_dict()), tmp)
            tmp.replace(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("keys", "typing", "accepted", "tokenizer", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--steps", type=int, default=64000)
    parser.add_argument("--save-every", type=int, default=8000)
    parser.add_argument("--penalty", type=float, default=.025)
    parser.add_argument("--seed", type=int, default=260021)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())
