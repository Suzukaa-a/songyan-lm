#!/usr/bin/env python3
"""Jointly train keyboard and speech candidate scores on contrasting word contexts.

Usage: PYTHONPATH=src python scripts/train_homophone_pairs.py --keyboard pool \
    --initial alignedM/step_001600.pt --data paired --out chosen --preflight
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from songyan_omni.ctc_ranking import KeyRankingBatch, merge_context_update, merge_keyboard
from songyan_omni.mobile import MobileModel, load_mobile_weights
from songyan_omni.mobile_qat import prepare_keyboard
from songyan_omni.tokenizer import BOS_ID, EOS_ID, IME_CTX_ID, IME_HZ_ID, IME_PY_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_batches import collate_text
from songyan_omni.unified_moe import UnifiedMoEConfig


def keyboard(root, initial):
    tok = SongyanUnifiedTokenizer.load(root/"tokenizer.json")
    state = load_mobile_weights(root/"keyboard.pt")
    adapter = torch.load(initial, map_location="cpu", weights_only=True)
    merge_keyboard(state, adapter)
    spec = state["spec"]
    if spec["indices"]:
        raise ValueError("This stage uses the standalone keyboard and approved speech transcripts")
    net = MobileModel(UnifiedMoEConfig(**spec["decoder"]), tok)
    net.load_state_dict(state["model"])
    print("Keyboard", state["step"], "update", adapter["step"], spec["decoder"], flush=True)
    return net


def tune(model, layers):
    # Hold on to the original keys so the learned matrices can be loaded by
    # the existing C++ exporter without carrying training parametrizations.
    weights = dict(model.named_parameters())
    prepare_keyboard(model, trainable_layers=layers)
    return {key: value for key, value in weights.items() if value.requires_grad}


def context_pair(tokens, position, other, phones, typed, right):
    """Return two identical prompts, differing in exactly one output glyph."""
    stop = min(len(tokens), position+right+1)
    a = max(0, position-3)
    if typed and 0 not in phones[a:stop]:
        prompt = [BOS_ID, IME_CTX_ID, *tokens[:a], IME_PY_ID, *phones[a:stop], IME_HZ_ID]
        target = [*tokens[a:stop], EOS_ID]
        index = len(prompt) + position-a
    else:
        prompt = [BOS_ID]
        target = tokens[:stop]
        index = len(prompt) + position
    positive = prompt + target
    negative = positive.copy()
    negative[index] = other
    # Score the competing glyph AND its continuation. Positive text before
    # that point contributes only to the ordinary language modelling loss.
    return (positive, len(prompt)), (negative, index), index


class Training:
    def __init__(self, pairs, samples, rivals=None):
        self.rivals = rivals
        self.words = pairs["words"]
        self.lengths = np.count_nonzero(self.words, axis=1)
        self.edges, self.phones = pairs["edges"], pairs["phones"]
        self.table, self.ids, self.names = samples["table"], samples["ids"], samples["groups"].tolist()
        spoken = np.flatnonzero([name.startswith("speech_") for name in self.names])
        audio = np.isin(self.table[:, 3], spoken)
        self.speech = np.flatnonzero(audio)
        text = np.flatnonzero(~audio)
        # Keep rare long-key prompts from padding every batch to 160 tokens.
        self.text = np.array_split(text[np.argsort(self.table[text, 1])], 16)
        self.seen = Counter()

    def draw(self, rng, pairs, replay, typed, right):
        edges = self.edges[rng.integers(len(self.edges), size=pairs)]
        if self.rivals is not None:
            # Mix shared-neighbor confusions with ordinary negatives. Training
            # only on exceptional contexts would skew the unconditioned LM.
            n = pairs//2
            edges[:n] = self.rivals[rng.integers(len(self.rivals), size=n)]
        indices, positions = np.divmod(edges.ravel(), self.words.shape[1])
        glyphs = self.words.ravel()[edges]
        other = glyphs[:, ::-1].ravel()
        rows, offsets = [], []
        for j, i in enumerate(indices):
            chars = self.words[i, :self.lengths[i]]
            positive, negative, start = context_pair(chars.tolist(), int(positions[j]), int(other[j]),
                                                      self.phones[i, :len(chars)].tolist(), typed, right)
            offsets.append(start)
            rows.extend((positive, negative))
        n = replay//4
        picked = np.concatenate([rng.choice(self.speech, n),
                                 rng.choice(self.text[rng.integers(len(self.text))], replay-n)])
        for start, length, first, group in self.table[picked].tolist():
            rows.append((self.ids[start:start+length], first))
            self.seen[self.names[group]] += 1
        return rows, offsets


def paired_loss(gaps):
    """A constant preference for either spelling cancels across the two contexts."""
    matched = gaps.reshape(-1, 2)
    return F.softplus(.5 - matched.mean(1)).mean()


def contrast(gaps):
    # One easy example can conceal a wrong decision on its partner. Give
    # that error its own gradient while keeping the prior-cancelling term.
    return paired_loss(gaps) + F.softplus(.5 - .5*gaps).mean()


def objective(model, rows, offsets, device, weight):
    # Two true sentences per pair, each immediately followed by its counterfactual.
    x, positions, labels = collate_text(rows, device)
    width = x.shape[1]
    count = 2*len(offsets)
    seq = positions // width
    positive = (seq < count) & (seq % 2 == 0)
    context = model.net(x, valid=x.ne(0), return_logits=False)["hidden"]
    hidden = context.flatten(0, 1).index_select(0, positions)
    logits = model.logits(hidden)
    z = logits.logsumexp(-1)
    nll = z-logits.gather(1, labels[:, None]).squeeze(1)
    normalized = nll + .03*z.square()

    def mean(values, mask):
        return (values*mask).sum() / mask.sum().clamp_min(1)

    ce = mean(normalized, positive)
    replay = mean(normalized, seq >= count)
    starts = torch.as_tensor(offsets, device=device)
    # logits at index t-1 score token t. The wrong path is never a CE target.
    selected = (seq < count) & (positions % width + 1 >= starts[(seq//2).clamp_max(len(offsets)-1)])
    totals = nll.new_zeros(len(rows)).scatter_add_(0, seq, nll*selected)
    losses = totals[:count].view(-1, 2)
    gaps = losses[:, 1]-losses[:, 0]
    rank = contrast(gaps)
    total = .45*ce + .55*replay + weight*rank
    with torch.no_grad():
        report = torch.stack([mean(nll, positive), mean(nll, seq >= count), rank,
                              (gaps > 0).float().mean(), (gaps.view(-1,2)>0).all(1).float().mean(),
                              (positive | (seq >= count)).sum()])
    return total, report


def schedule(args, model):
    config = dict(decoder=model.spec["decoder"], initial=str(args.initial), keyboard=str(args.keyboard),
                data=str(args.data), layers=args.layers, lr=args.lr, seed=args.seed, warmup=args.warmup,
                steps=args.steps, batch=args.batch, replay=args.replay, right=args.right, weight=args.weight,
                accumulation=args.grad_accum)
    if args.rivals:
        config["rivals"] = str(args.rivals)
    if args.keys:
        config.update(keys=str(args.keys), key_batch=args.key_batch, key_weight=args.key_weight,
                      key_limit=8, prefix_weight=.4, key_risk=.7)
    return config


def checkpoint(root, step, state, params, opt):
    path = root/f"step_{step:06d}.pt"
    tmp = path.with_suffix(".partial")
    torch.save(dict(step=step, schedule=state, model={k:v.detach() for k,v in params.items()}, optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), tmp)
    tmp.replace(path)
    print("Saved", path, path.stat().st_size, flush=True)


def restore(saved, config, params, opt):
    state = torch.load(saved, map_location="cpu", weights_only=True, mmap=True)
    if state["schedule"] != config or state["model"].keys() != params.keys():
        raise ValueError("Use the same model, corpus and schedule as the saved run")
    with torch.no_grad():
        for key, value in params.items():
            value.copy_(state["model"][key])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return state["step"]


def load_candidate(root, initial, path):
    model = keyboard(root, initial)
    if path:
        state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        values = model.state_dict()
        merge_context_update(values, model.spec["decoder"], initial, state)
        model.load_state_dict(values)
        print("Updated matrices", len(state["model"]), "step", state["step"], flush=True)
    return model.eval()



def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    model = keyboard(args.keyboard, args.initial).float().eval().to(device)
    selected = tune(model, args.layers)
    config = schedule(args, model)
    print("Trainable", len(selected), sum(p.numel() for p in selected.values()),
          "W8A8, Q8G32 cache, acoustic tower detached", flush=True)
    with np.load(args.data/"contexts.npz") as pairs, np.load(args.data/"replay.npz") as replay:
        rivals = np.load(args.rivals) if args.rivals else None
        source = Training(pairs, replay, rivals)
    if rivals is not None:
        print("Shared-neighbor pairs", len(rivals), flush=True)
    keys = None
    if args.keys:
        keys = KeyRankingBatch(args.keys, model.tok, args.seed, device)
        print("Spelling paths by layout and edit", dict(keys.counts), flush=True)
    print("Training pairs", len(source.edges), "replay", len(source.table), flush=True)
    opt = torch.optim.AdamW(selected.values(), lr=args.lr, betas=(.9, .98), weight_decay=.01, fused=True)
    first = restore(args.resume, config, selected, opt) if args.resume else 0
    last = min(args.steps, first+args.until) if args.until else args.steps
    if args.preflight:
        last = min(last, first+8)
    else:
        args.out.mkdir(parents=True, exist_ok=bool(args.resume and args.out == args.resume.parent))
        (args.out/"config.json").write_text(json.dumps(config, indent=2))
    start = monotonic()
    report = torch.zeros(8 if keys else 7, device=device)
    previous = first
    for step in range(first+1, last+1):
        rng = np.random.default_rng([args.seed, step])
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr*cosine_warmup_lr_scale(step, args.steps, args.warmup, .15)
        for micro in range(args.grad_accum):
            # Use the same mix over an optimizer step at any microbatch size.
            typed = ((step-1)*args.grad_accum+micro+1) % 4 == 0
            rows, offsets = source.draw(rng, args.batch, args.replay, typed, args.right)
            with torch.autocast("cuda", torch.bfloat16):
                loss, values = objective(model, rows, offsets, device, args.weight)
            (loss/args.grad_accum).backward()
            report[:5] += values[:5] / args.grad_accum
            report[5] += values[5]
        if keys:
            with torch.autocast("cuda", torch.bfloat16):
                key_cost = keys.loss(model, step, args.key_batch, config["key_limit"],
                                     prefix_weight=config["prefix_weight"], risk=config["key_risk"])
            (args.key_weight*key_cost).backward()
            report[7] += key_cost.detach()
        grad = torch.nn.utils.clip_grad_norm_(selected.values(), 1., error_if_nonfinite=True)
        if not args.preflight:
            opt.step()
        report[6] += grad.detach()
        if step in (first+1, last) or step % 100 == 0:
            stats = [round(v, 5) for v in (report/(step-previous)).tolist()]
            print("Learning", step, "text, replay, contrast, correct, both, labels, grad" + (", typing" if keys else ""), stats,
                  "seconds", round(monotonic()-start, 2), "peak GiB",
                  round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            report.zero_()
            previous = step
        if step in (first+8, last) or step % 800 == 0:
            print("Actual replay", step, dict(source.seen), flush=True)
        if not args.preflight and (step == last or step % args.save_every == 0):
            checkpoint(args.out, step, config, selected, opt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("keyboard", "initial", "data", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--rivals", type=Path, help="Neighbor-matched pairs prepared from the same training windows")
    parser.add_argument("--keys", type=Path, help="Labelled competing paths from prepare_key_ranking.py")
    parser.add_argument("--key-batch", type=int, default=48)
    parser.add_argument("--key-weight", type=float, default=.16)
    for name, default in (("seed", 3379), ("steps", 6400), ("until", 0), ("batch", 4), ("replay", 8),
                          ("grad-accum", 8),
                          ("layers", 6), ("save-every", 800), ("warmup", 250), ("right", 7)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--weight", type=float, default=.16)
    parser.add_argument("--lr", type=float, default=.000025)
    parser.add_argument("--preflight", action="store_true")
    options = parser.parse_args()
    if min(options.batch, options.grad_accum, options.layers, options.right, options.save_every) < 1 or options.replay < 4:
        parser.error("Choose a positive pair count, layer count, suffix and checkpoint interval, and at least four replays")
    if options.keys and (options.key_batch < 1 or options.key_weight <= 0):
        parser.error("Use a positive batch and weight for key ranking")
    run(options)
