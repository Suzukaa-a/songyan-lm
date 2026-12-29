#!/usr/bin/env python3
"""Train the standalone W8A8 keyboard on spelling choices or plain Han prefixes.

Usage: python scripts/train_typing_choices.py --keyboard pool --groups keyLists \
    --out typingChoices --preflight
       python scripts/train_typing_choices.py --keyboard pool --keys training.npz \
    --typing typing_fixed --accepted selectedText.npz --tokenizer tokenizer.json \
    --out typingText --batch 128 --preflight
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.ctc_ranking import KeyRankingBatch, shared_updates
from songyan_omni.mobile import MobileModel, load_mobile_weights
from songyan_omni.tokenizer import BOS_ID, SongyanUnifiedTokenizer
from songyan_omni.train_utils import cosine_warmup_lr_scale
from songyan_omni.unified_moe import UnifiedMoEConfig


def keyboard(root):
    base = load_mobile_weights(root/"keyboard.pt")
    if base["spec"]["indices"]:
        raise ValueError("Select the standalone keyboard checkpoint")
    tok = SongyanUnifiedTokenizer.load(root/"tokenizer.json")
    cfg = UnifiedMoEConfig(**base["spec"]["decoder"])
    model = MobileModel(cfg, tok)
    model.load_state_dict(base["model"])
    print("Keyboard base", base["step"], "decoder", base["spec"]["decoder"], flush=True)
    return model, base["step"]


def prefix_scores(net, glyphs, token_map):
    # The spelling beam starts at BOS and scores one Han character per step.
    # It has no end token, separator, or key prompt in the text context.
    targets = token_map[glyphs]
    inputs = torch.nn.functional.pad(targets[:, :-1], (1, 0), value=BOS_ID)
    positions = glyphs.flatten().nonzero().flatten()
    return net.supervised(net.embed(inputs), positions), targets.flatten().index_select(0, positions)


@torch.no_grad()
def validate_text(net, corpus, token_map, step):
    totals = torch.zeros(3, device=corpus.device)
    for width, _, reserved in corpus.groups:
        for rows in reserved[:256].split(64):
            if not len(rows):
                continue
            with torch.autocast("cuda", torch.bfloat16):
                logits, ids = prefix_scores(net, corpus.fetch(rows, width), token_map)
            totals[0] += torch.nn.functional.cross_entropy(logits, ids, reduction="sum")
            totals[1] += (logits.argmax(-1) == ids).sum()
            totals[2] += ids.numel()
    nll, hits, count = totals.tolist()
    print("Held text", step, "characters", int(count), "nll", round(nll/count, 5),
          "hit", round(hits/count, 5), flush=True)


def run(opts):
    torch.manual_seed(opts.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    net, origin = keyboard(opts.keyboard)
    net = net.float().eval().cuda()
    weights = shared_updates(net, opts.rank, mobile=True).cuda()
    if opts.keys:
        from train_key_context import KeyboardText
        corpus = KeyboardText(opts, "cuda")
        chars = net.tok.unicode_char_to_id
        token_map = torch.tensor([0] + [chars[c] for c in corpus.chars], device="cuda")
    else:
        corpus = KeyRankingBatch(opts.groups, net.tok, opts.seed, "cuda")
        print("Layout and edit counts", dict(corpus.counts), "parameters", weights.n, flush=True)
    # Every step has a deterministic draw and the network uses no dropout.
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(opts).items()
              if k not in ("out", "resume", "preflight", "save_every") and v is not None}
    config.update(base_step=origin, objective="typing_text" if opts.keys else "typing_choices",
                  quantization="w8a8_q8g32_kv")
    if opts.keys:
        del config["limit"]
    if not opts.shuffle_epochs:
        del config["shuffle_epochs"]  # Match the schedule in earlier checkpoints.
    opt = torch.optim.AdamW(weights.parameters(), lr=opts.lr, betas=(.9, .98),
                            weight_decay=.01, fused=True)
    first = 0
    if opts.resume:
        state = torch.load(opts.resume, weights_only=True, map_location="cpu")
        if state["schedule"] != config or state["spec"] != weights.spec:
            raise ValueError("Use the same keyboard, layout data and training schedule")
        weights.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        first = state["step"]
    if opts.keys:
        validate_text(net, corpus, token_map, first)
    last = min(opts.steps, first+8) if opts.preflight else opts.steps
    if not opts.preflight:
        opts.out.mkdir(parents=True, exist_ok=bool(opts.resume and opts.out == opts.resume.parent))
        (opts.out/"config.json").write_text(json.dumps(config, indent=2))
    start = monotonic()
    total = torch.zeros(2, device="cuda")
    previous = first
    for step in range(first+1, last+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = opts.lr*cosine_warmup_lr_scale(step, opts.steps, opts.warmup, .1)
        with torch.autocast("cuda", torch.bfloat16):
            if opts.keys:
                glyphs = corpus.sample(step, opts.batch, opts.seed)
                logits, ids = prefix_scores(net, glyphs, token_map)
                loss = torch.nn.functional.cross_entropy(logits, ids)
            else:
                loss = corpus.loss(net, step, opts.batch, opts.limit, prefix_weight=.4,
                                   risk=.45, label_weight=.55, shuffle_epochs=opts.shuffle_epochs)
        loss.backward()
        if opts.keys:
            del logits
        norm = torch.nn.utils.clip_grad_norm_(weights.parameters(), 1., error_if_nonfinite=True)
        if not opts.preflight:
            opt.step()
        total += torch.stack((loss.detach(), norm.detach()))
        if step in (first+1, last) or step % 100 == 0:
            value, grad = (total/(step-previous)).tolist()
            print("Typing", step, "loss", round(value, 5), "grad", round(grad, 4), "peak GiB",
                  round(torch.cuda.max_memory_allocated()/2**30, 2),
                  "seconds", round(monotonic()-start, 2), flush=True)
            total.zero_()
            previous = step
        if not opts.preflight and (step == opts.steps or step % opts.save_every == 0):
            path = opts.out/f"step_{step:06d}.pt"
            tmp = path.with_suffix(".partial")
            torch.save(dict(step=step, spec=weights.spec, schedule=config, model=weights.state_dict(),
                            optimizer=opt.state_dict()), tmp)
            tmp.replace(path)
            print("Saved", path, path.stat().st_size, flush=True)
            if opts.keys:
                validate_text(net, corpus, token_map, step)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("keyboard", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--groups", type=Path, help="Ranked alternatives for each observed spelling")
    source.add_argument("--keys", type=Path, help="Aligned keyboard phrases for causal text training")
    for name in ("typing", "accepted", "tokenizer"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--resume", type=Path)
    for name, default in (("seed", 7193), ("steps", 3200), ("batch", 48), ("limit", 6),
                          ("rank", 16), ("warmup", 160), ("save-every", 800)):
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--lr", type=float, default=.00028)
    p.add_argument("--shuffle-epochs", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if args.keys and (args.shuffle_epochs or not all((args.typing, args.accepted, args.tokenizer))):
        p.error("--keys requires --typing, --accepted and --tokenizer, and uses length buckets")
    run(args)
