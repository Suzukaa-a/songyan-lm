#!/usr/bin/env python3
"""Compare keyboard-only generation and candidate scoring on raw input.

Usage: python scripts/eval_key_decoder.py --checkpoint model.pt --queries queries.jsonl --out out.jsonl
Queries contain id, layout, keys, and an optional list of candidate strings.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from songyan_omni.keystrokes import encode_keys
from train_key_decoder import build


def select_memory(memory, rows):
    pairs, mask = memory
    return [(k.index_select(0, rows), v.index_select(0, rows)) for k, v in pairs], mask.index_select(0, rows)


@torch.inference_mode()
def search(model, memory, width, limit):
    """Finish each hypothesis once, then carry its score unchanged."""
    valid = memory[1]
    batch, device = valid.size(0), valid.device
    prefix = torch.zeros(batch, 1, 1, dtype=torch.long, device=device)
    scores = torch.zeros(batch, 1, device=device)
    stopped = torch.zeros(batch, 1, dtype=torch.bool, device=device)
    selected = memory
    for j in range(limit+1):
        logits, _ = model.decode(selected, prefix.flatten(0,1), last=True)
        logp = logits.float().log_softmax(-1).view(batch, -1, logits.size(-1))
        logp.masked_fill_(stopped[..., None], -torch.inf)
        logp[..., 0].masked_fill_(stopped, 0)
        if j == 0:
            logp[..., 0] = -torch.inf
        if j == limit:
            logp[..., 1:] = -torch.inf
        scores, k = (scores[..., None]+logp).flatten(1).topk(width, dim=1)
        parents, token = k // logits.size(-1), k % logits.size(-1)
        prefix = torch.cat([prefix.gather(1, parents[:, :, None].expand(-1,-1,j+1)), token[..., None]], 2)
        stopped = token == 0
        if stopped.all():
            break
        if j == 0:
            selected = select_memory(memory, torch.arange(batch,device=device).repeat_interleave(width))
    return prefix[:,:,1:], scores


@torch.inference_mode()
def score_text(model, memory, row, labels):
    selected = select_memory(memory, row)
    previous = F.pad(labels,(1,0))
    logits, _ = model.decode(selected, previous)
    expected = F.pad(labels,(0,1))
    logp = logits.float().log_softmax(-1).gather(2,expected[:,:,None]).squeeze(-1)
    return (logp*F.pad(labels.ne(0), (1,0), value=True)).sum(1)


@torch.inference_mode()
def predict(model, alphabet, rows, width=4, limit=32):
    device = next(model.parameters()).device
    ids = {char:i for i,char in enumerate(alphabet,1)}
    codes = [encode_keys(row["layout"],row["keys"]) for row in rows]
    if any(not 1 <= len(code) <= 128 for code in codes):
        raise ValueError("Enter between one and 128 keys")
    batch = pad_sequence([torch.tensor(code,device=device) for code in codes],batch_first=True)
    memory = model.encode(batch)
    tokens, scores = search(model, memory, width, min(limit, int(batch.shape[1])+2))
    results, tasks = [], []
    for i,(r,seqs,probs) in enumerate(zip(rows,tokens.tolist(),scores.tolist(),strict=True)):
        top = [("".join(alphabet[c-1] for c in seq if c), s) for seq,s in zip(seqs,probs,strict=True)]
        results.append(dict(id=r["id"], top=top, scores={}))
        for t in dict.fromkeys(r.get("candidates",())):
            if t and len(t)<=128 and all(c in ids for c in t):
                tasks.append((i,t))
    tasks.sort(key=lambda item:len(item[1]))
    for start in range(0,len(tasks),64):
        chunk = tasks[start:start+64]
        labels = pad_sequence([torch.tensor([ids[c]for c in t],device=device)for _,t in chunk],
                              batch_first=True)
        scores = score_text(model, memory, torch.tensor([i for i,_ in chunk],device=device), labels)
        for (i,t),val in zip(chunk,scores.tolist(),strict=True):
            results[i]["scores"][t] = val
    return results


def load(path,device):
    state = torch.load(path,map_location="cpu",weights_only=True)
    model = build(state["spec"])
    model.load_state_dict(state["model"])
    return model.eval().to(device),state["spec"]["chars"]


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("checkpoint","queries","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--width",type=int,choices=range(1,17),default=4)
    p.add_argument("--device",default="cpu")
    args = p.parse_args()
    net, chars = load(args.checkpoint,args.device)
    with args.queries.open() as f:
        rows = list(map(json.loads,f))
    with args.out.open("w") as f:
        for i in range(0,len(rows),args.batch):
            for item in predict(net, chars, rows[i:i+args.batch], args.width):
                print(json.dumps(item,ensure_ascii=False),file=f)

