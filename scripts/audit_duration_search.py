#!/usr/bin/env python3
"""Evaluate token search at fixed, predicted acoustic durations on independent English speech.

Usage: python scripts/audit_duration_search.py --parakeet DIR --fastconformer FILE.nemo \
    --data sourceDev --narration spokenR4 --golden public_eval --beam 5
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from compare_english_acoustics import load
from songyan_omni.data_utils import tokenize_for_mer
from train_english_expert import development


def predict_inputs(decoder):
    net = decoder.lstm
    table = F.linear(decoder.embedding.weight, net.weight_ih_l0, net.bias_ih_l0+net.bias_hh_l0)

    def predict(ids, state):
        h, c = state
        i, f, g, o = (table[ids]+F.linear(h, net.weight_hh_l0)).chunk(4, dim=-1)
        cell = f.sigmoid()*c + i.sigmoid()*g.tanh()
        return o.sigmoid()*cell.tanh(), cell
    return predict


def search(model, encoded, lengths, beam):
    """Expand alternatives using the same duration decisions and recurrent state as greedy TDT."""
    blank = model.config.blank_token_id
    decoder = model.decoder
    predict = predict_inputs(decoder)
    frames = model.encoder_projector(encoded)
    batch, steps, hidden = frames.shape
    device = frames.device
    parent_row = torch.arange(batch, device=device)[:, None]
    at = torch.zeros(batch, beam, dtype=torch.long, device=device)
    zero = frames.new_zeros((batch, beam, hidden))
    h, c = predict(torch.full_like(at, blank), (zero, zero))
    scores = frames.new_full((batch, beam), -torch.inf)
    scores[:, 0] = 0.
    history = []
    active = at < lengths[:, None]
    stuck = torch.zeros_like(at)
    for step in range(11*steps):
        joint = F.relu(frames[parent_row, at.clamp_max(steps-1)]+decoder.decoder_projector(h))
        logits = model.joint.head(joint)
        duration = logits[:, :, blank+1:].argmax(-1)
        labels = F.log_softmax(logits[..., :blank+1], dim=-1)
        labels.masked_fill_(~active[..., None], -torch.inf)
        labels[..., blank] = torch.where(active, labels[..., blank], 0.)
        # Finished paths have one zero-cost continuation. A run of zero-duration
        # labels is finite, even if a malformed recording never produces blank.
        labels[..., :blank].masked_fill_((stuck >= 10)[..., None], -torch.inf)
        choices = scores[..., None]+labels
        scores, indices = choices.flatten(1).topk(beam, dim=-1)
        parent, token = indices//(blank+1), indices%(blank+1)
        history.append((parent, token))
        advance = duration.gather(1, parent)
        advance = torch.maximum(advance, (token == blank).long())
        at = at.gather(1, parent)+advance
        stuck = (stuck.gather(1, parent)+1)*(advance == 0)
        previous = (h[parent_row, parent], c[parent_row, parent])
        update = predict(token, previous)
        h, c = [torch.where((token != blank)[..., None], new, old)
                for old, new in zip(previous, update, strict=True)]
        active = at < lengths[:, None]
        if step % 8 == 7 and not active.any():
            break
    if active.any():
        raise RuntimeError("Token search terminated before the end of speech")
    traces = torch.stack([torch.stack(pair) for pair in history]).cpu().numpy()
    back = np.broadcast_to(np.arange(beam), (batch, beam))
    row = np.arange(batch)[:, None]
    result = []
    for parents, tokens in traces[::-1]:
        result.append(tokens[row, back])
        back = parents[row, back]
    return np.stack(result[::-1], axis=-1), scores.cpu().numpy()


def candidates(seqs, scores, words):
    # Merge distinct segmentations only after rendering the same surface words.
    out = {}
    for seq, score in zip(seqs, scores, strict=True):
        text = "".join(words[i] for i in seq if i < len(words)).replace("▁", " ").strip()
        out[text] = float(np.logaddexp(out.get(text, -np.inf), score))
    return sorted(out.items(), key=lambda p: -p[1])


def compare(greedy, options, ref):
    from rapidfuzz.distance import Levenshtein
    choices = [tokenize_for_mer(t, lang="en") for t, _ in options]
    costs = np.array([[Levenshtein.distance(a, b)/max(1, len(b)) for b in choices] for a in choices])
    posterior = np.array([s for _, s in options])
    consensus = int((costs@np.exp(posterior-posterior.max())).argmin())
    target = tokenize_for_mer(ref, lang="en")
    errors = [Levenshtein.distance(target, hyp) for hyp in choices]
    baseline = Levenshtein.distance(target, tokenize_for_mer(greedy, lang="en"))
    return np.array([baseline, errors[0], errors[consensus], min(errors)])*100./max(1, len(target))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    model, prep, words = load(args.parakeet, args.fastconformer, durations=True)
    cases = development(args)
    if args.examples:
        cases = cases[:args.examples]
    groups = defaultdict(list)
    begin = monotonic()
    for start in range(0, len(cases), args.batch):
        batch = cases[start:start+args.batch]
        features = prep([x[0] for x in batch], sampling_rate=16000, return_attention_mask=True,
                        return_tensors="pt", padding=True).to(model.device)
        out = model.encoder(**features, output_attention_mask=True)
        n = out.attention_mask.sum(-1)
        greedy, gs = search(model, out.last_hidden_state, n, 1)
        paths, ps = search(model, out.last_hidden_state, n, args.beam)
        for j, (_, ref, _, group) in enumerate(batch):
            base = candidates(greedy[j], gs[j], words)[0][0]
            alternatives = candidates(paths[j], ps[j], words)
            groups[group].append(compare(base, alternatives, ref))
        if start == 0:
            official = model.generate(**features, return_dict_in_generate=True).sequences.tolist()
            same = sum([i for i in pred if i != len(words)] == [i for i in ref if i != len(words)]
                       for pred, ref in zip(greedy[:, 0], official, strict=True))
            print("Duration matched", same, len(batch), flush=True)
        if start % (5*args.batch) == 0:
            print("Duration search", start+len(batch), len(cases), round(monotonic()-begin, 1),
                  "GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    print("Duration columns greedy search consensus oracle", flush=True)
    for group, rows in groups.items():
        print("Duration results", group, len(rows), np.mean(rows, axis=0).round(3).tolist(), flush=True)


@torch.inference_mode()
def paired_readout(args):
    """Compare frozen-encoder updates on identical signals, indexed by speaker or prompt."""
    import copy
    import json
    from validate_fleurs import recordings, summarize
    from validate_parliament_speech import examples
    from songyan_omni.data_utils import compute_normalized_mer
    from songyan_omni.english_expert import adapted

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.16)
    model, prep, words = load(args.parakeet, args.fastconformer, durations=True)
    models = [model]
    for path in args.paired:
        other = adapted((copy.deepcopy(model), prep, words), path)[0]
        if any(not torch.equal(x, y) for x, y in zip(model.encoder.parameters(),
                                                     other.encoder.parameters(), strict=True)):
            raise ValueError("Updates must keep the encoder fixed to share its frames")
        other.encoder = model.encoder
        models.append(other)
    cases = []
    for (wave, ref, _, _), speaker in examples(args.parliament):
        group = "speech22_35" if len(wave)>=22*16000 else "speech15_22"
        cases.append((wave, ref, group, speaker))
    if args.fleurs:
        excluded = set(map(tuple, json.loads((args.fleurs/"excluded.json").read_text())))
        for (wave, ref, lang, _), uid, _ in recordings(args.fleurs, excluded):
            if lang == "en":
                group = "reading15plus" if len(wave)>=15*16000 else "readingShort"
                cases.append((wave, ref, group, uid))
    cases.sort(key=lambda x: -len(x[0]))
    stats = defaultdict(list)
    for start in range(0, len(cases), args.batch):
        batch = cases[start:start+args.batch]
        inputs = prep([r[0] for r in batch], sampling_rate=16000, return_attention_mask=True,
                      return_tensors="pt", padding=True).to(model.device)
        encoded = model.encoder(**inputs, output_attention_mask=True)
        lengths = encoded.attention_mask.sum(-1)
        outputs = [search(m, encoded.last_hidden_state, lengths, 1)[0][:, 0] for m in models]
        for j, (_, ref, group, uid) in enumerate(batch):
            texts = ["".join(words[t] for t in ids[j] if t<len(words)).replace("▁", " ").strip()
                     for ids in outputs]
            values = [100*compute_normalized_mer(ref, text, lang="en") for text in texts]
            for path, value in zip(args.paired, values[1:], strict=True):
                stats[group, path].append(dict(uid=uid, original=values[0], mer=value, delta=value-values[0]))
    for (group, path), rows in stats.items():
        delta = summarize(rows, "delta")
        print("Duration paired", group, str(path), delta[:2], summarize(rows, "original")[2],
              summarize(rows, "mer")[2], delta[2:], sum(x["delta"]<0 for x in rows),
              sum(x["delta"]>0 for x in rows), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("parakeet", "fastconformer"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("data", "narration", "golden", "parliament", "fleurs"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--paired", nargs="+", type=Path, help="Check English updates against the original readout")
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--examples", type=int)
    opts = p.parse_args()
    if opts.paired:
        if not opts.parliament:
            p.error("Pass --parliament with --paired")
        paired_readout(opts)
    else:
        if not all((opts.data, opts.narration, opts.golden)):
            p.error("Specify --data, --narration and --golden for the beam comparison")
        run(opts)
