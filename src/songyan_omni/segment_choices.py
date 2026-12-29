"""Keep the acoustic context and the exact text boundary for each competing span."""

import numpy as np

from .ctc_beam import block_candidates, pause_blocks
from .ctc_choices import distance
from .data_utils import tokenize_for_mer


def window_tokens(tok, left, part, right):
    # Byte boundaries survive English wordpieces that merge across a cut.
    raw = left + part + right
    text = raw.strip()
    ids = tok.encode(text)
    first = len(left.encode()) - len(raw[:len(raw)-len(raw.lstrip())].encode())
    end = first + len(part.encode())
    starts = [0]
    for k in ids:
        starts.append(starts[-1]+len(tok.id_to_bytes[k]))
    lo = sum(x <= first for x in starts[1:])
    hi = sum(x < end for x in starts[:-1])
    return ids, lo, hi


def spans(tok, frames, *, text=None, width=12, minimum=40, context=18, margin=8.):
    groups = block_candidates(frames, tok.decode, width, minimum)
    fixed = [max(g, key=g.get) for g in groups]
    truth = tokenize_for_mer(text) if text is not None else None
    offset = 0
    for j, (group, window) in enumerate(zip(groups, pause_blocks(frames, minimum), strict=True)):
        # Blank frames at the cut are excluded by pause_blocks. Keep the frame indices absolute.
        indices = [offset+i for i, (gap, _) in enumerate(window) if gap < 5.]
        if not indices and window:
            indices = [offset+min(range(len(window)), key=lambda i: window[i][0])]
        offset += len(window)+1
        left, right = "".join(fixed[:j]), "".join(fixed[j+1:])
        top = group[fixed[j]]
        choices = []
        for part, acoustic in sorted(group.items(), key=lambda r: -r[1]):
            if top-acoustic > margin:
                break
            sentence = (left+part+right).strip()
            error = distance(truth, tokenize_for_mer(sentence)) if truth is not None else None
            tokens, lo, hi = window_tokens(tok, left[-context:], part, right[:context])
            choices.append((part, sentence, dict(tokens=tokens, lo=lo, hi=hi,
                                                score=round(acoustic-top, 5), cost=error)))
        if truth is not None:
            costs = [row["cost"] for _, _, row in choices]
            if not truth or min(costs) == max(costs) or costs[0] > len(truth)*.7+1:
                continue
            for _, _, row in choices:
                row["cost"] -= min(costs)
        yield indices, choices


def sparse_frames(ids, scores):
    return [(r[0], list(zip(ks, r[1:], strict=True)))
            for ks, r in zip(np.asarray(ids).tolist(), np.asarray(scores).tolist(), strict=True)]
