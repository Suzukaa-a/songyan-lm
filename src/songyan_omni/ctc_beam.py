"""CTC prefix search over a sparse acoustic lattice, without language-model scores."""

import math


def logadd(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a-b)))


def prefix_beam(frames, width):
    """Each frame supplies a blank logit followed by (token, logit) pairs for nonblanks.

    Logit offsets are shared by every path through an utterance and cancel when ranking.
    A repeat advances the output only if the preceding alignment ended on a blank.
    """
    zero = -math.inf
    active = {(): (0., zero)}
    for blank, tokens in frames:
        next_frame = {}
        for prefix, (ended, live) in active.items():
            total = logadd(ended, live)
            row = next_frame.setdefault(prefix, [zero, zero])
            row[0] = total + blank
            for token, weight in tokens:
                repeat = prefix and prefix[-1] == token
                if repeat:
                    row[1] = logadd(row[1], live+weight)
                score = ended if repeat else total
                if score == zero:
                    continue
                entry = next_frame.setdefault(prefix+(token,), [zero, zero])
                entry[1] = logadd(entry[1], score+weight)
        active = dict(sorted(next_frame.items(), key=lambda item: logadd(*item[1]), reverse=True)[:width])
    return [(seq, logadd(*mass)) for seq, mass in active.items()]


def pause_blocks(frames, min_frames, min_gap=4.):
    """Split on a confident CTC blank so adjacent blocks can emit the same token.

    A forced blank has constant weight across all surviving paths. Long stretches
    without a reliable pause stay intact, including the end of the utterance.
    """
    start = 0
    while start + 2 * min_frames < len(frames):
        end = min(start + 2 * min_frames, len(frames) - min_frames - 1)
        cut = max(range(start + min_frames, end + 1), key=lambda j: frames[j][0])
        if frames[cut][0] < min_gap:
            cut = next((j for j in range(end + 1, len(frames) - min_frames)
                        if frames[j][0] >= min_gap), None)
            if cut is None:
                break
        yield frames[start:cut]
        start = cut + 1
    yield frames[start:]


def block_candidates(frames, decode, width, min_frames):
    """Keep spaces at both ends of a block until after joining the transcript."""
    blocks = []
    for block in pause_blocks(frames, min_frames):
        row = {}
        for ids, mass in prefix_beam(block, width):
            text = decode(ids)
            row[text] = logadd(row.get(text, -math.inf), mass)
        blocks.append(row)
    return blocks


def windows(blocks, context):
    best = [max(b, key=b.get) for b in blocks]
    for j, block in enumerate(blocks):
        left = "".join(best[:j])[-context:] if context else ""
        right = "".join(best[j+1:])[:context]
        yield [(part, score, (left + part + right).strip()) for part, score in block.items()]


def path_likelihoods(logits, sizes, owners, paths):
    """Exact CTC log probabilities for a list of paths sharing acoustic evidence.

    Gather only the requested symbols. Repeated, non-adjacent occurrences need
    the same emission weight but have independent positions in the forward sum.
    """
    import torch
    from torch.nn.functional import ctc_loss
    from .acoustic_alignment import position_targets

    device = logits.device
    width = max(map(len, paths))
    columns = torch.tensor([[0, *p, *([0]*(width-len(p)))] for p in paths], device=device)
    rows = torch.tensor(owners, device=device)
    frame = torch.arange(logits.size(1), device=device)
    selected = logits[rows[:, None, None], frame[None, :, None], columns[:, None, :]]
    probs = selected.float()-logits.float().logsumexp(-1)[rows, :, None]
    targets = torch.tensor([i for p in paths for i in position_targets(p)], dtype=torch.long, device=device)
    return -ctc_loss(probs.transpose(0, 1).contiguous(), targets, [sizes[i] for i in owners],
                     list(map(len, paths)), reduction="none")

