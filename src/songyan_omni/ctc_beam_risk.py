"""Train the acoustic model on the mobile prefix beam and whole-utterance edit costs."""

from itertools import chain

import numpy as np
import torch
from torch.nn import functional as F

from .ctc_beam import pause_blocks, logadd
from .ctc_choices import distance
from .data_utils import tokenize_for_mer


def compare_spans(groups, frames, pieces, reference, minimum):
    """Replace one whole acoustic span while holding the rest of the sentence fixed."""
    spans = []
    best = []
    for group in groups:
        spellings = {}
        values = []
        for ids, logp in group:
            s = "".join(pieces[k] for k in ids)
            spellings[s] = logadd(logp, spellings.get(s, -np.inf))
            values.append((ids, s))
        best.append(max(spellings, key=spellings.get))
        spans.append(values)

    truth = tokenize_for_mer(reference)
    if not truth:
        return
    first = distance(truth, tokenize_for_mer("".join(best)))
    start = 0
    for i,(options,region) in enumerate(zip(spans, pause_blocks(frames,minimum),strict=True)):
        left, right = "".join(best[:i]), "".join(best[i+1:])
        costs = {best[i]:first}
        for _,text in options:
            if text not in costs:
                costs[text] = distance(truth,tokenize_for_mer(left+text+right))
        if min(costs.values()) != max(costs.values()):
            offset = min(costs.values())
            yield start,len(region),[ids for ids,_ in options],[
                (costs[s]-offset)/max(3,len(truth)) for _,s in options]
        start += len(region)+1


def beam_expectation(logits, windows, temperature):
    """Recompute differentiable CTC probabilities on the union of each beam's symbols.

    One shared normalizer per frame cancels in the posterior over transcripts.
    Repeated IDs must use the same column, both for CTC repeats and for its backward.
    """
    if not windows:
        return logits[0,0,0]*0.
    vocabularies = []
    sizes, refs, lengths, costs, owners = [], [], [], [], []
    for i,(_,_,duration,paths,edits) in enumerate(windows):
        ids = list(dict.fromkeys(chain.from_iterable(paths)))
        columns = {t:j for j,t in enumerate(ids,1)}
        vocabularies.append([0,*ids])
        for seq,cost in zip(paths,edits,strict=True):
            refs.extend(columns[t] for t in seq)
            owners.append(i)
            costs.append(cost)
            sizes.append(duration)
            lengths.append(len(seq))
    device = logits.device
    # Normalize before repeating a region. Unused columns contribute no mass.
    width = max(map(len,vocabularies))
    vocab = torch.tensor([v+[0]*(width-len(v)) for v in vocabularies], device=device)
    unused = vocab.eq(0)
    unused[:,0] = False
    b,t = torch.tensor([(i,start) for i,start,*_ in windows],device=device).T
    times = (t[:,None]+torch.arange(max(sizes),device=device)).clamp_max(logits.shape[1]-1)
    x = logits[b[:,None,None],times[:,:,None],vocab[:,None,:]].float()
    lp = x.masked_fill(unused[:,None], -1.e4).log_softmax(-1)
    idx = torch.tensor(owners,device=device)
    target = torch.tensor(refs,device=device,dtype=torch.long)
    scores = -F.ctc_loss(lp[idx].transpose(0,1).contiguous(),target,sizes,lengths,reduction="none")
    max_beam = max(len(paths) for _,_,_,paths,_ in windows)
    offsets = torch.tensor([k for _,_,_,paths,_ in windows for k in range(len(paths))],device=device)
    matrix = scores.new_full((len(windows),max_beam),-torch.inf)
    matrix[idx,offsets] = scores
    post = (matrix/temperature).softmax(-1)[idx,offsets]
    return (post*scores.new_tensor(costs)).sum()/len(logits)


def beam_risk(logits,sizes,texts,pieces,width,temperature,minimum=40):
    """Use current model proposals, never the development or test references."""
    from ctc_training_search import segments
    with torch.no_grad():
        peak,cols = logits[...,1:].topk(8,dim=-1)
        ids = (cols+1).cpu().numpy().astype(np.uint16)
        gap = (torch.cat((logits[...,:1],peak),-1)-peak[...,:1]).float().cpu().numpy()
        windows = []
        total = 0
        for i,(n,ref) in enumerate(zip(sizes,texts,strict=True)):
            groups = segments(ids[i,:n],gap[i,:n],width,minimum)
            total += len(groups)
            for span in compare_spans(groups,gap[i,:n],pieces,ref,minimum):
                windows.append((i,*span))
    risk = beam_expectation(logits,windows,temperature)
    return risk,logits.new_tensor(len(windows)/len(texts)),logits.new_tensor(len(windows)/total)
