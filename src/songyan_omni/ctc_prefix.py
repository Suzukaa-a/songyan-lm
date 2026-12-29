"""Score the next spoken symbol against all monotonic frame alignments in one pass."""

import torch
from torch.nn import functional as F


def lexical_frames(logits,silence):
    """Both blank and the non-printing silence token end the preceding lexical run."""
    scores=logits.float().log_softmax(-1)
    if silence is not None:
        scores[...,0]=torch.logaddexp(scores[...,0],scores[...,silence])
        scores[...,silence]=-torch.inf
    return scores


class FramePrefix:
    """The state covers frames 0 through T. Emit probabilities use frames 1 through T."""

    def __init__(self,log_probs,lengths):
        self.logp = log_probs
        self.lengths = lengths.long().view(-1,1)
        self.valid = torch.arange(log_probs.size(1),device=log_probs.device)[None] < self.lengths
        blanks = log_probs[:,:,0].float()
        self.initial = F.pad(blanks.cumsum(1),(1,0))
        self.blank = self.initial.clone()
        self.nonblank = torch.full_like(self.blank,-torch.inf)
        self.last = torch.zeros_like(self.lengths)

    def reset(self):
        self.blank.copy_(self.initial)
        self.nonblank.fill_(-torch.inf)
        self.last.zero_()

    def reach(self,labels):
        # The same consecutive label must be separated from its predecessor by a blank.
        prev = torch.logaddexp(self.blank[:,:-1],self.nonblank[:,:-1])
        return torch.where((self.last==labels)[:,None,:],self.blank[:,:-1,None],prev[:,:,None])

    def scores(self,labels):
        prob = self.logp.gather(2,labels[:,None,:].expand(-1,self.logp.size(1),-1)).float()
        starts = (prob+self.reach(labels)).masked_fill(~self.valid[:,:,None],-torch.inf)
        score = starts.logsumexp(1)
        end = torch.logaddexp(self.blank,self.nonblank).gather(1,self.lengths)
        return score,end

    def advance(self,symbol):
        label = symbol.view(-1,1)
        token = self.logp.gather(2,label[:,None,:].expand(-1,self.logp.size(1),-1))[:,:,0].float()
        # The cumsum differences are products of repeated emissions or trailing blanks.
        # These scans replace a Python loop over the full length of the recording.
        repeat = F.pad(token.cumsum(1),(1,0))
        enter = self.reach(label).squeeze(-1)
        n = repeat[:,1:]+torch.logcumsumexp(enter-repeat[:,:-1],1)
        n = F.pad(n,(1,0),value=-torch.inf)
        b = self.initial[:,1:]+torch.logcumsumexp(n[:,:-1]-self.initial[:,:-1],1)
        self.nonblank.copy_(n)
        self.blank.copy_(F.pad(b,(1,0),value=-torch.inf))
        self.last.copy_(label)

    def choose(self,logits,native,weight,top):
        # ASR column zero means EOS. The tensors above use native CTC IDs, with blank at zero.
        vals,ids = logits[:,1:].float().topk(top,dim=-1)
        labels = native[ids+3]
        extensions,end = self.scores(labels)
        ctc = torch.cat([end,extensions],1)
        acoustic = torch.cat([logits[:,:1].float(),vals],1)
        index = ((1.-weight)*acoustic+weight*ctc).argmax(1,keepdim=True)
        choice = F.pad(ids+1,(1,0)).gather(1,index)
        self.advance(native[choice+2])
        return choice

