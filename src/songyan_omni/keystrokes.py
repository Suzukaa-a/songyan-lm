"""Bidirectional key encoder and monotonic, whole-string spelling scores."""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


LAYOUTS = ("full_pinyin", "flypy", "nine")
ALPHABETS = ("abcdefghijklmnopqrstuvwxyz", "abcdefghijklmnopqrstuvwxyz", "23456789")
OFFSETS = (1,27,53)
TO_NINE = str.maketrans(ALPHABETS[0],"22233344455566677778889999")
DILATIONS = (1,1,2,4,8,4,1)
PHRASE_DISTANCES = (1,1,2,4,2,1)


def encode_keys(layout, keys):
    mode = LAYOUTS.index(layout)
    return [OFFSETS[mode] + ALPHABETS[mode].index(key) for key in keys]


class KeyBlock(nn.Module):
    def __init__(self, width, distance):
        super().__init__()
        self.distance = distance
        self.norm = nn.RMSNorm(width,eps=1e-5)
        self.mix = nn.Linear(3*width,width,bias=False)
        self.ff_norm = nn.RMSNorm(width,eps=1e-5)
        self.expand = nn.Linear(width,4*width,bias=False)
        self.reduce = nn.Linear(2*width,width,bias=False)

    def forward(self,x,valid):
        # Mask after every block. A pad position could otherwise relay a key
        # back to another position on the other side of the same utterance.
        d = self.distance
        n = x.size(1)
        z = self.norm(x).to(x.dtype)
        pair = F.pad(z,(0,0,d,d))
        x = x + self.mix(torch.cat([pair[:,:n],z,pair[:,2*d:]],-1))
        a,b = self.expand(self.ff_norm(x).to(x.dtype)).chunk(2,-1)
        return (x+self.reduce(F.silu(a)*b))*valid


class KeyEncoder(nn.Module):
    def __init__(self,classes,width=192,distances=DILATIONS):
        super().__init__()
        self.letters = nn.Embedding(61,width,padding_idx=0)
        self.blocks = nn.ModuleList(KeyBlock(width,d) for d in distances)
        self.norm = nn.RMSNorm(width,eps=1e-5)
        self.classifier = nn.Linear(width,classes+1)
        with torch.no_grad():
            for b in self.blocks:
                b.mix.weight.div_(sqrt(len(self.blocks)))
                b.reduce.weight.div_(sqrt(len(self.blocks)))
            self.classifier.bias[0] = 7.

    def forward(self,keys):
        x = self.letters(keys)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        mask = keys.ne(0).unsqueeze(-1)
        for block in self.blocks:
            x = block(x,mask)
        return self.norm(x).to(x.dtype)


class PhraseScorer(nn.Module):
    """Assign one contextual score to a whole Han candidate, including its suffix."""
    def __init__(self,classes,width=128,distances=PHRASE_DISTANCES):
        super().__init__()
        self.glyphs = nn.Embedding(classes+1,width,padding_idx=0)
        self.blocks = nn.ModuleList(KeyBlock(width,d) for d in distances)
        self.norm = nn.RMSNorm(width,eps=1e-5)
        self.energy = nn.Linear(width,1,bias=False)
        with torch.no_grad():
            for block in self.blocks:
                block.mix.weight.div_(sqrt(len(self.blocks)))
                block.reduce.weight.div_(sqrt(len(self.blocks)))

    def forward(self,words):
        inputs = words.flatten(0,-2)
        valid = inputs.ne(0).unsqueeze(-1)
        x = self.glyphs(inputs)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        for block in self.blocks:
            x = block(x,valid)
        values = self.energy(self.norm(x).to(x.dtype)).float()
        return (values*valid).sum((1,2)).view(words.shape[:-1])


def sequence_scores(logits, labels, lengths):
    """Sum alignments that consume each key once and emit zero or one character.

    Scores are relative to all blanks. The softmax partition function cancels
    exactly, so the phone needs only the blank and the candidate rows. Repeated
    characters are separate emissions, even on consecutive keys.
    """
    n,width = labels.shape
    prev = logits.new_full((n,width+1),-torch.inf)
    prev[:,0] = 0.
    for t in range(len(logits)):
        edges = logits[t,labels] - logits[t,0]
        new = torch.logaddexp(prev[:,1:],prev[:,:-1]+edges)
        prev = torch.cat((prev[:,:1],new),1)
    return prev.gather(1,lengths[:,None]).squeeze(1)
