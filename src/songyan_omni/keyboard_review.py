"""Use the frozen keyboard MoE to choose characters in an acoustic homophone set."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import re

import torch
from torch import nn
from torch.nn import functional as F

from .attention_adaptation import LowRank
from .tokenizer import VOCAB_SIZE


@dataclass
class Pronunciations:
    phone: torch.Tensor
    classes: torch.Tensor
    target: torch.Tensor
    candidates: torch.Tensor
    glyphs: torch.Tensor

    @classmethod
    def build(cls,pairs):
        groups = defaultdict(list)
        for word,phone in pairs:
            groups[phone].append(word)
        ambiguous = {p:sorted(set(ids)) for p,ids in groups.items() if len(set(ids))>1}
        glyphs = [0]
        keys = torch.zeros(VOCAB_SIZE,dtype=torch.long)
        classes = torch.zeros_like(keys)
        labels = torch.full_like(keys,-100)
        indices = torch.zeros((1+len(ambiguous),max(map(len,ambiguous.values()))),dtype=torch.long)
        for i,p in enumerate(sorted(ambiguous),1):
            ids = ambiguous[p]
            keys[ids] = p
            classes[ids] = i
            labels[ids] = torch.arange(len(ids))
            indices[i,:len(ids)] = torch.arange(len(glyphs),len(glyphs)+len(ids))
            glyphs.extend(ids)
        return cls(keys,classes,labels,indices,torch.tensor(glyphs,dtype=torch.long))

    @classmethod
    def from_tokenizer(cls,tok):
        from pypinyin import Style, lazy_pinyin

        def pairs():
            for char,word in tok.unicode_char_to_id.items():
                if re.fullmatch("[一-鿿]",char):
                    phone = tok.pinyin_to_id.get(lazy_pinyin(char,style=Style.NORMAL)[0])
                    if phone:
                        yield word,phone
        return cls.build(pairs())

    def to(self,device):
        return Pronunciations(*(t.to(device) for t in (self.phone,self.classes,self.target,self.candidates,self.glyphs)))


class KeyboardReview(nn.Module):
    """Install residual projections only during a whole-utterance speech review."""

    def __init__(self,net,rank=16):
        super().__init__()
        self.paths = [f"layers.{i}.attn.{part}_proj" for i in range(len(net.layers))
                      for part in ("q","k","v","o")]
        self.updates = nn.ModuleList(LowRank(net.get_submodule(k),rank,False) for k in self.paths)
        self.bias = nn.Parameter(torch.zeros(VOCAB_SIZE))
        self.query = nn.Linear(net.cfg.d_model,net.cfg.d_model,bias=False)
        nn.init.zeros_(self.query.weight)
        self.spec = dict(rank=rank,dim=net.cfg.d_model,layers=len(net.layers),vocab=net.cfg.vocab_size,
                         heads=net.cfg.n_heads,kv_heads=net.cfg.n_kv_heads,mode="pronunciation",version=1)

    def forward(self,net,table,words,positions):
        raw = words.reshape(-1)[positions]
        phones = table.phone[raw]
        # The model sees the same syllable for every candidate, including the
        # first hypothesis. Neither direction sees the proposed spelling.
        x = words.reshape(-1).scatter(0,positions,phones).reshape_as(words)
        projected = self.encode(net,words,positions,net.embed_tokens(x))
        # The shared readout only needs entries in the current syllable.
        scores = F.linear(projected,net.embed_tokens.weight[table.glyphs]).float()+self.bias[table.glyphs]
        candidates = table.candidates[table.classes[raw]]
        return scores.gather(1,candidates).masked_fill(candidates==0,-1.e4)

    def encode(self,net,words,positions,h):
        valid = words.ne(0)
        cos,sin = net._get_rope(0,words.shape[1],words.device)
        with ExitStack() as stack:
            for path,update in zip(self.paths,self.updates,strict=True):
                stack.enter_context(net.get_submodule(path).register_forward_hook(update.add))
            for block in net.layers:
                h,_,_,_ = block(h,cos,sin,key_mask=valid,valid=valid,bidirectional=True)
        hidden = net.final_norm(h.flatten(0,1)[positions])
        return hidden+self.query(hidden)


class AcousticReview(KeyboardReview):
    """Fuse the sounds of up to eight CTC alternatives with the keyboard's context."""

    def __init__(self,net,rank=16):
        super().__init__(net,rank)
        self.spec = dict(self.spec,mode="acoustic_options",version=2,choices=8)
        self.combine = nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.combine[-1].weight)
        nn.init.zeros_(self.combine[-1].bias)

    def forward(self,net,table,words,positions,ids,costs):
        valid = ids.ne(0)
        phones = table.phone[ids]
        # For a word without a dedicated pronunciation the observed token is
        # still a valid acoustic feature. Equal readings share a single input.
        phones = torch.where(phones!=0,phones,ids)
        weights = (-costs/2.).masked_fill(~valid,-torch.inf).softmax(-1)
        sound = (net.embed_tokens(phones).float()*weights[...,None]).sum(1)
        h = net.embed_tokens(words)
        h = h.flatten(0,1).index_copy(0,positions,sound.to(h.dtype)).view_as(h)
        q = self.encode(net,words,positions,h)
        logits = (net.embed_tokens(ids).float()*q[:,None].float()).sum(-1)+self.bias[ids]
        # Center all scores on the actual first-pass spelling. Acoustic
        # alternatives missing from the lexicon cannot become output tokens.
        lm = (logits-logits[:,:1]).clamp(-22.,22.)
        same = phones.eq(phones[:,:1])
        rank = torch.arange(ids.size(1),device=ids.device)[None,:].expand_as(ids)
        features = torch.stack([lm/4.,costs/4.,same.float(),rank.float()/7.,
                                rank.eq(0).float(),weights,weights[:,:1].expand_as(costs),
                                ((logits-logits.masked_fill(~valid,-torch.inf).amax(1,keepdim=True))/4.).clamp(-8.,0.)],-1)
        fused = self.combine(features).squeeze(-1).float()
        return (lm/1.6-costs+fused).masked_fill(~valid,-1.e4)


def masked_batch(words,table,rate,noise):
    # The number of real characters varies between short keyboard phrases and
    # long passages. Padding and characters without alternatives are never targets.
    can_choose = table.classes[words].ne(0)
    counts = can_choose.sum(1)
    wanted = (counts*rate).round().long().clamp_min(1)
    r = torch.rand(words.shape,device=words.device)
    order = r.masked_fill(~can_choose,-1).argsort(1,descending=True)
    selected = can_choose & (order.argsort(1)<wanted[:,None])
    slots = selected.flatten().nonzero().flatten()
    labels = table.target[words.flatten()[slots]]
    if noise:
        # Corrupt some unscored neighbours so the model learns on imperfect transcripts.
        groups = table.classes[words]
        size = table.candidates.ne(0).sum(1)[groups]
        sample = (torch.rand(words.shape,device=words.device)*size).long()
        replacements = table.glyphs[table.candidates[groups,sample]]
        words = torch.where(can_choose & ~selected & (r<noise),replacements,words)
    return words,slots,labels
