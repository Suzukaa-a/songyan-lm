"""Compress an aligned speech decoder in depth order and reuse the keyboard's routed experts."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .unified_moe import RMSNorm, StaticKV


def whiten(x):
    return F.rms_norm(x.float(),(x.shape[-1],),eps=1.e-6)


class AcousticAttention(nn.Module):
    """Keep each selected head intact. A fixed frame cache is part of the optional audio path."""
    def __init__(self, width, source, heads, dim=64):
        super().__init__()
        self.heads,self.dim = heads,dim
        self.q = nn.Linear(width,heads*dim)
        self.kv = nn.Linear(source,2*heads*dim)
        self.out = nn.Linear(heads*dim,width)

    def prepare(self,z):
        k,v = self.kv(z).unflatten(-1,(2,self.heads,self.dim)).unbind(2)
        return k.transpose(1,2),v.transpose(1,2)

    def forward(self,x,*,memory=None,mask=None,history=None):
        q = self.q(x).unflatten(-1,(self.heads,self.dim)).transpose(1,2)
        causal = memory is None and history is None and mask is None and x.size(1)>1
        k,v = memory if memory is not None else self.prepare(x)
        if isinstance(history,StaticKV):
            history.key.index_copy_(2,history.position,k)
            history.value.index_copy_(2,history.position,v)
            k,v = history.key,history.value
        elif history is not None:
            k,v = (torch.cat((a,b),2) for a,b in zip(history,(k,v),strict=True))
        out = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal)
        return self.out(out.transpose(1,2).flatten(2)),(k,v)


class AlignedBlock(nn.Module):
    def __init__(self, width, source, self_heads, cross_heads, inner, use_experts, dim=64):
        super().__init__()
        self.self_norm = RMSNorm(width)
        self.attn = AcousticAttention(width,width,self_heads,dim)
        self.cross_norm = RMSNorm(width)
        self.read = AcousticAttention(width,source,cross_heads,dim)
        self.ffn_norm = RMSNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width,inner),nn.GELU(),nn.Linear(inner,width))
        self.moe_in = self.moe_out = None
        if use_experts:
            self.moe_in = nn.Linear(width,width,bias=False)
            self.moe_out = nn.Linear(width,width,bias=False)
            nn.init.orthogonal_(self.moe_in.weight)
            nn.init.normal_(self.moe_out.weight,std=.0002)

    def forward(self,x,memory,mask,*,experts=None,route=None,state=None,live=None,use_moe=True):
        fixed = isinstance(state,StaticKV)
        self_out,cache = self.attn(self.self_norm(x),history=state,mask=live)
        x = x + self_out
        context,_ = self.read(self.cross_norm(x),memory=memory,mask=mask)
        x = x + context
        n = self.ffn_norm(x)
        x = x + self.mlp(n)
        prior = None
        if self.moe_in is not None and use_moe:
            # An acoustic state enters the very same experts and router as a typed prefix.
            # Fitting the two linear maps keeps speech gradients out of the keyboard's gate.
            v,_,prior = experts(self.moe_in(n),router_group_targets=route,fixed=fixed)
            x = x + self.moe_out(v)
        return x,cache,prior


class ReducedDecoder(nn.Module):
    def __init__(self,width,source,depth,self_heads,cross_heads,inner,symbols,capacity=512,dim=64):
        super().__init__()
        self.layers = nn.ModuleList(AlignedBlock(width,source,self_heads,cross_heads,inner,0<i<depth-1,dim)
                                    for i in range(depth))
        self.register_buffer("positions",torch.zeros(capacity,width))
        self.register_buffer("basis",torch.empty(source,width))
        self.register_buffer("teacher_ids",torch.zeros(symbols,dtype=torch.long))
        self.register_buffer("student_ids",torch.zeros(symbols,dtype=torch.long))
        self.register_buffer("index",torch.ones(65536,dtype=torch.long))
        self.input_delta = nn.Parameter(torch.zeros(symbols,width))
        self.final = RMSNorm(width)
        self.output_delta = nn.Parameter(torch.zeros(symbols-2,width))
        self.bias = nn.Parameter(torch.zeros(symbols-2))

    def bind(self,native,shared):
        self.teacher_ids.copy_(torch.as_tensor(native))
        self.student_ids.copy_(torch.as_tensor(shared))
        self.index[self.teacher_ids] = torch.arange(len(native),device=self.index.device)

    def table(self,weights):
        base = weights[self.student_ids].float()
        return base+self.input_delta,base[2:]+self.output_delta

    def memory(self,audio):
        return [layer.read.prepare(audio) for layer in self.layers]

    def forward(self,keyboard,x,tables,memory,mask,*,route=None,cache=None,position=None,live=None,
                compare=None,selected=None,experts=True):
        if position is None:
            pos = self.positions[:x.size(1)]
        else:
            pos = self.positions.index_select(0,position)
        h = F.embedding(x,tables[0])+pos
        new_cache = []
        priors,losses = [],[]
        for i,layer in enumerate(self.layers):
            bank = keyboard.net.layers[i-1].moe if layer.moe_in is not None else None
            h,s,loss = layer(h,memory[i],mask,experts=bank,route=route,
                              state=None if cache is None else cache[i],live=live,use_moe=experts)
            new_cache.append(s)
            if loss is not None:
                priors.append(loss)
            if compare is not None and i in compare:
                predicted = h.flatten(0,1).index_select(0,selected)
                target = compare[i].float()
                scale = target.square().mean(-1).clamp_min(1.e-7)
                losses.append(((predicted.float()-target).square().mean(-1)/scale).mean())
        if selected is not None:
            h = h.flatten(0,1).index_select(0,selected)
        z = F.linear(self.final(h),tables[1],self.bias)
        zero = h.new_zeros(())
        return z,new_cache,(torch.stack(priors).mean() if priors else zero),(torch.stack(losses).mean() if losses else zero)

