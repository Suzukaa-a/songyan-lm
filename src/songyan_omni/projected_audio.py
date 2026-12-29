"""A width-reduced acoustic tower with a separate coordinate system for each Conformer block."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .unified_moe import RMSNorm


def relative_indices(x):
    # A query at i sees key j at position (T - 1) - i + j in the sinusoid table.
    n,h,t,_=x.shape
    padded=F.pad(x,(1,0))
    return padded.reshape(n,h,-1)[:,:,t:].reshape_as(x)[...,:t]


class FrameAttention(nn.Module):
    def __init__(self,width,heads,pos_dim,dim=64):
        super().__init__()
        self.heads,self.dim=heads,dim
        self.norm=RMSNorm(width)
        self.qkv=nn.Linear(width,3*heads*dim)
        self.pos=nn.Linear(pos_dim,heads*dim,bias=False)
        self.content_bias=nn.Parameter(torch.zeros(heads,dim))
        self.position_bias=nn.Parameter(torch.zeros(heads,dim))
        self.out=nn.Linear(heads*dim,width)

    def forward(self,x,pos,mask):
        q,k,v=self.qkv(self.norm(x)).unflatten(-1,(3,self.heads,self.dim)).transpose(1,3).unbind(2)
        relative=self.pos(pos).unflatten(-1,(self.heads,self.dim)).transpose(1,2)
        a=self.content_bias.to(q.dtype)[:,None]
        b=self.position_bias.to(q.dtype)[:,None]
        bias=relative_indices((q+b)@relative.transpose(-2,-1))
        scores=((q+a)@k.transpose(-2,-1)+bias)*(self.dim**-.5)
        p=scores.masked_fill(~mask[:,None],-torch.inf).softmax(-1)
        return self.out((p@v).transpose(1,2).flatten(2))


class FrameConv(nn.Module):
    def __init__(self,width,channels,kernel):
        super().__init__()
        self.norm=RMSNorm(width)
        self.project=nn.Linear(width,channels*2)
        self.temporal=nn.Conv1d(channels,channels,kernel,padding=kernel//2,groups=channels,bias=False)
        self.scale=nn.LayerNorm(channels)
        self.out=nn.Linear(channels,width)

    def forward(self,x,valid):
        x=F.glu(self.project(self.norm(x)),dim=-1)*valid
        x=self.temporal(x.transpose(1,2)).transpose(1,2)
        return self.out(F.silu(self.scale(x)))*valid


class ProjectedFrameBlock(nn.Module):
    def __init__(self,width,ffn,heads,pos_dim,channels,kernel,dim=64):
        super().__init__()
        def feed_forward():
            return nn.Sequential(RMSNorm(width),nn.Linear(width,ffn),nn.SiLU(),nn.Linear(ffn,width))
        self.first=feed_forward()
        self.attn=FrameAttention(width,heads,pos_dim,dim)
        self.conv=FrameConv(width,channels,kernel)
        self.last=feed_forward()
        self.rotate=nn.Sequential(RMSNorm(width),nn.Linear(width,width))

    def forward(self,x,pos,mask):
        x=x+.5*self.first(x)
        x=x+self.attn(x,pos,mask)
        x=x+self.conv(x,mask.transpose(1,2))
        x=x+.5*self.last(x)
        return self.rotate(x)


class ProjectedEncoder(nn.Module):
    def __init__(self,source,*,width=640,ffn=2048,heads=10,channels=1024):
        super().__init__()
        size=source.odim
        self.stem=deepcopy(source.input_preprocessor.conv).float().requires_grad_(False)
        self.project=nn.Linear(source.input_preprocessor.out.in_features,width)
        self.layers=nn.ModuleList(ProjectedFrameBlock(
            width,ffn,heads,size,channels,layer.conv.depthwise_conv.kernel_size[0],layer.mhsa.d_k)
            for layer in source.layer_stack)
        self.out=nn.Linear(width,size)
        self.width=width
        self.register_buffer("basis",torch.zeros(len(self.layers)+1,size,width),persistent=False)
        self.register_buffer("pos",source.positional_encoding.pe.detach().clone().float(),persistent=False)

    def forward(self,feats,lengths,teacher=None):
        # Six right context frames and two stride-two windows preserve the native 25 Hz clock.
        x=self.stem(F.pad(feats.unsqueeze(1),(0,0,0,6)))
        x=self.project(x.transpose(1,2).flatten(2).float())
        t=x.size(1)
        mask=torch.arange(t,device=x.device)[None,None]*4<lengths[:,None,None]
        mid=self.pos.size(1)//2
        pos=self.pos[:,mid-t+1:mid+t]
        losses=[]
        for i,layer in enumerate(self.layers):
            x=layer(x,pos,mask)
            if teacher is not None:
                target=teacher[i]
                error=(x.float()-target.float()).square().mean(-1)
                norm=target.float().square().mean(-1)
                losses.append((error*mask[:,0]).sum()/(norm*mask[:,0]).sum().clamp_min(1.e-6))
        return self.out(x),mask,(torch.stack(losses) if losses else None)

