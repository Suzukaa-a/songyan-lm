"""Initialize a thin decoder from aligned activations, with no references from the test set."""

import torch
from torch.nn import functional as F

from .aed_transfer import END
from .speech_projection import whiten
from .structured import retained_groups


def augment(x):
    return F.pad(x,(0,1),value=1.)


def fit(gram,cross,ridge):
    lhs = gram.clone()
    diag = lhs.diagonal()[:-1]
    diag.add_(diag.mean().clamp_min(1.e-6)*ridge)
    return torch.linalg.solve(lhs,cross)


def after_projection(original, indices, basis, stats, ridge):
    # Include a constant column so that dropping channels does not move the residual mean.
    ix = torch.cat([indices,indices.new_tensor([original.in_features])])
    gram = stats.index_select(0,ix)
    projected = original.weight.float().T @ basis
    coeff = torch.zeros((original.in_features+1,basis.size(1)),device=basis.device)
    coeff[:-1] = projected
    if original.bias is not None:
        coeff[-1] = original.bias.float() @ basis
    keep = coeff[ix]
    # Only predict the omitted contribution. The ridge must not shrink surviving columns.
    coeff[ix] = 0
    solution = keep + fit(gram.index_select(1,ix),gram @ coeff,ridge)
    return solution[:-1].T,solution[-1]


def before_projection(original, indices, expansion):
    coeff = expansion @ original.weight[indices].float().T
    if original.bias is not None:
        coeff[-1] += original.bias[indices].float()
    return coeff[:-1].T,coeff[-1]


def assign(layer,values):
    layer.weight.copy_(values[0])
    layer.bias.copy_(values[1])


def transfer_component(target,source,basis,expand,stats,ridge,*,audio=False):
    attn = hasattr(target,"kv")
    full = source.fc if attn else source.w_2
    head = target.dim if attn else 1
    count = target.heads if attn else target[0].out_features
    gram = stats[:-1,:-1]
    impact = basis.T @ full.weight.float()
    ids = retained_groups(gram,impact,head,count)
    assign(target.out if attn else target[2],after_projection(full,ids,basis,stats,ridge))
    if not attn:
        assign(target[0],before_projection(source.w_1,ids,expand))
        return
    assign(target.q,before_projection(source.w_qs,ids,expand))
    if audio:
        key = source.w_ks.weight[ids].float(),torch.zeros(len(ids),device=ids.device)
        val = source.w_vs.weight[ids].float(),source.w_vs.bias[ids].float()
    else:
        key = before_projection(source.w_ks,ids,expand)
        val = before_projection(source.w_vs,ids,expand)
    assign(target.kv,tuple(torch.cat(t) for t in zip(key,val,strict=True)))


class ProjectionStats:
    def __init__(self,decoder):
        self.device=decoder.tgt_word_emb.weight.device
        size=decoder.tgt_word_emb.weight.size(1)
        self.gram=torch.zeros(size,size,device=self.device)
        self.inputs,self.hidden={},{}
        self.norms = {"end":decoder.layer_norm_out}
        self.outputs = {}
        for i,b in enumerate(decoder.layer_stack):
            self.norms[i,"self"] = b.self_attn_norm
            self.norms[i,"audio"] = b.cross_attn_norm
            self.norms[i,"ffn"] = b.mlp_norm
            self.outputs[i,"self"] = b.self_attn.fc
            self.outputs[i,"audio"] = b.cross_attn.fc
            self.outputs[i,"ffn"] = b.mlp.w_2

    def select(self,x):
        return x.flatten(0,1).index_select(0,self.active).float()

    def directions(self,layer,args):
        x=self.select(args[0])
        x=x-x.mean(-1,keepdim=True)
        r=whiten(x)
        self.gram.addmm_(r.T,r)

    def branch(self,key):
        def collect(layer,args):
            x=augment(self.select(args[0]))
            if key not in self.hidden:
                self.hidden[key]=x.new_zeros(x.size(1),x.size(1))
            self.hidden[key].addmm_(x.T,x)
        return collect

    def expansion(self,key,basis):
        def collect(layer,args,output):
            x=augment(whiten(self.select(args[0]) @ basis))
            y=self.select(output)
            if key not in self.inputs:
                self.inputs[key]=(x.new_zeros(x.size(1),x.size(1)),x.new_zeros(x.size(1),y.size(1)))
            gram,cross=self.inputs[key]
            gram.addmm_(x.T,x)
            cross.addmm_(x.T,y)
        return collect

    def collect(self,guide,batches,basis=None):
        if basis is None:
            hooks=[n.register_forward_pre_hook(self.directions) for n in self.norms.values()]
        else:
            hooks=[n.register_forward_hook(self.expansion(k,basis)) for k,n in self.norms.items()]
            hooks.extend(n.register_forward_pre_hook(self.branch(k)) for k,n in self.outputs.items())
        try:
            for features,mask,x,y in batches:
                self.active=(y>=END).flatten().nonzero().flatten()
                guide.predict(features,mask,x)
        finally:
            for hook in hooks:
                hook.remove()


@torch.no_grad()
def project(student,keyboard,guide,batches,ridge=.006):
    dec=guide.decoder
    stats=ProjectionStats(dec)
    stats.collect(guide,batches)
    width=student.basis.size(1)
    lam,rotation=torch.linalg.eigh(stats.gram)
    basis=rotation[:,-width:]
    # All residuals are centered in the source coordinate system. Exclude numerical drift
    # along the constant vector that the original pre-layer norms remove.
    basis=torch.linalg.qr(basis-basis.mean(0)).Q
    student.basis.copy_(basis)
    print("Calibration tokens",sum(int((a[-1]>=END).sum()) for a in batches),
          "retained energy",round(float(lam[-width:].sum()/lam.sum()),4),flush=True)
    stats.collect(guide,batches,basis)
    def solve(key):
        return fit(*stats.inputs[key],ridge)
    for i,(old,new) in enumerate(zip(dec.layer_stack,student.layers,strict=True)):
        for name,source,target in (("self",old.self_attn,new.attn),("audio",old.cross_attn,new.read),
                                    ("ffn",old.mlp,new.mlp)):
            transfer_component(target,source,basis,solve((i,name)),stats.hidden.pop((i,name)),
                               ridge,audio=name=="audio")
    labels=student.teacher_ids
    original=dec.tgt_word_emb.weight[labels].float()
    shared=keyboard.embed.weight[student.student_ids].float()
    student.input_delta.copy_((original*dec.scale)@basis-shared)
    n=student.positions.size(0)
    student.positions.copy_(dec.positional_encoding(labels.new_zeros(1,n)).squeeze(0).float()@basis)
    out=solve("end")@original[2:].T
    student.output_delta.copy_(out[:-1].T-shared[2:])
    student.bias.copy_(out[-1])

