"""Fit narrow Conformer blocks in the coordinates of their own acoustic states."""

from __future__ import annotations

import torch

from .project_aed import augment, assign, after_projection, before_projection, fit
from .speech_projection import whiten
from .structured import retained_groups


def basis_from_frames(x,width):
    # The original block ends with a layer norm. A constant offset across all channels
    # cannot reach the next residual, so leave that direction out of the local basis.
    h=x.float()
    h=h-h.mean(-1,keepdim=True)
    _,p=torch.linalg.eigh(h.T@h)
    principal=p[:,-width:]
    return torch.linalg.qr(principal-principal.mean(0)).Q


@torch.no_grad()
def acoustic_states(encoder,feats,lengths):
    states=[]
    handles=[]
    def initial(module,args,values):
        states.append(values[0])
    def record(module,args,value):
        states.append(value)
    handles.append(encoder.input_preprocessor.register_forward_hook(initial))
    handles.extend(b.register_forward_hook(record) for b in encoder.layer_stack)
    try:
        memory,_,mask=encoder(feats,lengths)
    finally:
        for hook in handles:
            hook.remove()
    return states,memory,mask.bool()


def features(guide,waves):
    import numpy as np

    utterances=[(16000,np.clip(w*32768,-32768,32767).astype(np.int16))for w in waves]
    keys=list(range(len(waves)))
    mel,lengths,_,_,keep=guide.engine.feat_extractor(utterances,keys)
    if keep!=keys:
        raise ValueError("The feature extractor omitted a recording")
    return mel.to(guide.device,dtype=next(guide.model.parameters()).dtype),lengths.to(guide.device)


def select_features(layer,features,basis,count,unit,ridge):
    projection=layer.weight.flatten(1).float()
    h=augment(features.float())
    gram=h.T@h
    idx=retained_groups(gram[:-1,:-1],basis.T@projection,unit,count)
    matrix,bias=after_projection(layer,idx,basis,gram,ridge)
    return idx,matrix,bias


def restore_norm(x,y,basis,ridge):
    thin=augment(whiten(x.float()@basis))
    return fit(thin.T@thin,thin.T@y.float(),ridge)


def ffn(target,source,calib,basis,ridge):
    initial,after=calib
    norm=restore_norm(initial,source.net[0](initial),basis,ridge)
    selected,matrix,bias=select_features(source.net[4],after,basis,target[1].out_features,1,ridge)
    assign(target[1],before_projection(source.net[1],selected,norm))
    assign(target[3],(matrix,bias))


def attention(target,source,calib,basis,ridge):
    start,values=calib
    ids,matrix,bias=select_features(source.fc,values,basis,target.heads,target.dim,ridge)
    assign(target.out,(matrix,bias))
    heads=ids[::target.dim]//target.dim
    target.content_bias.copy_(source.pos_bias_u[heads])
    target.position_bias.copy_(source.pos_bias_v[heads])
    target.pos.weight.copy_(source.linear_pos.weight[ids])
    qkv=[]
    for key in ("q","k","v"):
        norm=getattr(source,"layer_norm_"+key)
        expansion=restore_norm(start,norm(start),basis,ridge)
        qkv.append(before_projection(getattr(source,"w_"+key+"s"),ids,expansion))
    assign(target.qkv,[torch.cat(t) for t in zip(*qkv,strict=True)])


def _affine(layer):
    # A 1 x 1 convolution is a matrix projection in the frame-major representation.
    linear=torch.nn.Linear(layer.in_channels,layer.out_channels,bias=layer.bias is not None,
                           device="meta",dtype=layer.weight.dtype)
    linear.weight=torch.nn.Parameter(layer.weight.squeeze(-1),requires_grad=False)
    if layer.bias is not None:
        linear.bias=torch.nn.Parameter(layer.bias,requires_grad=False)
    return linear


def convolution(target,source,calib,basis,ridge):
    start,values=calib
    expand=restore_norm(start,source.pre_layer_norm(start),basis,ridge)
    final=_affine(source.pointwise_conv2)
    idx,matrix,bias=select_features(final,values,basis,target.temporal.out_channels,1,ridge)
    both=torch.cat([idx,idx+final.in_features])
    assign(target.project,before_projection(_affine(source.pointwise_conv1),both,expand))
    target.temporal.weight.copy_(source.depthwise_conv.weight[idx])
    target.scale.weight.copy_(source.batch_norm.weight[idx])
    target.scale.bias.copy_(source.batch_norm.bias[idx])
    assign(target.out,(matrix,bias))


def layer_inputs(layer,batches,representations):
    blocks={
        "first": (layer.ffn1.net[0],layer.ffn1.net[4]),
        "self": (layer.mhsa.layer_norm_q,layer.mhsa.fc),
        "conv": (layer.conv.pre_layer_norm,layer.conv.pointwise_conv2),
        "last": (layer.ffn2.net[0],layer.ffn2.net[4]),
        "finish":(layer.layer_norm,),
    }
    captured={k:[[] for _ in modules]for k,modules in blocks.items()}
    handles=[]
    def save(name,part):
        def observe(module,args):
            h=args[0]
            if name=="conv"and part==1:
                h=h.transpose(1,2)
            captured[name][part].append(h[keep])
        return observe
    for name,modules in blocks.items():
        for j,module in enumerate(modules):
            handles.append(module.register_forward_pre_hook(save(name,j)))
    try:
        for (positions,mask),hidden in zip(batches,representations,strict=True):
            keep=mask[:,0].bool()
            layer(hidden,positions,slf_attn_mask=mask,pad_mask=mask)
    finally:
        for handle in handles:
            handle.remove()
    return {k:[torch.cat(x) for x in group] for k,group in captured.items()}


@torch.no_grad()
def project_tower(student,guide,batches,ridge=.008):
    source=guide.model.encoder
    groups=[[] for _ in range(len(source.layer_stack)+1)]
    positions=[]
    for feats,lengths in batches:
        states,_,mask=acoustic_states(source,feats,lengths)
        positions.append((source.positional_encoding(states[0]),mask))
        for rows,x in zip(groups,states,strict=True):
            rows.append(x)
    def flatten(rows):
        return torch.cat([h[mask[:,0]] for h,(_,mask)in zip(rows,positions,strict=True)])
    for i,rows in enumerate(groups):
        student.basis[i].copy_(basis_from_frames(flatten(rows),student.width))
    stem=source.input_preprocessor.out
    assign(student.project,(student.basis[0].T@stem.weight.float(),stem.bias.float()@student.basis[0]))
    for i,(block,small) in enumerate(zip(source.layer_stack,student.layers,strict=True)):
        captured=layer_inputs(block,positions,groups[i])
        basis=student.basis[i]
        ffn(small.first,block.ffn1,captured["first"],basis,ridge)
        attention(small.attn,block.mhsa,captured["self"],basis,ridge)
        convolution(small.conv,block.conv,captured["conv"],basis,ridge)
        ffn(small.last,block.ffn2,captured["last"],basis,ridge)
        nxt=flatten(groups[i+1]).float()@student.basis[i+1]
        solution=restore_norm(captured["finish"][0],nxt,basis,ridge)
        assign(small.rotate[-1],(solution[:-1].T,solution[-1]))
        if not i%4:
            print("Calibrated layer",i,"on",len(nxt),"valid frames",flush=True)
        del captured
    native=flatten(groups[-1]).float()
    z=augment(native@student.basis[-1])
    fit_out=fit(z.T@z,z.T@native,ridge)
    assign(student.out,(fit_out[:-1].T,fit_out[-1]))

