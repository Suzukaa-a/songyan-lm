#!/usr/bin/env python3
"""Score a shared keyboard decoder on complete speech without teacher prompts or decoder calls.

Usage: python scripts/eval_aed_transfer.py --run aedSharedM --step 1000 --golden public_eval --out verdict/shared1000
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch

from songyan_omni.aed_transfer import AedGuide
from songyan_omni.golden import load_clips,score
from songyan_omni.ctc_prefix import FramePrefix,lexical_frames
from songyan_omni.tokenizer import EOS_ID
from songyan_omni.unified_moe import StaticKV
from train_aed_transfer import assemble


class SpeechCache:
    """Capture a fixed-size decoder step. Only the live audio and past token positions are visible."""
    def __init__(self, student, batch, capacity, max_audio, *, frame_head=None,weight=.30,shortlist=24,silence=None):
        self.model = student
        self.table = student.speech.table(student.keyboard.embed.weight)
        self.projected = isinstance(self.table,tuple)
        first = self.table[0] if self.projected else self.table
        self.capacity = capacity
        net = student.keyboard.net
        c = net.cfg
        device = first.device
        self.position = torch.zeros(1,dtype=torch.long,device=device)
        self.ids = torch.zeros((batch,1),dtype=torch.long,device=device)
        self.history = self.ids.new_full((batch,capacity),EOS_ID)
        self.live = torch.zeros((batch,capacity),dtype=torch.bool,device=device)
        self.finished = torch.zeros((batch,1),dtype=torch.bool,device=device)
        self.audio_mask = torch.zeros((batch,1,max_audio),dtype=torch.bool,device=device)
        if self.projected:
            layers = student.speech.layers
            shape = (batch,layers[0].attn.heads,capacity,layers[0].attn.dim)
            dtype = torch.bfloat16 if self.ids.is_cuda else first.dtype
            def zeros(shape):
                return torch.zeros(shape,device=device,dtype=dtype)
            self.cache = [StaticKV(zeros(shape),zeros(shape),self.position) for _ in layers]
            self.memory = []
            for layer in layers:
                shape = (batch,layer.read.heads,max_audio,layer.read.dim)
                self.memory.append((zeros(shape),zeros(shape)))
        else:
            shape = (batch,c.n_kv_heads,capacity,c.d_model//c.n_heads)
            self.cache = [StaticKV(first.new_zeros(shape),first.new_zeros(shape),self.position)
                          for _ in net.layers]
            net._get_rope(0,capacity,device)
            self.memory = {}
            for i,reader in student.speech.readers.items():
                shape = (batch,reader.heads,max_audio,reader.dim)
                self.memory[int(i)] = (first.new_zeros(shape),first.new_zeros(shape),self.audio_mask,None)
        self.graph = None
        self.frame_head,self.weight,self.shortlist=frame_head,weight,shortlist
        self.silence=silence
        self.prefix=None
        if frame_head is not None:
            storage=torch.zeros(batch,max_audio,frame_head.out_features,device=device,
                                dtype=torch.float16 if device.type=="cuda" else torch.float32)
            self.prefix=FramePrefix(storage,self.ids.new_full((batch,1),max_audio))

    def step(self):
        self.live.index_fill_(1,self.position,True)
        if self.projected:
            z,_,_,_ = self.model.speech(self.model.keyboard,self.ids,self.table,self.memory,
                                       self.audio_mask[:,None],cache=self.cache,position=self.position,
                                       live=self.live[:,None,None],experts=self.model.experts)
        else:
            z,_ = self.model.step(self.ids,self.table,self.memory,cache=self.cache,key_mask=self.live)
        best = (z[:,0].argmax(dim=-1,keepdim=True) if self.prefix is None else
                self.prefix.choose(z[:,0],self.model.speech.teacher_ids,self.weight,self.shortlist))
        self.finished.logical_or_(best==0)
        self.ids.copy_(best.masked_fill(self.finished,0)+2)
        output = self.model.speech.student_ids[self.ids]
        self.history.index_copy_(1,self.position,output)
        self.position.add_(1)

    def capture(self):
        stream = torch.cuda.Stream(device=self.ids.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.step()

    def decode(self, features, mask):
        n,t = len(features),features.shape[1]
        if n>len(self.ids) or t>self.audio_mask.shape[2]:
            raise ValueError("Increase the decoder cache for this batch")
        if self.graph is None and self.ids.is_cuda:
            self.capture()
        self.audio_mask.zero_()
        self.audio_mask[:n,:,:t].copy_(mask)
        if self.prefix is not None:
            p=self.prefix
            p.logp[:n,:t].copy_(lexical_frames(self.frame_head(features),self.silence))
            p.lengths.copy_(self.audio_mask.sum(-1))
            p.valid.copy_(self.audio_mask[:,0])
            p.initial[:,1:].copy_(p.logp[:,:,0].float().cumsum(1))
            p.reset()
        projections = (enumerate(self.model.speech.memory(features)) if self.projected else
                       self.model.speech.memory(features,mask).items())
        for layer, pair in projections:
            k,v = pair[:2]
            key,value = self.memory[layer][:2]
            key[:n,:,:t].copy_(k)
            value[:n,:,:t].copy_(v)
        self.ids.zero_()
        self.position.zero_()
        self.live.zero_()
        self.finished.zero_()
        self.finished[n:] = True
        for i in range(self.capacity):
            if self.graph is not None:
                self.graph.replay()
            else:
                self.step()
            if (i==1 or not (i+1)%8) and bool(self.finished[:n].all()):
                break
        rows = self.history[:n,:i+1].tolist()
        return [self.model.keyboard.tok.decode(r).strip() for r in rows],[EOS_ID not in r for r in rows]


class ProjectedSpeech(torch.nn.Module):
    def __init__(self,keyboard,speech,experts=True):
        super().__init__()
        self.keyboard,self.speech,self.experts = keyboard,speech,experts

    @torch.no_grad()
    def recognize(self,features,mask,*,cap):
        table = self.speech.table(self.keyboard.embed.weight)
        memory = self.speech.memory(features)
        x = self.speech.student_ids.new_zeros((len(features),1))
        done = torch.zeros_like(x,dtype=torch.bool)
        history = []
        cache = None
        for i in range(cap):
            position = x.new_tensor([i])
            z,cache,_,_ = self.speech(self.keyboard,x,table,memory,mask[:,None].bool(),
                                      cache=cache,position=position,experts=self.experts)
            seq = z[:,0].argmax(-1,keepdim=True)
            done.logical_or_(seq==0)
            x = seq.masked_fill(done,0)+2
            history.append(self.speech.student_ids[x[:,0]])
            if not (i+1)%4 and bool(done.all()):
                break
        rows = torch.stack(history,dim=1).tolist()
        return [self.keyboard.tok.decode(r).strip() for r in rows],[EOS_ID not in r for r in rows]


def load_student(directory, step, *, experts=True, frames=False):
    file = directory / f"step_{step:06d}.pt"
    state = torch.load(file,weights_only=True,map_location="cpu",mmap=True)
    config = json.loads((directory/"config.json").read_text())
    teacher = AedGuide(Path(config["teacher"]),torch.device("cuda"))
    opts = argparse.Namespace(pool=Path(config["pool"]),out=directory)
    if "decoder" in state["spec"]:
        from train_projected_speech import create
        keyboard,student,_,_ = create(opts,teacher,state)
        net = ProjectedSpeech(keyboard,student,experts)
    else:
        if not experts:
            raise ValueError("The expert ablation requires a width-reduced decoder")
        net,_ = assemble(opts,teacher,restored=state)
    # Checkpoint reconstruction uses a fixed subset of the reference K,V weights. The
    # whole reference decoder is removed before processing any evaluation waveform.
    del teacher.decoder, teacher.model.decoder
    if not frames:
        del teacher.model.ctc
    return net.eval(),teacher


@torch.inference_mode()
def run(args):
    if args.ctc and args.eager:
        raise ValueError("Joint scoring uses the cached decoder")
    net,encoder = load_student(args.run,args.step,experts=not args.no_experts,frames=bool(args.ctc))
    samples = load_clips(args.golden, per_split=args.per_split)
    args.out.mkdir(parents=True,exist_ok=True)
    outputs = []
    limits = Counter()
    timer = monotonic()
    with torch.autocast("cuda",dtype=torch.bfloat16), (args.out/"predictions.jsonl").open("w") as f:
        frame_head=encoder.model.ctc.ctc_lo if args.ctc else None
        silence=None
        if args.ctc:
            folder=Path(json.loads((args.run/"config.json").read_text())["teacher"])
            pieces=dict(row.split() for row in (folder/"dict.txt").read_text().splitlines())
            silence=int(pieces["<sil>"])
        cache = None if args.eager else SpeechCache(net,args.batch,args.cap,args.max_audio,
                                                    frame_head=frame_head,weight=args.ctc,silence=silence)
        for i in range(0,len(samples),args.batch):
            group = samples[i:i+args.batch]
            memory,_,mask = encoder.encode([c.load() for c in group])
            if cache:
                words,limited = cache.decode(memory,mask)
            else:
                words,limited = net.recognize(memory,mask,cap=args.cap)
            for c,h,limit in zip(group,words,limited,strict=True):
                outputs.append(h)
                if limit:
                    limits[c.split]+=1
                print(json.dumps(dict(id=c.uid,split=c.split,hyp=h),ensure_ascii=False),file=f)
            if not i%(5*args.batch):
                f.flush()
                print("Measured",len(outputs),len(samples),round(monotonic()-timer,1),"limit",sum(limits.values()),flush=True)
    metrics = score(samples,outputs)
    metrics.update(model=args.run.name,step=args.step,encoder="FireRedASR2-AED (full)",beam=1,context=False,
                   seconds=monotonic()-timer,limit=dict(limits),per_split=args.per_split,experts=not args.no_experts,
                   ctc_weight=args.ctc,silence_token=silence,ctc_params=sum(t.numel()for t in frame_head.parameters()) if args.ctc else 0)
    (args.out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print("Raw",metrics["clean7_mer_pct"],{k:round(v.get("mer_pct",v.get("nonempty")),3)
                                          for k,v in metrics["splits"].items()},"limit",limits)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run","golden","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--batch",type=int,default=40)
    p.add_argument("--cap",type=int,default=320)
    p.add_argument("--per-split",type=int,default=0)
    p.add_argument("--eager",action="store_true")
    p.add_argument("--ctc",type=float,default=0.,help="Weight of the native frame prefix probability")
    p.add_argument("--no-experts",action="store_true",help="Omit the shared keyboard expert outputs")
    p.add_argument("--max-audio",type=int,default=876)
    run(p.parse_args())
