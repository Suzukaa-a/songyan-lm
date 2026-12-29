#!/usr/bin/env python3
"""Fit the speech-only pronunciation readout on the original keyboard vocabulary.

Usage: python scripts/train_keyboard_review.py --pool pool --data reviewText \
    --validation spellings passageSpelling --out speechReading --until 12
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_spoken_spellings import canonical, rows
from songyan_omni.keyboard_review import KeyboardReview, Pronunciations, masked_batch
from songyan_omni.mobile import MobileModel
from songyan_omni.data_utils import compute_normalized_mer
from songyan_omni.tokenizer import SongyanUnifiedTokenizer, UNK_ID
from songyan_omni.train_utils import cosine_warmup_lr_scale
from train_compact_conformer import snapshot


class TextBank:
    def __init__(self,root,sources):
        self.corpora = {}
        self.seen = Counter()
        for source in sources:
            info = json.loads((root/(source+".json")).read_text())
            tensors = []
            for key,stats in info["parts"].items():
                array = np.fromfile(root/(key+".u16"),dtype="<u2").reshape(stats["segments"],info["width"])
                tensors.append(torch.from_numpy(array.view(np.int16)))
            self.corpora[source] = torch.cat(tensors).cuda()
            print("Text bank",source,tuple(self.corpora[source].shape),flush=True)

    def draw(self,step,batch):
        source = "keyboard" if step%3==0 and "keyboard" in self.corpora else "article"
        corpus = self.corpora[source]
        self.seen[source] += batch
        return corpus.index_select(0,torch.randint(len(corpus),(batch,),device="cuda")).long()


def windows(text,choices,ids,table,*,cutoff=7.,width=64):
    # Only compare acoustic alternatives sharing a reading. All potential
    # replacements are fixed before consulting any transcript labels.
    for span in re.finditer("[一-鿿]{4,}",text):
        for start in range(span.start(),span.end(),width-16):
            stop = min(start+width-16,span.end())
            a = max(start-8,span.start())
            b = min(stop+8,span.end())
            tokens = [ids.get(c,UNK_ID) for c in text[a:b]]
            options = []
            for p in range(start,stop):
                w = tokens[p-a]
                group = int(table.classes[w])
                if not group:
                    continue
                other = {}
                for proposed,cost in choices[p].items():
                    if cost>cutoff:
                        continue
                    c = canonical(proposed)
                    t = ids.get(c)
                    if t and w!=t and int(table.classes[t])==group:
                        key = (c,int(table.target[t]))
                        other[key] = min(cost,other.get(key,np.inf))
                if other:
                    options.append((p-a,p,int(table.target[w]),[(c,i,d) for (c,i),d in other.items()]))
            if options:
                yield tokens,options


def validation(sources):
    for n,folder in enumerate(sources):
        for split in (["fleurs_dev","held"] if n==0 else ["held"]):
            for group,text,ref,_,_,acoustic in rows(folder/(split+".jsonl")):
                if group in ("cmn","regional_cmn","csw","yue","fleurs_dev"):
                    yield folder.name+"_"+group,text,ref,acoustic


def separate_neighbors(options,distance):
    # Keep a close neighbour visible in each pass instead of masking an entire word.
    passes = []
    for option in options:
        for group in passes:
            if option[0]-group[-1][0]>=distance:
                group.append(option)
                break
        else:
            passes.append([option])
    return passes


class Cases:
    def __init__(self,examples,tok,table,*,distance=1,cutoff=7.):
        self.examples = examples
        self.data = []
        for idx,(_,text,_,acoustic) in enumerate(examples):
            for x,options in windows(text,acoustic,tok.unicode_char_to_id,table,cutoff=cutoff):
                for group in separate_neighbors(options,distance):
                    self.data.append((x,idx,group))
        self.data.sort(key=lambda z:len(z[0]))
        print("Review examples",len(examples),"windows",len(self.data),
              "positions",sum(len(r[-1]) for r in self.data),flush=True)

    @torch.no_grad()
    def predict(self,model,net,table,*,batch=96,settings=((1.,1.5),)):
        variants = [[list(row[1]) for row in self.examples] for _ in settings]
        for start in range(0,len(self.data),batch):
            part = self.data[start:start+batch]
            width = len(part[-1][0])
            words = np.zeros((len(part),width),np.int64)
            loc,tasks = [],[]
            for j,(seq,index,options) in enumerate(part):
                words[j,:len(seq)] = seq
                for offset,pos,target,opts in options:
                    loc.append(j*width+offset)
                    tasks.append((index,pos,target,opts))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                scores = model(net,table,torch.as_tensor(words,device="cuda"),torch.tensor(loc,device="cuda"))
            for (i,pos,observed,opts),row in zip(tasks,scores.tolist(),strict=True):
                for (weight,margin),v in zip(settings,variants,strict=True):
                    gap,c = max((row[t]-row[observed]-weight*cost,c) for c,t,cost in opts)
                    if gap>margin:
                        v[i][pos] = c
        return variants

    def assess(self,model,net,table,step,*,batch=96,settings=((1.,1.5),)):
        variants = self.predict(model,net,table,batch=batch,settings=settings)
        summaries = []
        for pair,v in zip(settings,variants,strict=True):
            stats = defaultdict(list)
            for (key,hyp,ref,_),characters in zip(self.examples,v,strict=True):
                lang = "yue" if key.endswith("_yue") else "cmn"
                new = "".join(characters)
                stats[key].append([100*compute_normalized_mer(ref,r,lang=lang,yue_semantic_parity=False)
                                   for r in (hyp,new)])
            out = {}
            for key,values in stats.items():
                x = np.asarray(values)
                d = x[:,1]-x[:,0]
                out[key] = [*np.round(x.mean(0),4).tolist(),int((d<0).sum()),int((d>0).sum())]
            print("Review validation",step,pair,out,flush=True)
            summaries.append(out)
        return variants,summaries


def keyboard(root):
    tok = SongyanUnifiedTokenizer.load(root/"tokenizer.json")
    net = MobileModel.from_checkpoint(root/"keyboard.pt",tok).net.eval().requires_grad_(False)
    net = net.to(device="cuda",dtype=torch.bfloat16)
    table = Pronunciations.from_tokenizer(tok)
    print("Homophone groups",len(table.candidates)-1,"characters",len(table.glyphs)-1,
          "largest",table.candidates.size(1),flush=True)
    return net,tok,table


def run(args):
    start = monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.19)
    torch.set_float32_matmul_precision("high")
    net,tok,table = keyboard(args.pool)
    model = KeyboardReview(net,args.rank).cuda()
    spec = dict(model.spec,language_layers=net.cfg.language_layers,base=str(args.pool/"keyboard.pt"))
    stream = TextBank(args.data,args.sources)
    plan = dict(steps=args.steps,lr=args.lr,warmup=args.warmup,noise=args.noise,mask=args.mask,
                mask_basis="eligible_per_sequence",sources=args.sources)
    config = json.dumps({k:v for k,v in vars(args).items() if k not in ("until","resume","validation")},
                        default=str,indent=2)
    args.out.mkdir(parents=True,exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.97),weight_decay=.025,fused=True)
    restored = 0
    if args.resume:
        if json.loads((args.out/"config.json").read_text())!=json.loads(config):
            raise ValueError("Restore the same data and plan")
        state = torch.load(args.resume,map_location="cpu",weights_only=True)
        if (state["spec"],state["schedule"]) != (spec,plan):
            raise ValueError("Incompatible speech readout")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        restored = state["step"]
        print("Restored",restored,len(opt.state),"Adam states",flush=True)
    else:
        with (args.out/"config.json").open("x") as f:
            f.write(config)
    last = args.until or args.steps
    if not restored<last<=args.steps:
        raise ValueError("Select a later step in the training schedule")
    cases = Cases(list(validation(args.validation)),tok,table) if last>=args.validate_every else None
    table = table.to("cuda")
    stats = []
    print("Trainable",sum(p.numel() for p in model.parameters()),"mask per eligible character",args.mask,"free",torch.cuda.mem_get_info(),flush=True)
    for step in range(restored+1,last+1):
        words = stream.draw(step,args.batch)
        corrupted,locations,labels = masked_batch(words,table,args.mask,args.noise)
        opt.zero_grad(set_to_none=True)
        lr = args.lr*cosine_warmup_lr_scale(step,args.steps,args.warmup,.08)
        opt.param_groups[0]["lr"]=lr
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores = model(net,table,corrupted,locations)
            loss = F.cross_entropy(scores,labels)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        acc = (scores.detach().argmax(1)==labels).sum()/labels.ne(-100).sum()
        stats.append(torch.stack([loss.detach(),acc,norm,labels.ne(-100).sum().float()]))
        if step<=restored+3 or step%100==0 or step==last:
            print("Readout",step,torch.stack(stats).mean(0).cpu().numpy().round(5).tolist(),
                  "lr",round(lr,7),"sources",dict(stream.seen),"peak",round(torch.cuda.max_memory_allocated()/2**30,3),
                  "elapsed",round(monotonic()-start,2),flush=True)
            stats.clear()
        if step%args.save_every==0 or step==last:
            snapshot(args,step,model,opt,spec,plan)
        if cases is not None and (step%args.validate_every==0 or step==args.steps):
            cases.assess(model,net,table,step)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("pool","data","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--validation",type=Path,nargs="+",required=True)
    p.add_argument("--sources",choices=["article","keyboard"],nargs="+",default=["article","keyboard"])
    p.add_argument("--until",type=int)
    p.add_argument("--resume",type=Path)
    for name,default in (("batch",80),("steps",30000),("warmup",500),("save-every",2000),
                         ("validate-every",2000),("rank",16),("seed",65987)):
        p.add_argument("--"+name,type=int,default=default)
    for name,default in (("lr",.0015),("mask",.15),("noise",.035)):
        p.add_argument("--"+name,type=float,default=default)
    opt = p.parse_args()
    if "article" not in opt.sources:
        p.error("Include at least the reviewed articles")
    run(opt)
