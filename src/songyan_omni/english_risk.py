"""Optimize a fixed set of English speech hypotheses against the original word edits."""

from collections import Counter
from itertools import chain
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .ctc_choices import distance
from .data_utils import tokenize_for_mer
from .eval_isolator import is_blacklisted_source, uses_qwen_asr_transcript
from .speech_bridge import generated_positions
from .unified_batches import read_record


@torch.no_grad()
def mobile_weight(weight, bits):
    """Recover the matrix the phone reads, before the activation dot product."""
    x = weight.detach().float().reshape(weight.size(0), -1)
    if bits == 4:
        x = x.view(x.size(0), -1, 32)
        bound, eps = 7., 1.e-6
    else:
        bound, eps = 127., 1.e-8
    peak = x.abs().amax(-1, keepdim=True)
    scale = torch.where(peak > eps, peak/bound, 1.)
    codes = (x/scale).round().clamp(-bound, bound)
    # Only the groupwise scales are stored in FP16. Round after choosing the codes.
    if bits == 4:
        scale = scale.half().float()
    return (codes*scale).view_as(weight).to(weight.dtype)


@torch.no_grad()
def mobile_base(model):
    # Keep the base weights frozen. Attention adapters are stored separately
    # and added after the quantized matmul in the long-form runtime.
    counts = Counter()
    def apply(module, bits):
        weight = module.weight
        weight.copy_(mobile_weight(weight, bits))
        counts[bits] += weight.numel()

    front = model.encoder.subsampler
    for i in (3, 6):
        apply(front.layers[i], 8)
    apply(front.linear, 8)
    for layer in model.encoder.layers:
        apply(layer.conv.pointwise_conv1, 8)
        apply(layer.conv.pointwise_conv2, 8)
        for part in (layer.feed_forward1, layer.self_attn, layer.feed_forward2):
            for sublayer in part.modules():
                if isinstance(sublayer, torch.nn.Linear):
                    apply(sublayer, 4)
    apply(model.multi_modal_projector.linear, 4)
    apply(model.decoder.embed_tokens, 8)
    for layer in model.decoder.layers:
        for sublayer in layer.modules():
            if isinstance(sublayer, torch.nn.Linear):
                apply(sublayer, 4)
    print("Rounded frozen matrix entries", dict(counts), flush=True)


def word_errors(reference,hypotheses):
    ref = tokenize_for_mer(reference,lang="en")
    return len(ref),[int(distance(ref,tokenize_for_mer(hyp,lang="en"))) for hyp in hypotheses]


def expected_edits(logp,costs,temperature=1.5):
    # Removing a per-recording constant keeps the same gradient. The scores
    # are for entire hypotheses, with padding and prompt tokens excluded.
    posterior = (logp.float()/temperature).softmax(-1)
    centered = costs.float()-costs.float().mean(-1,keepdim=True)
    return (posterior*centered).sum(-1).mean()


def score_hypotheses(logits,ids,valid):
    labels = ids[:,1:].masked_fill(~valid,-100)
    logp = -F.cross_entropy(logits.float().flatten(0,1),labels.flatten(),reduction="none")
    return logp.view_as(labels).sum(-1)


def risk_loss(guide,waves,info,args):
    batch = guide.inputs(waves)
    width = len(info[0][1])
    ids = [torch.tensor(x,dtype=torch.long) for x in chain.from_iterable(r[1] for r in info)]
    ids = torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=0).to("cuda")
    costs = torch.tensor([r[0]for r in info],device="cuda")
    prompt = batch.decoder_input_ids.shape[1]
    eos = guide.net.generation_config.eos_token_id
    valid = generated_positions(ids,prompt,eos if isinstance(eos,list) else [eos])
    with torch.autocast("cuda",dtype=torch.bfloat16):
        memory = guide.net.model.encoder(batch.input_features,attention_mask=batch.attention_mask)
        out = guide.output(memory.last_hidden_state.repeat_interleave(width,0),
                           memory.attention_mask.repeat_interleave(width,0))
        logits = guide.net(encoder_outputs=out,decoder_input_ids=ids[:,:-1],use_cache=False).logits
    logp = score_hypotheses(logits,ids,valid).view_as(costs)
    risk = expected_edits(logp,costs,args.risk_temperature)
    with torch.no_grad():
        current = costs.gather(1,logp.argmax(-1,keepdim=True)).float()
        stats = torch.stack((risk.detach(),costs[:,0].float().mean(),current.mean(),
                             costs.amin(1).float().mean(),logp.mean(),valid.sum()/len(logp)/width))
    return args.risk_weight*risk,stats


class RiskBatches:
    def __init__(self,args,model_revision,tokenizer):
        self.args = args
        sources = {"books":{"openslr/librispeech_asr:train.100","openslr/librispeech_asr:train.360"},
                   "speeches":{"facebook/voxpopuli:en/train"},"articles":{"google/fleurs:en_us/train"},
                   "speech":{"fsicoli/common_voice_22_0:en"}}
        rows = {}
        for name,allowed in sources.items():
            src = getattr(args,name)
            for rec in map(json.loads,(src/"train.jsonl").open()):
                if rec["source"] in allowed:
                    rows[name,rec["id"]] = (src,rec)
        self.regular,self.focus = [],[]
        counts = Counter()
        text = {}
        # Decode a few lists together. Every training cost comes from the
        # unmodified human text even when all beam candidates are wrong.
        origin = str(args.initial) if args.initial else None
        width = None
        for path in sorted(args.risk.glob("batch_*.json")):
            part = json.loads(path.read_text())
            if width is None:
                width = part["width"]
            if (part["revision"]!=model_revision or part["width"]!=width
                    or part.get("proposal")!=origin or part.get("mobile", False)!=args.mobile):
                raise ValueError("Use the same English recognizer for the N-best search")
            outputs = tokenizer.batch_decode([s for r in part["rows"] for s in r[4]],skip_special_tokens=True)
            for i,(name,uid,length,costs,seqs) in enumerate(part["rows"]):
                root,rec = rows[name,uid]
                if (rec["lang"]!="en" or rec.get("is_csw") or rec.get("val_bucket") or rec.get("is_synth")
                        or uses_qwen_asr_transcript(rec) or is_blacklisted_source(rec["source"])):
                    raise ValueError("Unexpected speech in English training split")
                if (name,uid) in text:
                    raise ValueError("Duplicate recording in the hypothesis store")
                text[name,uid] = 1
                if len(seqs)!=width or word_errors(rec["text"],outputs[width*i:width*(i+1)])!=(length,costs):
                    raise ValueError("Training captions and N-best scores disagree")
                sample = (root,rec,(costs,seqs))
                self.regular.append(sample)
                if len(set(costs))>1 and all(s[-1] in part["stop"] for s in seqs):
                    self.focus.append(sample)
                    counts[name]+=1
        self.regular.sort(key=lambda r:r[1]["duration"])
        self.focus.sort(key=lambda r:r[1]["duration"])
        if len(self.regular)!=args.risk_count or len(self.focus)<args.batch:
            raise ValueError("The training search is incomplete")
        print("Risk corpus",len(self.regular),"width",width,"informative",dict(counts),"hours",
              round(sum(r[1]["duration"] for r in self.regular)/3600,3),flush=True)

    def read(self,step):
        rng = Random(self.args.seed+step)
        supervise = step%3==0
        pool = self.regular if supervise else self.focus
        size = self.args.batch
        buckets = min(16,len(pool)//size)
        b = rng.randrange(buckets)
        picked = rng.sample(pool[b*len(pool)//buckets:(b+1)*len(pool)//buckets],size)
        waves = [read_record(root,r) for root,r,_ in picked]
        counts = Counter(r["source"] for _,r,_ in picked)
        words = [r["text"].strip().lower().capitalize() for _,r,_ in picked]
        proposals = None if supervise else [s for _,_,s in picked]
        return waves,words,counts,proposals
