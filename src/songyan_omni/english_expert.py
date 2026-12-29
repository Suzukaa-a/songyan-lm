"""Train the English acoustic projections or the existing TDT prediction network."""

from difflib import SequenceMatcher
import math
import re
import unicodedata

import torch
from torch import nn
import torch.nn.functional as F


def spoken_text(phrase, *, preserve_case=False):
    # The released acoustic alphabet cannot express digits. Avoid guessing how
    # the narrator verbalized dates, abbreviations or decimal numbers.
    clean = unicodedata.normalize("NFKD", phrase.replace("’", "'"))
    clean = "".join(c for c in clean if not unicodedata.combining(c))
    if any(c.isdigit() or (c.isalpha() and not c.isascii()) for c in clean):
        return None
    if not preserve_case:
        return " ".join(re.findall(r"[a-z]+(?:'[a-z]+)*", clean.lower())) or None
    # The duration decoder's prediction network conditions on punctuation and
    # capitalized wordpieces. LibriSpeech alone supplies all-capital labels.
    if clean.isupper():
        clean = re.sub(r"\bi\b", "I", clean.capitalize())
    pieces = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*|[.?!,]", clean)
    return re.sub(r" +([.?!,])", r"\1", " ".join(pieces)) or None


class Projection(nn.Module):
    def __init__(self, frozen, rank):
        super().__init__()
        self.frozen = frozen
        self.down = nn.Linear(frozen.in_features, rank, bias=False, device=frozen.weight.device)
        self.up = nn.Linear(rank, frozen.out_features, bias=False, device=frozen.weight.device)
        self.scale = math.sqrt(16. / rank)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.frozen(x) + self.up(self.down(x)) * self.scale

    @torch.no_grad()
    def fold(self):
        self.frozen.weight.addmm_(self.up.weight, self.down.weight, alpha=self.scale)
        return self.frozen


def competing_words(reference, draft):
    """Change one observed lexical error, keeping the published punctuation and other words."""
    pattern = r"[A-Za-z]+(?:'[A-Za-z]+)*"
    spans = list(re.finditer(pattern, reference))
    a = [s.group().lower() for s in spans]
    b = re.findall(pattern, draft.lower())
    if not a or not b:
        return None
    changes = SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    if sum(max(j-i,l-k) for op,i,j,k,l in changes if op!="equal") > max(2,len(a)*.25):
        return None
    # A competing spelling should not be detectable by case or punctuation alone.
    choices = []
    for tag,i,j,k,l in changes:
        if tag!="replace" or j-i>3 or l-k>3:
            continue
        old = reference[spans[i].start():spans[j-1].end()]
        if any(not (c.isalpha() or c in " '") for c in old):
            continue
        new = " ".join(b[k:l])
        if old.isupper():
            new = new.upper()
        elif old.istitle():
            new = new.title()
        elif old[0].isupper():
            new = new.capitalize()
        choices.append((max(map(len,a[i:j])),i,j,new))
    if not choices:
        return None
    _,i,j,new = max(choices,key=lambda item:item[0])
    return reference[:spans[i].start()]+new+reference[spans[j-1].end():]


def attach(model, first=6, rank=16, *, decoder_only=False, word_contrast=False):
    model.eval().requires_grad_(False)
    if word_contrast:
        model.joint.head.requires_grad_(True)
        model.encoder_projector.requires_grad_(True)
        return {name: p for name, p in model.named_parameters() if p.requires_grad}
    if decoder_only:
        model.decoder.requires_grad_(True)
        return {name: p for name, p in model.named_parameters() if p.requires_grad}
    # Keep batch normalization and all positional weights fixed. Updates have
    # the same input and output dimensions as the existing dense projections.
    for layer in model.encoder.layers[first:]:
        for sub in (layer.feed_forward1, layer.feed_forward2, layer.self_attn):
            for key, mod in list(sub.named_children()):
                if key in ("linear1", "linear2", "q_proj", "v_proj", "o_proj"):
                    setattr(sub, key, Projection(mod, rank))
    return dict((name, p) for name, p in model.named_parameters() if p.requires_grad)


def fold(model):
    for layer in model.encoder.layers:
        for sub in (layer.feed_forward1, layer.feed_forward2, layer.self_attn):
            for key, mod in list(sub.named_children()):
                if isinstance(mod, Projection):
                    setattr(sub, key, mod.fold())


def adapted(bundle, checkpoint):
    model = bundle[0]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    trainable = attach(model, **state["spec"])
    if trainable.keys() != state["updates"].keys():
        raise ValueError("The saved update does not match the English acoustic model")
    with torch.no_grad():
        for k, v in trainable.items():
            v.copy_(state["updates"][k])
    fold(model)
    print("English update", state["step"], state["spec"], "merged", len(trainable), flush=True)
    return bundle


def objective(logits, lengths, targets, sizes, blank):
    # Weak caption pairs with a high per-unit loss should not dominate
    # manually transcribed and clean read speech in the same batch.
    probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1).contiguous()
    loss = F.ctc_loss(probs, targets, lengths, sizes, blank=blank, reduction="none")
    per_unit = loss / sizes.to(loss.device)
    weights = (1.5 / per_unit.detach().clamp_min(1.5))
    return (weights * per_unit).mean()

