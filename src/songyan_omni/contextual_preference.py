"""Bidirectional speech candidate scoring in the keyboard's vocabulary."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention_adaptation import AttentionAdapters
from .tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, VOCAB_SIZE


def transfer_rows(tokenizer, alphabet):
    """Transfer lexical features once. All speech and context IDs stay in the keyboard space."""
    lookup = {piece: i for i, piece in enumerate(alphabet)}
    rows = []
    for raw in tokenizer.id_to_bytes:
        # Individual UTF-8 continuation bytes and non-text controls have no lexical representation.
        word = raw.decode("utf-8", errors="replace").strip().lower()
        rows.append(lookup.get(word, lookup["[UNK]"]) if word else lookup["[UNK]"])
    for index, name in ((PAD_ID,"[PAD]"), (BOS_ID,"[CLS]"), (EOS_ID,"[SEP]"), (UNK_ID,"[UNK]")):
        rows[index] = lookup[name]
    return torch.tensor(rows), lookup["[MASK]"]


def prepare_context(words, slots):
    # Append the boundary before padding so a recording is independent of batch composition.
    padded = F.pad(words, (1, 1), value=PAD_ID)
    padded[:, 0] = BOS_ID
    padded.scatter_(1, words.ne(PAD_ID).sum(1, keepdim=True)+1, EOS_ID)
    locations = slots + 1 + 2 * (slots // words.size(1))
    return padded, locations


class ContextualPreference(nn.Module):
    """Use future and past speech to choose between real acoustic alternatives."""

    def __init__(self, net, tokenizer, alphabet, phone, rank=8, bottleneck=128):
        super().__init__()
        dim = net.config.hidden_size
        rows, mask = transfer_rows(tokenizer, alphabet)
        vectors = net.bert.embeddings.word_embeddings.weight.detach()
        readout = net.cls.predictions
        for name, value in (("words", vectors[rows]), ("mask", vectors[mask]),
                            ("readout", readout.decoder.weight.detach()[rows]),
                            ("bias", readout.decoder.bias.detach()[rows].float()),
                            ("known", rows.ne(rows[UNK_ID])), ("phone", phone)):
            self.register_buffer(name, value, persistent=False)
        self.register_buffer("rms", vectors.float().square().mean().sqrt(), persistent=False)
        self.spec = dict(dim=dim, layers=net.config.num_hidden_layers, vocab=VOCAB_SIZE,
                         rank=rank, bottleneck=bottleneck, taps=[50,70], mode="speech_context",
                         source_revision="615e6e09ef9a69ec487bc7c641ec3a311e2c11b9")
        paths = {key for key, layer in net.named_modules() if isinstance(layer, nn.Linear)
                 and key.endswith((".attention.self.query", ".attention.self.value",
                                   ".attention.self.key", ".attention.output.dense"))}
        self.adapter = AttentionAdapters(net, rank, False, paths=paths)
        self.sound = nn.Sequential(nn.Linear(1024,bottleneck), nn.SiLU(), nn.Linear(bottleneck,dim))
        self.visibility = nn.Parameter(torch.tensor([.85, 3.5]))
        self.audio_gain = nn.Parameter(torch.tensor(.12))
        self.strength = nn.Parameter(torch.tensor(1.))
        self.text_gain = nn.Parameter(torch.tensor(.32))
        self.prior = nn.Parameter(torch.tensor([-1.5, -.6, 0.]))

    def forward(self, net, words, slots, features, choices, gaps):
        tokens, locations = prepare_context(words, slots)
        present = choices.ne(PAD_ID)
        gaps = gaps.float()
        weights = (-gaps / 1.5).masked_fill(~present, -torch.inf).softmax(1)
        lexical = (self.words[choices] * weights.unsqueeze(-1)).sum(1)
        # A confident peak gives both neighbours useful lexical context. For a
        # close call, move towards a mask and let the sound distinguish the options.
        visible = torch.sigmoid(self.visibility[0] * (gaps[:,1] - self.visibility[1]))
        merged = torch.lerp(self.mask.float(), lexical, visible[:,None])
        cue = self.sound(features.float()/16.)
        cue = F.layer_norm(cue.float(), (cue.size(-1),)) * self.rms
        x = self.words[tokens]
        x.flatten(0,1).index_copy_(0, locations, (merged + self.audio_gain * cue).to(x.dtype))
        encoded = net.bert(inputs_embeds=x, attention_mask=tokens.ne(PAD_ID)).last_hidden_state
        evidence = net.cls.predictions.transform(encoded.flatten(0,1)[locations])
        scores = (evidence[:,None] * self.readout[choices]).float().sum(-1) + self.bias[choices]
        known = self.known[choices]
        relative = torch.where(known & known[:,:1], scores - scores[:,:1], 0.)
        phone = self.phone[choices]
        same = phone.eq(phone[:,:1]) & phone.ne(0)
        status = torch.where(choices.eq(choices[:,:1]), 2, same.long())
        final = (relative*self.text_gain - self.strength.clamp(.25,2.)*gaps
                 + self.prior[status] - self.prior[2])
        return final.masked_fill(~present, -1.e4)

