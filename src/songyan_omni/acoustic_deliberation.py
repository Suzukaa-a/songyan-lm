"""Audio-conditioned editing using the frozen keyboard MoE and speech frames.

A copy action leaves a draft token intact. Replacement and inter-token insertion
can emit any ordinary row of the shared vocabulary, including words outside
the initial acoustic search. The training labels are human transcripts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import groupby

import torch
from torch import nn
from torch.nn import functional as F

from .ctc_equivalence import spelling, spoken_word_starts, transcript
from .data_utils import tokenize_for_mer
from .frame_route import AcousticTaps, FrameRoute, reweight
from .tokenizer import BOS_ID, BYTE_OFFSET, PHONETIC_START


def align_edits(before, after):
    """Minimize token edits, with a separate insertion slot before the first token."""
    m, n = len(before), len(after)
    cost = [list(range(n+1))]
    for i, left in enumerate(before):
        row = [i+1]
        for j, right in enumerate(after):
            row.append(min(cost[i][j] + (left != right), row[-1]+1, cost[i][j+1]+1))
        cost.append(row)
    source = [None] * m
    gaps = [[] for _ in range(m+1)]
    i, j = m, n
    while i or j:
        if i and j and cost[i][j] == cost[i-1][j-1] + (before[i-1] != after[j-1]):
            source[i-1] = j-1
            i -= 1
            j -= 1
        elif i and cost[i][j] == cost[i-1][j]+1:
            i -= 1
        else:
            gaps[i].append(j-1)
            j -= 1
    return source, [list(reversed(g)) for g in gaps], cost[m][n]


def edit_targets(draft, labels, names):
    """Case and script variants with the same spoken content do not require an edit."""
    left, right = [[names[t] for t in ids] for ids in (draft, labels)]
    links, gaps, distance = align_edits(left, right)
    # A reference missing most of the spoken words is not a useful editing target.
    if distance > max(3, .6*max(len(draft), len(labels))):
        return None
    actions, words = [[-100, 0, 0]], [[-100]*3]
    for i, target in enumerate(links):
        if target is None:
            action = 1
        else:
            action = 0 if left[i] == right[target] else 2
        actions.append([action, 0, 0])
        words.append([labels[target] if action == 2 else -100, -100, -100])
    for i, gap in enumerate(gaps):
        if len(gap) > 2:
            actions[i][1:] = [-100, -100]
            continue
        for k, target in enumerate(gap, start=1):
            actions[i][k] = 2
            words[i][k] = labels[target]
    return actions, words


@dataclass
class Draft:
    tokens: torch.Tensor
    mask: torch.Tensor
    context: torch.Tensor
    acoustic: torch.Tensor
    scores: torch.Tensor
    candidates: torch.Tensor
    route: torch.Tensor
    ids: list
    text: list


def centers(labels):
    """Use the middle of each non-blank run, preserving repeats separated by a blank."""
    start = 0
    peaks = []
    for value, run in groupby(labels):
        length = sum(1 for _ in run)
        if value:
            peaks.append((start+(length-1)//2, value))
        start += length
    return peaks


class DraftEncoder:
    def __init__(self, keyboard, speech, route_path):
        self.keyboard = keyboard
        self.speech = speech
        payload = torch.load(route_path, map_location="cpu", weights_only=True)
        self.route = FrameRoute(**payload["spec"]["middle"])
        self.route.load_state_dict({k[7:]: v for k, v in payload["model"].items() if k.startswith("middle.")})
        self.route.to(speech.device).eval().requires_grad_(False)
        self.taps = AcousticTaps(speech.encoder, self.route.spec["depths"])
        self.names = {i: spelling(s.decode("utf-8", "replace")) for i, s in enumerate(keyboard.tok.id_to_bytes)}
        print("Frame route", payload["step"], self.route.spec, flush=True)

    def close(self):
        self.taps.close()

    @torch.no_grad()
    def batch(self, waves, *, disable_lm=False):
        s, keyboard = self.speech, self.keyboard
        hidden, _, sizes, _ = s.encode(waves)
        route = self.route(self.taps.states, sizes)
        scores = reweight(s.logits(hidden), s.languages, route)
        paths = scores.argmax(-1).tolist()
        peaks = [centers(row[:n]) for row, n in zip(paths, sizes, strict=True)]
        ids = [[s.destination[col] for _, col in row] for row in peaks]
        width = max(map(len, peaks))+1
        device = hidden.device
        tokens = torch.tensor([[BOS_ID]+v+[0]*(width-len(v)-1) for v in ids], device=device)
        frame = torch.tensor([[0]+[k for k,_ in row]+[0]*(width-1-len(row)) for row in peaks], device=device)
        rows = torch.arange(len(waves), device=device)[:, None]
        mask = tokens != 0
        # Never sample a padded frame at the right edge of a short recording.
        last = torch.tensor(sizes, device=device)[:, None, None]-1
        window = torch.minimum((frame[:, :, None]+torch.arange(-2, 3, device=device)).clamp_min(0), last)
        acoustic = torch.stack([self.taps.states[32], self.taps.states[50], hidden], dim=2)
        evidence = acoustic[rows[:, :, None], window]
        local = scores[rows, frame]
        top, idx = local[:, :, 1:].topk(16)
        relative = torch.cat([local[:, :, :1], top], -1)-top[:, :, :1]
        if disable_lm:
            context = torch.zeros_like(keyboard.embed(tokens))
        else:
            context = keyboard.net(input_ids=tokens, valid=mask, return_logits=False)["hidden"]
        texts = [keyboard.tok.decode(row).strip() for row in ids]
        return Draft(tokens, mask, context, evidence, relative, s.ids[idx+1], route[rows, frame], ids, texts)

    def labels(self, draft, texts):
        action = torch.full((*draft.tokens.shape, 3), -100, dtype=torch.long)
        word = action.clone()
        accepted = 0
        for i, (ids, pred, text) in enumerate(zip(draft.ids, draft.text, texts, strict=True)):
            if not ids or not text:
                continue
            if tokenize_for_mer(pred) == tokenize_for_mer(text):
                target = ids
            else:
                target = []
                for piece in self.speech.sp.encode(spoken_word_starts(transcript(text)), out_type=int):
                    src = self.speech.labels.get(piece)
                    if src is None:
                        surface = self.speech.sp.id_to_piece(piece)
                        if surface == "<unk>":
                            break
                        target.extend(self.keyboard.tok.encode(surface.replace("▁", " ")))
                    else:
                        k = self.speech.destination[src]
                        if self.names[k]:
                            target.append(k)
                else:
                    if target:
                        result = edit_targets(ids, target, self.names)
                        if result is not None:
                            a, w = result
                            action[i, :len(a)] = torch.tensor(a)
                            word[i, :len(w)] = torch.tensor(w)
                            accepted += 1
                continue
            action[i, :len(ids)+1] = 0
            action[i, 0, 0] = -100
            accepted += 1
        return action.to(draft.tokens.device), word.to(draft.tokens.device), accepted


class Deliberation(nn.Module):
    def __init__(self, input_width=512, width=256, layers=4):
        super().__init__()
        self.spec = dict(input_width=input_width, width=width, layers=layers)
        self.acoustic = nn.ModuleList([nn.Sequential(nn.LayerNorm(512), nn.Linear(512, width))
                                       for _ in range(3)])
        self.tap = nn.Conv1d(width, width, 5, groups=width)
        self.lexical = nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, width))
        self.context = nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, width))
        self.prompt = nn.Linear(20, width)
        self.position = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(
            width, width//64, width*3, dropout=.075, activation="gelu",
            batch_first=True, norm_first=True) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 3)
        self.specialists = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                                       nn.Linear(width, width)) for _ in range(3)])
        self.policy = nn.Linear(width, 9)
        self.output = nn.Linear(width, 3*input_width)
        self.baseline = nn.Parameter(torch.tensor(.35))
        nn.init.zeros_(self.policy.weight)
        with torch.no_grad():
            self.policy.bias.copy_(torch.tensor([2., 0., 0., 3., -8., 0., 5., -8., 0.]))

    def forward(self, draft, embed):
        x = sum(layer(draft.acoustic[:, :, :, j]) for j, layer in enumerate(self.acoustic))
        x = self.tap(x.flatten(0, 1).transpose(1, 2)).squeeze(-1).view(*draft.tokens.shape, -1)
        post = draft.scores[..., 1:].float().softmax(-1)
        alt = (embed(draft.candidates) * post[..., None]).sum(-2)
        x = x + self.lexical(alt) + self.context(draft.context)
        features = torch.cat([draft.scores.clamp(-24., 24.)/8., draft.route.softmax(-1)], -1)
        x = x+self.prompt(features)
        x = x*draft.mask[..., None]
        x = x+self.position(x.transpose(1, 2)).transpose(1, 2)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=~draft.mask)
        x = self.norm(x)
        gate = (self.gate(x)+draft.route.clamp(-5., 5.)*.5).softmax(-1)
        h = x + sum(gate[..., i:i+1]*op(x) for i,op in enumerate(self.specialists))
        policy = self.policy(h).unflatten(-1, (3, 3)).float()
        return policy, h

    def words(self, hidden, selected, draft, embed):
        b, t, k = selected
        vectors = self.output(hidden[b, t]).unflatten(-1, (3, self.spec["input_width"]))
        z = vectors[torch.arange(len(k), device=k.device), k]
        logits = F.linear(z, embed.weight[BYTE_OFFSET:PHONETIC_START]).float()
        # The acoustic shortlist is a prior, never an output mask.
        acoustic = draft.scores[b, t, 1:].clamp(-12., 0.)+12.
        weight = self.baseline.clamp(0., 1.)*(k == 0).float()
        logits = logits.scatter_add(1, draft.candidates[b, t]-BYTE_OFFSET, weight[:, None]*acoustic)
        current = (draft.tokens[b, t]-BYTE_OFFSET).clamp_min(0)
        logits[torch.arange(len(k), device=k.device), current] -= (k == 0).float()*1e4
        return logits

    def loss(self, draft, embed, actions, words):
        policy, hidden = self(draft, embed)
        act = F.cross_entropy(policy.flatten(0, 2), actions.flatten(), ignore_index=-100,
                              weight=policy.new_tensor([1., 2., 2.]), reduction="none")
        act = act.sum() / (actions[..., 0] >= 0).sum().clamp_min(1)
        selected = (words >= 0).nonzero(as_tuple=True)
        logits = self.words(hidden, selected, draft, embed)
        correct = words[selected]-BYTE_OFFSET
        lex = F.cross_entropy(logits, correct, reduction="sum") / max(1, len(correct))
        hits = (logits.argmax(-1) == correct).sum()
        return act, lex, hits, len(correct)


    def edits(self, draft, embed):
        """Compare the most likely edit with copying under the same action prior."""
        policy, hidden = self(draft, embed)
        policy[..., 1:] -= math.log(2.)
        policy[..., 1:, 1] = -torch.inf
        # Costly word predictions cannot rescue an action far below copying.
        active = (policy[..., 2] > policy[..., 0]-2.) & draft.mask[..., None]
        active[:, 0, 0] = False
        idx = active.nonzero(as_tuple=True)
        logits = self.words(hidden, idx, draft, embed)
        prob, choice = logits.log_softmax(-1).max(-1)
        odds = torch.full_like(policy[..., 0], -torch.inf)
        odds[idx] = policy[..., 2][idx]+prob
        tokens = torch.zeros_like(odds, dtype=torch.long)
        tokens[idx] = choice+BYTE_OFFSET
        remove = policy[..., 1] > odds
        delta = torch.maximum(odds, policy[..., 1])-policy[..., 0]
        delta[:, 0, 0] = -torch.inf
        return delta, tokens.masked_fill(remove, 0)


def apply_edits(ids, delta, tokens, threshold):
    out = []
    for i in range(len(ids)+1):
        if i:
            selected = tokens[i][0] if delta[i][0] > threshold else ids[i-1]
            if selected:
                out.append(selected)
        for k in (1, 2):
            if delta[i][k] <= threshold:
                break
            out.append(tokens[i][k])
    return out

