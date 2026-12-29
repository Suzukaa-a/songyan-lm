"""Train a single keyboard LM to choose between competing acoustic paths."""

from collections import Counter
from dataclasses import asdict, replace
import json
import random

import torch
from torch.nn import functional as F

from .attention_adaptation import AttentionAdapters
from .data_utils import tokenize_for_mer
from .language_routing import LanguageSupervision
from .mobile_qat import prepare_keyboard
from .tokenizer import BOS_ID, VERBATIM_ID
from .unified_batches import collate_text
from .unified_moe import UnifiedMoEConfig


PREFIX = [BOS_ID, VERBATIM_ID]


def spoken_reference(text, group):
    # The literal recognizer emits a space before a Latin word, not after it.
    # Preserve the Cantonese training script while removing display punctuation.
    units = tokenize_for_mer(text, lang="en" if group == "yue" else "cmn")
    return "".join((" " if t.isascii() else "")+t for t in units).strip()


def shared_updates(model, rank, *, mobile=False):
    # Keep the vocabulary, the typing-specific embeddings and the routing weights intact.
    paths = {name for name, layer in model.named_modules() if name.startswith("net.layers.")
             and (".attn." in name or ".moe.shared." in name) and isinstance(layer, torch.nn.Linear)}
    updates = AttentionAdapters(model, rank, False, paths=paths, attach=not mobile)
    updates.spec = dict(rank=rank, paths=updates.paths, decoder=model.spec["decoder"])
    if mobile:
        prepare_keyboard(model, updates)
        updates.spec["quantization"] = "w8a8_q8g32_kv"
    return updates


def gate_updates(model):
    model.requires_grad_(False)
    prepare_keyboard(model)
    live = torch.nn.ModuleDict({str(i): block.moe.language_gate
                                for i, block in enumerate(model.net.layers)
                                if block.moe.language_gate is not None})
    if not live:
        raise ValueError("Select decoder layers for the keyboard language gates")
    live.requires_grad_(True)
    live.spec = dict(kind="language_gates", decoder=asdict(model.net.cfg),
                     quantization="w8a8_q8g32_kv")
    return live


@torch.no_grad()
def merge_keyboard(checkpoint, update):
    spec = update["spec"]
    if spec.get("kind") == "language_gates":
        cfg = UnifiedMoEConfig(**checkpoint["spec"]["decoder"])
        target = UnifiedMoEConfig(**spec["decoder"])
        if (replace(cfg, language_layers=target.language_layers) != target
                or cfg.language_layers not in (0,target.language_layers)):
            raise ValueError("Select the keyboard used to train the language gates")
        for i in range(target.n_layers-target.language_layers,target.n_layers):
            checkpoint["model"][f"net.layers.{i}.moe.language_gate.weight"] = update["model"][f"{i}.weight"]
        checkpoint["spec"]["decoder"] = spec["decoder"]
        return
    if UnifiedMoEConfig(**checkpoint["spec"]["decoder"]) != UnifiedMoEConfig(**spec["decoder"]):
        raise ValueError("Use the matching keyboard for the ranking checkpoint")
    weights = checkpoint["model"]
    factors = update["model"]
    for i, name in enumerate(spec["paths"]):
        left = factors[f"updates.{i}.b"].float()
        right = factors[f"updates.{i}.a"].float()
        weights[name] = torch.addmm(weights[name].float(), left, right)


def merge_context_update(weights, decoder, initial, update):
    """Fold the supervised context layers after the original Q8 ranking update."""
    from pathlib import Path

    config = update["schedule"]
    if (not initial or Path(config["initial"]).parts[-2:] != Path(initial).parts[-2:]
            or UnifiedMoEConfig(**decoder) != UnifiedMoEConfig(**config["decoder"])):
        raise ValueError("Select the original keyboard and its starting update")
    if "adapter" in config:
        merge_keyboard({"model":weights, "spec":{"decoder":decoder}},
                       {"model":update["model"], "spec":config["adapter"]})
        return
    for name, value in update["model"].items():
        if name not in weights or value.shape != weights[name].shape:
            raise ValueError("Incompatible keyboard projection: " + name)
    weights.update(update["model"])


def list_loss(values, positions, sizes, acoustics, edits, weight, bonus, *, risk=0.):
    """Maximize probability mass on all paths tied for the smallest reference edit cost."""
    n, width = len(sizes), max(sizes)
    slots = [i*width+j for i, size in enumerate(sizes) for j in range(size)]
    source = torch.as_tensor(slots, device=values.device)
    scores = values.new_tensor(acoustics)
    scores = scores.index_add(0, positions, weight*(values + bonus))
    padded = scores.new_full((n*width,), -torch.inf)
    posterior = padded.scatter(0, source, scores).view(n, width)
    optimal = scores.masked_fill(values.new_tensor(edits) > 0, -torch.inf)
    good = padded.scatter(0, source, optimal).view(n, width)
    loss = torch.logsumexp(posterior, 1) - torch.logsumexp(good, 1)
    if risk:
        # A correct word can start many nats behind the dictionary winner
        # after an edit. Spend more of the gradient on contests that the LM
        # can still decide. 1 - exp(-loss) is the probability of a wrong path.
        loss = (1.-risk)*loss - risk*torch.expm1(-loss)
    return loss.mean()


def competing_paths(options, gap):
    """Keep only alternatives inside the mobile acoustic cutoff."""
    if gap is None:
        return options
    best = max(score for _, score, _ in options)
    kept = [(s, a, cost) for s, a, cost in options if a >= best-gap]
    # A pruned transcript may have set the original minimum. The keyboard
    # can learn only the difference between the remaining alternatives.
    least = min(cost for _, _, cost in kept)
    if all(cost == least for _, _, cost in kept):
        return []
    return [(s, a, cost-least) for s, a, cost in kept]


class RankingBatch:
    def __init__(self, directory, tok, seed, device, *, plain=False, literal=False, gap=None):
        self.tok = tok
        self.plain = plain
        self.rng = random.Random(seed)
        self.device = device
        self.lang = LanguageSupervision(tok, device)
        self.examples = []
        with (directory / "groups.jsonl").open() as f:
            for key, text, choices in map(json.loads, f):
                if literal:
                    text = spoken_reference(text, key)
                for row in choices:
                    options = competing_paths(row, gap)
                    if options:
                        self.examples.append((key, text, options))
        if not self.examples:
            raise ValueError("No transcripts with different edit costs inside the acoustic cutoff")
        self.pending = []
        self.counts = Counter()
        self.missed = 0

    def draw(self, batch, limit):
        refs, labels, groups = [], [], []
        for _ in range(batch):
            if not self.pending:
                self.pending = self.examples.copy()
                self.rng.shuffle(self.pending)
            key, truth, options = self.pending.pop()
            self.counts[key] += 1
            self.missed += int(options[0][2] > 0)
            if len(options) > limit:
                # Keep at least one contrast, even if the first few acoustic alternatives only differ in case.
                other = next(p for p in options[1:] if (p[2] == 0) != (options[0][2] == 0))
                options = [options[0], other, *self.rng.sample([p for p in options[1:] if p is not other], limit-2)]
            refs.append(truth)
            labels.append(key)
            groups.append(options)
        return refs, labels, groups

    def prepare(self, texts):
        # The ordinary keyboard LM ranks partial segments given BOS and no
        # terminal event, even when a different word follows in the next block.
        prefix = [BOS_ID] if self.plain else PREFIX
        seqs = [(prefix+self.tok.encode(t, add_eos=not self.plain), len(prefix)) for t in texts]
        return collate_text(seqs, self.device)

    def objectives(self, model, args):
        refs, labels, rows = self.draw(args.batch, args.limit)
        x, pos, targets = self.prepare(refs)
        labels = self.lang.targets(labels, x.size(1), pos, targets)
        out = model.net(x, valid=x.ne(0), router_group_targets=labels, return_logits=False)
        hidden = out["hidden"].flatten(0, 1).index_select(0, pos)
        ce = F.cross_entropy(model.logits(hidden), targets)
        language = out["router_prior_loss"]
        loss = args.reference_weight*ce + .08*language + .005*out["aux_loss"]
        if not args.rank_weight:
            return loss, ce.detach(), ce.new_zeros(()), language.detach()
        texts, raw, errors = zip(*(item for row in rows for item in row))
        ids, where, truth = self.prepare(texts)
        logits = model.supervised(model.embed(ids), where)
        values = -F.cross_entropy(logits, truth, reduction="none")
        contrast = list_loss(values, where//ids.size(1), list(map(len, rows)), raw, errors, args.lm, args.bonus)
        return loss + args.rank_weight*contrast, ce.detach(), contrast.detach(), language.detach()


def prefix_pruning_loss(logps, positions, width, groups):
    """Penalize a labelled prefix falling outside the native four-way beam."""
    # The training lists contain complete paths. Estimate the lookahead for a
    # prefix by its best available continuation. Several words starting with
    # the same characters occupy only one slot, even with different priors.
    priors, target, live, done = [], [], [], []
    slots = max(4, max(map(len, groups)))
    for options in groups:
        start = len(priors)
        priors.extend(p for _, p in options)
        gold = options[0][0][1:]
        for depth in range(1, len(gold)):
            leading, ended = {}, []
            for j, (tokens, p) in enumerate(options, start):
                if len(tokens)-1 < depth:
                    ended.append(j*width+depth-1)
                    continue
                prefix = tuple(tokens[1:depth+1])
                if prefix not in leading or p > priors[leading[prefix]]:
                    leading[prefix] = j
            correct = leading.pop(tuple(gold[:depth]))
            if not leading and not ended:
                continue
            target.append(correct*width+depth-1)
            other = [j*width+depth-1 for j in leading.values()]
            live.append(other + [-1]*(slots-len(other)))
            done.append(ended + [-1]*(slots-len(ended)))
    if not target:
        return logps.sum()*0.
    # A completed candidate can set the score cutoff but no longer takes
    # up a live prefix slot. Its score stays fixed through padded positions.
    row = logps.new_zeros(len(priors)*width).scatter(0, positions, .6*(logps+5.))
    scores = row.view(-1, width).cumsum(1) + logps.new_tensor(priors)[:, None]
    values = torch.cat((scores.flatten(), logps.new_full((1,), -torch.inf)))
    def take(indices):
        return values[torch.as_tensor(indices, device=values.device)]
    rivals = take(live).topk(4, dim=1).values
    best = torch.maximum(rivals[:, 0], take(done).amax(1))
    threshold = torch.maximum(best-6., rivals[:, 3])
    return F.softplus(threshold-take(target)).mean()


class KeyRankingBatch:
    """Score the same unconditioned Han prefixes as sym_compose."""

    def __init__(self, directory, tokenizer, seed, device):
        self.seed = seed
        self.device = device
        self.groups = []
        self.epoch = None
        self.counts = Counter()
        ids = tokenizer.unicode_char_to_id
        with (directory/"groups.jsonl").open() as f:
            for layout, distance, paths in map(json.loads, f):
                self.counts[layout, bool(distance)] += 1
                # The reference comes from the typing corpus, never from the
                # decoder. The other options share the same observed keystrokes.
                self.groups.append([([BOS_ID, *(ids[ch] for ch in text)], prior)
                                    for text, prior in paths])

    def shuffled_batch(self, step, batch):
        # Derive the offset from the step so resuming mid-epoch needs no RNG checkpoint.
        size = len(self.groups)
        epoch, offset = divmod((step - 1) * batch, size)
        result = []
        while len(result) < batch:
            if self.epoch != epoch:
                self.order = self.groups.copy()
                random.Random(self.seed + epoch).shuffle(self.order)
                self.epoch = epoch
            result.extend(self.order[offset:offset + batch - len(result)])
            epoch += 1
            offset = 0
        return result

    def loss(self, model, step, batch, limit, *, prefix_weight=0., risk=0., label_weight=0.,
             shuffle_epochs=False):
        rng = random.Random(self.seed + step)
        choices, prior, edits, sizes = [], [], [], []
        selected = []
        rows = self.shuffled_batch(step, batch) if shuffle_epochs else rng.sample(self.groups, batch)
        for options in rows:
            if len(options) > limit:
                options = [*options[:2], *rng.sample(options[2:], limit-2)]
            selected.append(options)
            sizes.append(len(options))
            for i, (tokens, score) in enumerate(options):
                choices.append((tokens, 1))
                prior.append(score)
                edits.append(int(i > 0))
        ids, positions, gold = collate_text(choices, self.device)
        logits = model.supervised(model.embed(ids), positions)
        logps = -F.cross_entropy(logits, gold, reduction="none")
        sequence = positions//ids.size(1)
        loss = list_loss(logps, sequence, sizes, prior, edits, .6, 5., risk=risk)
        if label_weight:
            # A rare target may trail every lexical rival. Its text likelihood
            # still provides a learning signal when the list risk saturates.
            gold_tokens = logps.new_tensor(edits)[sequence].eq(0)
            loss = loss - label_weight*(gold_tokens*logps).sum()/gold_tokens.sum()
        if prefix_weight:
            loss = loss + prefix_weight*prefix_pruning_loss(logps, positions, ids.size(1), selected)
        return loss

