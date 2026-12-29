#!/usr/bin/env python3
"""Supervised recovery of W4 speech recognition using labeled train recordings.

Usage: python scripts/train_mobile_aed_qat.py --source FireRedASR2-AED \
    --train reviewAudio --calibration acoustic.pt --out speechRecovery --preflight
Use --refresh-channel to draw new training rooms and codecs from the same source
recordings at every visit. With --paired-channel, a batch of N recordings
produces N clean and N perturbed inputs with identical reference labels.
Validation keeps the original fixed corruptions.
--microbatch limits simultaneous waveforms, including paired copies and
backgrounds. --microbatch-seconds also limits the padded duration of each
forward pass. Gradients still represent one complete optimizer batch.
--init-encoder starts a new acoustic schedule from calibrated weights.
--csw-share reserves a fraction of its updates for code-switched speech.
--conversation splits those updates evenly between spontaneous switches
and the existing mixed pool, leaving monolingual replay unchanged.
For aligned conversations, supply clips.jsonl.gz with packed training
records, parent IDs and sample intervals (turn) beside real_shards/.
--replay-archive uses the same format for additional monolingual speech.
--switch-batches replaces only the mixed steps using a training-only plan.
With --risk, scheduled mixed steps compare whole utterances against
the original transcription. The remaining steps use transcription loss.
--online-beam 8 searches both microphone channels during each mixed update.
Use --risk-weight .3 --beam-contrast to rank hard errors as well as minimize
the expected edit distance. The deployed beam width stays unchanged.
--word-contrasts adds supervision at the first differing piece of two
words with an identical prefix. The original human label stays the target.
--switch-contrast separates word choice from language changes. In mixed
speech it compares the English versus Han log odds across each boundary.
Ordinary transcription loss still applies to monolingual speech and EOS.
--attention-lr initializes rank-8 input factors on the scheduled mixed
recordings as stored, including their fixed channel augmentations.
--attention-only keeps the calibrated acoustic model fixed and trains
only those residuals. Disabling the residuals restores the original path.
--ctc-weight also trains the encoder against the transcript through the
frozen CTC projection. Validation still reports the decoder loss alone.
--temporal-kernels trains the encoder's 33-tap depthwise filters with the
acoustic vectors. The mobile reader already stores these filters directly.
Projection codes remain fixed. With --from-encoder, freeze recovered acoustics
and fit the decoder's affine parameters after optional block removal.
With --cross-scales, fit only W4G32 cross-attention scales in the full
decoder. The phone reads the adjusted scales in its existing layout.
--decoder-scales also fits the decoder self-attention and feed-forward
scales. The tied vocabulary, projection codes and encoder stay frozen.
--joint-decoder-lr fits the same group scales while the acoustic encoder
learns at its own rate. Export folds both updates into the usual W4 model.
--switch-tail keeps the gate input and all shared vectors fixed. Only the
last four acoustic blocks and the decoder learn alternate W4 group scales.
With --joint-token-scales, also adapt decoder vectors and one shared
vocabulary matrix alongside the encoder, without changing the mobile format.
--onset-pairs uses two natural cuts of the same recording to teach the first
token. Only the longer example contains the initial interjection.
"""
from argparse import ArgumentParser, Namespace
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from prepare_commute_audio import at_snr, excerpts, levels, transit_recordings
from songyan_omni.acoustic_channel import MobileChannel
from songyan_omni.aed_adaptation import MobileSpeechAdapter
from songyan_omni.aed_quant import (
    adjusted_scales, decoder_layer_codes, enable_aed_activation8, load_projection_codes, quantize_aed,
    restore_aed_vectors, retain_decoder_layers, temporal_kernel, token_projection_codes, TOKEN_WEIGHT, unpack_codes,
)
from songyan_omni.aed_transfer import AedGuide, END, PAD, START, aed_labels
from songyan_omni.data_utils import tokenize_for_mer
from songyan_omni.train_utils import cosine_warmup_lr_scale


class AcousticVector(nn.Module):
    """Retain the optimizer's FP32 master copy across BF16 rounding."""

    def __init__(self, base):
        super().__init__()
        self.value = nn.Parameter(base.detach().float().clone())

    def forward(self, base):
        return self.value.to(base.dtype)


class CalibratedRows(nn.Module):
    """Fold a gain per output channel or per group into the existing W4G32 scales."""

    def __init__(self, codes, scales, device, *, groupwise=False):
        super().__init__()
        self.register_buffer("codes", unpack_codes(codes.to(device), scales))
        self.register_buffer("scales", scales.to(device))
        shape = scales.shape if groupwise else scales.shape[:1]
        self.gain = nn.Parameter(torch.ones(shape, device=device))

    def forward(self, base):
        scale = adjusted_scales(self.scales, self.gain)
        return (self.codes * scale.float().unsqueeze(-1)).view_as(base).to(base.dtype)


def train_scales(model, calibration, group_layers=0, *, cross=None):
    grouped = ()
    if group_layers:
        depth = len(model.encoder.layer_stack)
        if not 0 < group_layers <= depth:
            raise ValueError(f"Expected 1 to {depth} encoder layers for group scales")
        grouped = tuple(f"encoder.layer_stack.{i}." for i in range(depth-group_layers, depth))
    gains = {}
    matrices = cross if cross is not None else load_projection_codes(calibration)
    for name, (codes, scales) in matrices.items():
        if cross is None and not name.startswith("encoder."):
            continue
        update = CalibratedRows(codes, scales, model.get_parameter(name).device,
                                groupwise=cross is not None or name.startswith(grouped))
        module, field = name.rsplit(".", 1)
        parametrize.register_parametrization(model.get_submodule(module), field, update)
        gains[name] = update.gain
    if not gains:
        raise ValueError("No calibrated acoustic projections in this file")
    return gains


def train_token_scales(model, token):
    dec = model.decoder
    update = CalibratedRows(*token, dec.tgt_word_emb.weight.device, groupwise=True)
    # Both paths must contribute to the same master gain. The phone stores it once.
    for layer in (dec.tgt_word_emb, dec.tgt_word_prj):
        parametrize.register_parametrization(layer, "weight", update)
    return update.gain


@torch.no_grad()
def initialize_gains(gains, checkpoint):
    for name, target in gains.items():
        value = checkpoint[name]
        # A row gain is the same multiplier in every group of that row.
        if value.ndim == 1 and target.ndim == 2:
            value = value[:, None].expand(-1, target.shape[1])
        if target.shape != value.shape:
            raise ValueError(f"Scale update has the wrong dimensions for {name}")
        target.copy_(value)


def switch_tail_parameters(vectors, gains):
    # The gate reads the first twelve blocks. Its input must remain identical
    # to the one used during language calibration, even on a resumed run.
    for value in vectors.values():
        value.requires_grad_(False)
    tail = {}
    for name, value in gains.items():
        value.requires_grad_(value.ndim == 2)
        if value.requires_grad:
            tail[name] = value
    return tail


@torch.no_grad()
def fold_frozen_encoder(model, vectors, gains):
    # Once the checkpoint is loaded these values are constant. Materialize
    # the exact rounded weights once instead of unpacking them per microbatch.
    for name, value in (*vectors.items(), *gains.items()):
        if not value.requires_grad:
            module, field = name.rsplit(".", 1)
            parametrize.remove_parametrizations(model.get_submodule(module), field)


def attach(guide, activation, branch="encoder", *, temporal=False):
    component = getattr(guide.model, branch)
    trainable = {}
    for key, p in list(component.named_parameters()):
        if p.ndim == 1 or (temporal and temporal_kernel(branch+"."+key, p)):
            parent, _, field = key.rpartition(".")
            update = AcousticVector(p)
            parametrize.register_parametrization(component.get_submodule(parent), field, update)
            trainable[branch+"."+key] = update.value
    if activation:
        enable_aed_activation8(guide.model)
    return trainable


def background(bank, seconds, count, seed, step):
    """Draw from the ambient partition only. Never label a competing talker as silence."""
    samples = max(6400, round(16000 * min(10., seconds)))
    rng = np.random.default_rng([seed, step, 3371])
    output = []
    for _ in range(count):
        noise = bank[int(rng.integers(len(bank)))]
        if len(noise) < samples:
            # A repeated sound with an artificial click at every join is a
            # poor stand-in for the same sound recorded over several seconds.
            x = noise
        else:
            offset = int(rng.integers(len(noise)-samples+1))
            x = noise[offset:offset+samples]
        x = x.astype(np.float32)
        scale = 10.**rng.uniform(-2.7, -1.1)
        x *= np.float32(scale/max(1.e-7, np.sqrt(np.mean(x**2))))
        output.append(x / max(1., np.max(np.abs(x))/.97))
    return output


def foreground_pair(ids, waves, scenes, seed, step):
    # The first half holds the original recordings, the second half their
    # perturbed copies. A foreground example keeps the entire transcript.
    rng = np.random.default_rng([seed, step, 30091])
    j = rng.integers(len(ids)//2)
    speech = waves[j]
    scene = scenes[rng.integers(len(scenes))]
    start = rng.integers(len(scene)-len(speech)+1)
    clip = scene[start:start+len(speech)]
    mixed = at_snr(speech, clip, rng.uniform(0., 15.))
    level = rng.uniform(-46., -16.)
    return ids[j], levels(mixed, level), levels(clip, level)


def unseen_transcripts(labels, boundary):
    # Public read-speech corpora can have several speakers reading the same prompt.
    def key(row):
        return tuple(tokenize_for_mer(row[3], lang=row[2], yue_semantic_parity=False))
    seen = {key(row) for row in labels[boundary:]}
    return np.array([i for i in range(boundary) if key(labels[i]) not in seen], dtype=np.int64)


@dataclass(frozen=True)
class MicrophoneTurn:
    path: Path
    start: int
    frames: int

    def __len__(self):
        return self.frames

    def read(self):
        import soundfile as sf

        # Each prefetch worker needs its own seek position in the stereo file.
        audio, _ = sf.read(self.path, start=self.start, frames=self.frames,
                           dtype="float32", always_2d=True)
        if audio.shape != (self.frames, 2):
            raise ValueError("Incomplete microphone recording")
        return audio


def microphone_pairs(directory):
    import soundfile as sf

    meta = json.loads((directory/"training.json").read_text())
    if meta["split"] != "train" or meta["channels"] != ["headset", "DX01C01"]:
        raise ValueError("Expected near and far microphones from the training split")
    sizes = np.load(directory/"sizes.npy", allow_pickle=False)
    with gzip.open(directory/"references.jsonl.gz", "rt") as f:
        labels = list(map(json.loads, f))
    path = directory/"paired.flac"
    info = sf.info(path)
    if (info.samplerate != 16000 or info.channels != 2 or sizes.shape != (len(labels),)
            or len(labels) != meta["records"] or sizes.dtype.kind not in "iu"
            or np.any(sizes <= 0) or info.frames != sizes.sum()):
        raise ValueError("Paired training audio does not match its transcript boundaries")
    stops = sizes.cumsum()
    return labels, [MicrophoneTurn(path, int(end-n), int(n)) for end, n in zip(stops, sizes, strict=True)]


def microbatches(audio, count, seconds, *, group=1):
    width = count or len(audio)
    if seconds:
        # Every waveform is padded. A single long sentence must stay
        # intact even if it exceeds the target on its own.
        width = min(width, max(1, int(seconds*16000)//max(map(len, audio))))
    width = max(group, width//group*group)
    for start in range(0, len(audio), width):
        yield slice(start, start+width)


def supported_tokens(costs, power, channels):
    """Reduce pressure from labels that neither recording can explain."""
    paired = costs.reshape(-1, channels, costs.size(-1))
    # The clearest recording supplies the same weight to both gradients.
    # Differentiating the weight would reward making difficult words worse.
    weight = (-power*paired.detach().amin(1)).exp()
    return (paired.sum(1)*weight).sum()


def word_contrasts(path, corpus, schedule, tokenizer):
    """Read train-only [index, key, position, reference piece, competing piece] rows."""
    selected = scheduled_switches(corpus, schedule)
    result = {}
    size = len(tokenizer.dict.id2word)
    with gzip.open(path, "rt") as src:
        for i, key, pos, target, rival in map(json.loads, src):
            if i not in selected or key != corpus.labels[i][1] or i in result:
                raise ValueError("Word contrasts must refer to distinct scheduled training recordings")
            _, tokens = aed_labels(tokenizer, [corpus.labels[i][3]], "cpu")
            if (not 0 <= pos < tokens.shape[1]-1 or tokens[0, pos].item() != target or
                    target <= END or not END < rival < size or target == rival):
                raise ValueError("Word contrast does not match the source transcription")
            result[i] = pos, rival
    if not result:
        raise ValueError("Expected word contrasts from the mixed training split")
    return result


def word_margin(logits, labels, indices, contrasts):
    # At the first divergent piece both words see exactly the same history.
    # Comparing full continuations would also penalize changes after the word.
    pairs = [(j, *contrasts[i]) for j, i in enumerate(indices) if i in contrasts]
    if not pairs:
        return logits.new_zeros(())
    rows, pos, rival = torch.tensor(pairs, device=logits.device).unbind(1)
    truth = labels[rows, pos]
    gap = logits[rows, pos, truth] - logits[rows, pos, rival]
    return F.softplus(1. - gap).sum()


class SwitchContrast:
    """A common language bias cannot improve a difference of log odds."""

    def __init__(self, tokenizer, device):
        vocab = tokenizer.dict.id2word
        han, latin = [], []
        for i in range(END+1, len(vocab)):
            piece = vocab[i]
            if re.search(r"[\u3400-\u9fff\U00020000-\U000323af]", piece):
                han.append(i)
            elif re.search("[A-Za-z]", piece) and not piece.startswith("<"):
                latin.append(i)
        if not han or not latin:
            raise ValueError("Switch contrasts require both Han and Latin speech tokens")
        self.han = torch.tensor(han, device=device)
        self.latin = torch.tensor(latin, device=device)
        self.script = torch.zeros(len(vocab), dtype=torch.int8, device=device)
        self.script[self.han] = -1
        self.script[self.latin] = 1

    def __call__(self, logits, labels, token_loss):
        targets = labels.clamp_min(0)
        language = self.script[targets]
        han = logits.index_select(-1, self.han).logsumexp(-1)
        latin = logits.index_select(-1, self.latin).logsumexp(-1)
        reference = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        lexical = torch.where(language > 0, latin, han) - reference

        # A word boundary can occupy a token of its own. Compare the two
        # spoken pieces on either side, skipping separators and padding.
        positions = torch.arange(labels.size(1), device=labels.device)
        last = torch.where(language != 0, positions, -1).cummax(1).values[:, :-1]
        previous = last.clamp_min(0)
        direction = language[:, 1:]
        switch = (last >= 0) & (direction * language.gather(1, previous) == -1)
        odds = latin - han
        change = direction * (odds[:, 1:] - odds.gather(1, previous))
        boundary = F.softplus(2. - change).masked_fill(~switch, 0.)
        mixed = switch.any(1, keepdim=True)
        words = torch.where(mixed & (language != 0), lexical, token_loss)
        return words.sum() + boundary.sum()


@dataclass
class ArchiveClip:
    root: Path
    row: dict

    def __len__(self):
        start, end = self.row["turn"]
        return end-start


def audio_samples(clip):
    if isinstance(clip, ArchiveClip):
        from songyan_omni.unified_batches import read_record
        return read_record(clip.root, clip.row)
    if isinstance(clip, MicrophoneTurn):
        return clip.read()[:, 0]
    return clip


def aligned_recordings(panel, *, mixed):
    from pack_training_backup import require_training

    clips, labels = [], []
    with gzip.open(panel/"clips.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            require_training(row)
            start, end = row["turn"]
            if (row["is_csw"] != mixed or not 0 <= start < end or not row["text"].strip()
                    or Path(row["tar"]).name != row["tar"]):
                raise ValueError("Invalid training span or speech group")
            clips.append(ArchiveClip(panel, row))
            language = "csw" if mixed else row["lang"]
            labels.append([row["turn"], row["source"]+"\t"+str(row["id"]), language, row["text"]])
    return clips, labels


class Recordings:
    def __init__(self, root, extension=None, supplement=None, microphones=None, *, conversation=None,
                 replay_archive=None):
        self.pcm = excerpts(root, "original")
        with gzip.open(root/"references.jsonl.gz", "rt") as f:
            self.labels = [json.loads(line) for line in f]
        if len(self.labels) != len(self.pcm) or len({r[1] for r in self.labels}) != len(self.pcm):
            raise ValueError("Expected distinct recording parents")
        boundary = len(self.pcm)//10
        self.conversation = None
        dialogues = (conversation,) if isinstance(conversation, Path) else tuple(conversation or ())
        # Append replay after the mixed panels so saved mixed IDs still resolve.
        for panel in (extension, supplement, *dialogues, replay_archive):
            if not panel:
                continue
            if panel == replay_archive or (panel in dialogues and (panel/"clips.jsonl.gz").is_file()):
                more, labels = aligned_recordings(panel, mixed=panel in dialogues)
            else:
                more = excerpts(panel, "original")
                with gzip.open(panel/"references.jsonl.gz", "rt") as f:
                    labels = [json.loads(line) for line in f]
            if len(more) != len(labels) or len({r[1] for r in labels}) != len(more):
                raise ValueError("Invalid extension recording list")
            if panel == replay_archive:
                prior = {r[1] for r in self.labels}
                if not labels or any(r[2] not in ("cmn", "en", "yue", "regional_cmn") or r[1] in prior for r in labels):
                    raise ValueError("Use distinct monolingual training recordings for replay")
            elif panel in dialogues:
                prior = {r[1] for r in self.labels}
                if not labels or any(r[2] != "csw" or r[1] in prior for r in labels):
                    raise ValueError("Expected a separate set of mixed conversation recordings")
                first = len(self.labels) if self.conversation is None else self.conversation[0]
                self.conversation = np.arange(first, len(self.labels)+len(labels))
            self.pcm.extend(more)
            self.labels.extend(labels)
        self.paired_offset = len(self.labels)
        if microphones:
            labels, pairs = microphone_pairs(microphones)
            self.labels.extend(labels)
            self.pcm.extend(pairs)
        self.held = unseen_transcripts(self.labels, boundary)
        if not self.held.size:
            raise ValueError("No unseen validation transcripts in this speech split")
        self.train = np.arange(boundary, len(self.pcm))
        for name, group in [("fit", self.train), ("held", self.held)]:
            print(name, len(group), dict(Counter(self.labels[i][2] for i in group)),
                  round(sum(len(self.pcm[i]) for i in group)/57600000, 3), "hours", flush=True)

    def audio(self, i):
        return audio_samples(self.pcm[i])

    def batches(self, args):
        if args.csw_share is None:
            yield from self.length_batches(self.train, args.batch, args.seed)
            return
        mixed = np.array([self.labels[i][2] == "csw" for i in self.train])
        general = self.train[mixed]
        schedule = getattr(args, "switch_batches", None)
        if self.conversation is not None and not schedule:
            general = np.setdiff1d(general, self.conversation, assume_unique=True)
        if not general.size or mixed.all():
            raise ValueError("Balancing requires mixed and monolingual training recordings")
        # Independently shuffled epochs keep rare utterances from appearing twice
        # in a length bucket while preserving the other languages' relative shares.
        switches = self.length_batches(general, args.batch, args.seed)
        replay = self.length_batches(self.train[~mixed], args.batch, args.seed+1)
        if schedule:
            with gzip.open(schedule, "rt") as src:
                plan = json.load(src)
            available = set(general)
            if len(plan) != round(args.csw_share*args.steps) or any(
                    not 0 < len(ids) <= args.batch or not set(ids) <= available or len(set(ids)) != len(ids)
                    for ids in plan):
                raise ValueError("Expected one batch of mixed training IDs per scheduled update")
            switches = (np.asarray(ids, dtype=np.int64) for ids in plan)
        elif self.conversation is not None:
            dialogue = self.length_batches(self.conversation, args.batch, args.seed+2)
            switches = (batch for pair in zip(dialogue, switches) for batch in pair)
        step = 0
        while True:
            take_switch = round((step+1)*args.csw_share) > round(step*args.csw_share)
            yield next(switches if take_switch else replay)
            step += 1

    def length_batches(self, pool, batch, seed):
        rng = np.random.default_rng(seed)
        while True:
            ids = rng.permutation(pool)
            width = batch*40
            batches = []
            for offset in range(0, len(ids), width):
                section = sorted(ids[offset:offset+width], key=lambda i: len(self.pcm[i]))
                batches.extend(section[i:i+batch] for i in range(0, len(section), batch))
            rng.shuffle(batches)
            yield from batches

    def refreshed_batches(self, root, stream, seed, first, last, *, paired=False, extension_index=None):
        from speech_training_audio import corrupt, restore_entries, sources
        from songyan_omni.unified_batches import read_record

        cfg = json.loads((root/"training.json").read_text())
        packed = Path(cfg["packed"])
        rows = sources(Namespace(packed=packed, eligible=Path(cfg["eligible"]),
                                 turns=list(map(Path, cfg["turns"]))))
        # The extension records source IDs. The other panels reference individual
        # cropped turns, so a parent ID alone cannot identify the supervised span.
        ordinary = self.train[self.train < self.paired_offset]
        original = {i: (self.pcm[i].root, self.pcm[i].row) for i in ordinary
                    if isinstance(self.pcm[i], ArchiveClip)}
        extension = [i for i in ordinary if i not in original and isinstance(self.labels[i][1], str)]
        # Additional shards must not renumber the base panel's positional labels.
        resolved = restore_entries(extension_index or packed, [self.labels[i] for i in extension])
        original.update({i: (archive, item) for i, (archive, item, _) in zip(extension, resolved, strict=True)})
        for i in ordinary:
            if i in original:
                continue
            index, key, _, label = self.labels[i]
            _, [clip], parent, _ = rows[index]
            if parent != key:
                raise ValueError("Training recording order changed")
            if clip[1]["text"].strip().rstrip("。") != label.strip().rstrip("。"):
                raise ValueError(f"Training transcript changed for recording {i}")
            original[i] = clip
        del rows
        rooms = MobileChannel.load(Path(cfg["rooms"]), "train")
        print("Online speech", len(original), "recordings", len(extension), "extension",
              len(self.pcm)-self.paired_offset, "matched microphone pairs", flush=True)

        def prepare(ids, step):
            pairs = {i: self.pcm[i].read() for i in ids if i >= self.paired_offset}
            clean = [pairs[i][:, 0] if i in pairs else read_record(*original[i]) for i in ids]
            if any(len(x) != len(self.pcm[i]) for x, i in zip(clean, ids, strict=True)):
                raise ValueError("Source audio no longer matches the supervised span")
            # Headsets and distant microphones captured the same turn. Keep
            # their timing and room response instead of adding a second room.
            positions = [j for j, i in enumerate(ids) if i < self.paired_offset]
            synthetic = iter(corrupt([clean[j] for j in positions], rooms, seed, step,
                                     include_clean=not paired))
            rendered = [pairs[i][:, 1] if i in pairs else next(synthetic) for i in ids]
            if paired:
                return np.tile(ids, 2), clean + rendered
            return ids, rendered

        # Keep the sample order and channel seeds independent of worker timing.
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = deque()
            for step in range(first+1, last+1):
                pending.append(pool.submit(prepare, next(stream), step))
                if len(pending) >= 3:
                    yield pending.popleft().result()
            for result in pending:
                yield result.result()

    def score(self, guide, indices, negatives=(), waves=None, *, microbatch=0, microbatch_seconds=0,
              ctc_weight=0., backward=False, contrasts=None, contrast_weight=1.,
              switch_contrast=None, switch_weight=0., support_power=0., online=None):
        channels = 1
        if (support_power or online) and waves is not None:
            # refreshed_batches emits the clean half first. Keep neighbours
            # together even if a duration limit splits the update.
            channels = 2
            order = np.arange(len(indices)).reshape(2, -1).T.ravel()
            indices = np.asarray(indices)[order]
            waves = [waves[i] for i in order]
        x = [self.audio(i) for i in indices] if waves is None else list(waves)
        y = [self.labels[i][3] for i in indices]
        x.extend(negatives)
        y.extend([""]*len(negatives))
        prefix, target = aed_labels(guide.tokenizer, y, guide.device)
        # Averaging microbatch means would give a short utterance or a silence
        # target as much weight as an entire group of long utterances.
        valid = (target != -100).sum()
        totals = torch.zeros(2, device=guide.device)
        for part in microbatches(x, microbatch, microbatch_seconds, group=channels):
            memory, frames, mask = guide.encode(x[part])
            labels = target[part]
            if online:
                preds, risk = online.score(guide, memory, mask, labels)
            else:
                preds = guide.predict(memory, mask, prefix[part]).float()
            if backward and (switch_contrast is not None or support_power or online):
                token_loss = F.cross_entropy(preds.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
                loss = token_loss.sum()
            else:
                loss = F.cross_entropy(preds.flatten(0, 1), labels.flatten(), reduction="sum")
            errors = (preds.detach().argmax(-1) != labels) & (labels != -100)
            if backward:
                objective = loss
                if support_power:
                    objective = supported_tokens(token_loss, support_power, channels)
                if switch_contrast is not None:
                    relative = switch_contrast(preds, labels, token_loss)
                    objective = torch.lerp(loss, relative, switch_weight)
                if ctc_weight:
                    # EOS is a decoder decision. CTC aligns only the spoken
                    # pieces and needs a blank between identical neighbours.
                    sizes = (labels != -100).sum(1)-1
                    logits = guide.model.ctc.ctc_lo(memory)
                    acoustic = F.ctc_loss(logits.float().log_softmax(-1).transpose(0, 1).contiguous(),
                                          labels.clamp_min(0), frames, sizes, blank=0, reduction="sum",
                                          zero_infinity=True)
                    objective = torch.lerp(objective, acoustic, ctc_weight)
                if contrasts:
                    objective = objective + contrast_weight*word_margin(preds, labels, indices[part], contrasts)
                objective = objective/valid
                if online:
                    # Weight edit risk by utterance, including the final short microbatch.
                    objective = objective + online.paired_loss(risk, token_loss, labels)/len(indices)
                objective.backward()
            totals += torch.stack((loss.detach(), errors.sum()))
        return torch.stack((*totals, valid))


def onset_objective(logits, labels):
    """One example includes the leading word, its neighbour starts just after it."""
    choices = labels.view(-1, 2)
    paired = logits.view(len(choices), 2, -1).gather(2, choices[:, None, :].expand(-1, 2, -1))
    # A fixed preference for an interjection cancels in the paired difference.
    odds = paired[:, :, 0] - paired[:, :, 1]
    contrast = F.softplus(2. - (odds[:, 0]-odds[:, 1]))
    return F.cross_entropy(logits, labels) + .25*contrast.mean()


class SpeechStarts:
    """Keep the two starts together through shuffling and resumed training."""

    def __init__(self, path, packed, tokenizer, seed):
        from speech_training_audio import restore_entries
        from songyan_omni.unified_batches import read_record

        with gzip.open(path, "rt") as f:
            pairs = list(map(json.loads, f))
        entries = [row for pair in pairs for row in pair]
        source = iter(restore_entries(packed, entries))
        _, targets = aed_labels(tokenizer, [row[3] for row in entries], "cpu")
        self.items = []
        for i, (longer, shorter) in enumerate(pairs):
            folder, item, _ = next(source)
            next(source)
            lo, end = longer[0]
            cut, right = shorter[0]
            if longer[1] != shorter[1] or end != right or not lo < cut < end:
                raise ValueError("Expected two starts in one recording with the same ending")
            first, second = targets[2*i:2*i+2, 0].tolist()
            if first <= END or second <= END or first == second:
                continue
            pcm = read_record(folder, item)
            self.items.append(((pcm, pcm[cut-lo:]), (first, second)))
        if not self.items:
            raise ValueError("No distinguishable onset pairs in this selection")
        self.seed = seed
        self.epoch = None
        print("Onset pairs", len(self.items), "of", len(pairs), flush=True)

    def batch(self, index, count=4):
        clips, targets = [], []
        for position in range(index*count, (index+1)*count):
            epoch, offset = divmod(position, len(self.items))
            if epoch != self.epoch:
                self.order = np.random.default_rng([self.seed, 29127, epoch]).permutation(len(self.items))
                self.epoch = epoch
            pcm, labels = self.items[self.order[offset]]
            clips.extend(pcm)
            targets.extend(labels)
        return clips, targets

    def loss(self, guide, index):
        clips, targets = self.batch(index)
        memory, _, mask = guide.encode(clips)
        start = torch.full((len(clips), 1), START, dtype=torch.long, device=guide.device)
        predictions = guide.predict(memory, mask, start)[:, 0].float()
        return onset_objective(predictions, torch.tensor(targets, device=guide.device))


def scheduled_switches(corpus, path):
    with gzip.open(path, "rt") as f:
        selected = {i for batch in json.load(f) for i in batch}
    allowed = {i for i in corpus.train if corpus.labels[i][2] == "csw"}
    if not selected or not selected <= allowed:
        raise ValueError("Mine only mixed training recordings")
    return selected


def beam_contrast(logits, tokens, paths, counts, edits, temperature):
    """Compare complete transcripts with the score used by the mobile beam."""
    width = max(counts)
    slots = paths.new_tensor([i*width+j for i, size in enumerate(counts) for j in range(size)])
    reference = slots.remainder(width).eq(0)[paths]
    ce = F.cross_entropy(logits[reference], tokens[reference])
    if width == 1:
        return ce, ce.new_zeros(()), ce.new_ones(())
    # Smoothing belongs inside the token softmax. EOS contributes to the
    # log probability, but the phone counts only printable pieces for length.
    costs = F.cross_entropy(logits/temperature, tokens, reduction="none")
    lengths = costs.new_zeros(len(edits)).scatter_add_(0, paths, torch.ones_like(costs))
    total = costs.new_zeros(len(edits)).scatter_add_(0, paths, costs)
    scores = costs.new_full((len(counts)*width,), -torch.inf)
    scores.scatter_(0, slots, -total/((5+lengths)/6).pow(.6))
    scores = scores.view(-1, width)
    # The expected edit loss saturates when a wrong path owns almost all
    # probability. A pairwise logistic loss still trains on that mistake.
    margins = (scores-scores[:, :1]).flatten()[slots]
    rivals = (costs.new_tensor(counts)-1).clamp_min(1)
    weights = costs.new_tensor(edits)/rivals[slots//width]
    contrast = (weights*F.softplus(margins)).sum()/len(counts)
    return ce, contrast, scores.detach().softmax(-1)[:, 0].mean()


class Alternatives:
    """The dataset label always occupies the first path, even if the search missed it."""

    def __init__(self, args, corpus):
        cfg = json.loads((args.risk/"config.json").read_text())
        source = args.from_encoder or args.init_encoder
        if (cfg["encoder"] != "/".join(source.parts[-2:]) or
                cfg["calibration"] != args.calibration.name or cfg["activation8"] != args.activation or
                cfg["train"] != args.train.name or cfg["extension"] != (args.extension.name if args.extension else None)):
            raise ValueError("Use the acoustic weights and training split that generated these paths")
        self.spec = {**cfg, "weight": args.risk_weight, "temperature": args.temperature}
        if getattr(args, "beam_contrast", False):
            self.spec["beam_contrast"] = True
        self.rows = {}
        schedule = getattr(args, "switch_batches", None)
        if schedule:
            if (cfg.get("objective") != "mer" or cfg["switch_batches"] != schedule.name or
                    cfg["supplement"] != (args.supplement.name if args.supplement else None) or
                    cfg["conversation"] != [path.name for path in args.conversation or ()]):
                raise ValueError("Use the scheduled mixed recordings that generated these paths")
            eligible = scheduled_switches(corpus, schedule)
        else:
            eligible = set(corpus.train)
        for file in sorted(args.risk.glob("train_*.jsonl.gz")):
            with gzip.open(file, "rt") as stream:
                for i, key, rows in map(json.loads, stream):
                    if i not in eligible or key != corpus.labels[i][1] or i in self.rows:
                        raise ValueError("Incorrect training recording for speech paths")
                    self.rows[i] = rows
        if args.preflight and self.rows and not schedule:
            corpus.train = np.array(sorted(self.rows))
        elif self.rows.keys() != eligible:
            raise ValueError("Finish collecting all training speech paths first")
        print("Competing paths", len(self.rows), sum(len(x) for x in self.rows.values()), flush=True)

    def backward(self, guide, corpus, indices, microbatch=0, waves=None, microbatch_seconds=0.):
        _, labels = aed_labels(guide.tokenizer, [corpus.labels[i][3] for i in indices], "cpu")
        tokens = (labels != -100).sum().item()
        if waves is None:
            waves = [corpus.audio(i) for i in indices]
        stats = torch.zeros(3, device=guide.device)
        for part in microbatches(waves, microbatch, microbatch_seconds):
            group = indices[part]
            ce, risk, mass = self.loss(guide, group, labels[part], waves[part])
            # Reference CE is token-weighted. Risk and correct-path probability
            # average whole utterances regardless of their number of candidates.
            ce = ce*((labels[part] != -100).sum().item()/tokens)
            share = len(group)/len(indices)
            (ce + self.spec["weight"]*risk*share).backward()
            stats += torch.stack((ce.detach(), risk.detach()*share, mass*share))
        return stats

    def loss(self, guide, indices, labels, audio):
        from songyan_omni.sequence_risk import sequence_objectives
        answers, counts, edits, origins = [], [], [], []
        for j, i in enumerate(indices):
            ref = labels[j][labels[j] != -100].tolist()[:-1]
            # Only mixed batches have alternatives. A replay example
            # contributes its original transcript loss and zero risk.
            group = [(ref, 0), *self.rows.get(i, ())]
            counts.append(len(group))
            for ids, distance in group:
                answers.append(ids)
                edits.append(distance)
                origins.append(j)
        prefix = np.full((len(answers), max(map(len, answers))+1), PAD, dtype=np.int64)
        target = np.full_like(prefix, -100)
        for j, seq in enumerate(answers):
            prefix[j, :len(seq)+1] = [START, *seq]
            target[j, :len(seq)+1] = [*seq, END]
        # Mine competitors once, then score them again against each actual
        # channel. Never reuse acoustic scores from an earlier rendering.
        memory, _, mask = guide.encode(audio)
        inputs = torch.from_numpy(prefix).to(guide.device)
        if len(answers) == len(indices):
            output = guide.predict(memory, mask, inputs)
        else:
            owners = torch.tensor(origins, device=guide.device)
            output = guide.predict_paths(memory, mask, inputs, owners)
        target = torch.from_numpy(target).to(guide.device)
        active = target != -100
        paths = torch.arange(len(answers), device=guide.device)[:, None].expand_as(target)
        if self.spec.get("beam_contrast"):
            return beam_contrast(output[active].float(), target[active], paths[active], counts, edits,
                                 self.spec["temperature"])
        nll = F.cross_entropy(output[active].float(), target[active], reduction="none")
        return sequence_objectives(nll, paths[active], counts, edits, self.spec["temperature"])


@torch.no_grad()
def evaluate(guide, recordings, args, step):
    total = torch.zeros(3, device=guide.device)
    ids = sorted(recordings.held[:args.validation], key=lambda i: len(recordings.pcm[i]))
    for offset in range(0, len(ids), args.batch):
        total += recordings.score(guide, ids[offset:offset+args.batch], microbatch=args.microbatch,
                                  microbatch_seconds=args.microbatch_seconds)
    loss, errors, count = total.tolist()
    print("Held", step, "labels", int(count), "ce", round(loss/count, 5),
          "token error", round(errors/count, 5), flush=True)


def initialize_attention(adapter, guide, recordings, args, *, switch_contrast=None, contrasts=None):
    # Read the fixed channel renderings so the gradient seed does not advance
    # the paired augmentation stream or depend on worker scheduling.
    def collect():
        for step, ids in enumerate(recordings.batches(args), 1):
            if recordings.labels[ids[0]][2] == "csw":
                recordings.score(guide, ids, microbatch=args.microbatch,
                                 microbatch_seconds=args.microbatch_seconds, backward=True,
                                 switch_contrast=switch_contrast, switch_weight=args.switch_contrast,
                                 support_power=args.support_power,
                                 contrasts=contrasts, contrast_weight=args.contrast_weight)
            if step == min(args.steps, 72):
                break

    energy = adapter.initialize(guide.model, collect)
    boundary = sum(k.startswith("encoder.") for k in adapter.paths)
    print("Gradient energy", "encoder", round(energy[:boundary].mean().item(), 4),
          "cross", round(energy[boundary:].mean().item(), 4), flush=True)


def run(args):
    torch.set_num_threads(1)
    if args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.manual_seed(args.seed)
    recordings = Recordings(args.train, args.extension, args.supplement, args.microphones,
                            conversation=args.conversation, replay_archive=args.replay_archive)
    ambient = MobileChannel.load(args.noise, "train").ambient if args.noise else None
    scenes = transit_recordings(args.transit) if args.transit else None
    if ambient:
        print("Background", len(ambient), "sources", args.noise_count, "per batch", flush=True)
    guide = AedGuide(args.source, torch.device("cuda"))
    decoder_codes = None
    if args.cross_scales or args.decoder_scales or args.joint_decoder_lr:
        decoder_codes = decoder_layer_codes(guide.model, cross_only=args.cross_scales)
    token = token_projection_codes(guide.model) if args.joint_token_scales else None
    quantize_aed(guide.model, calibration=args.calibration)
    spec = {"architecture": "FireRedASR2-AED", "bits": 4, "activation8": args.activation,
            "calibration": args.calibration.name if args.calibration else None,
            "train": args.train.name, "steps": args.steps, "batch": args.batch,
            "seed": args.seed, "lr": args.lr, "warmup": args.warmup}
    frozen = {}
    if args.from_encoder:
        initial = restore_aed_vectors(guide.model, args.from_encoder, args.calibration)
        if "decoder_layers" in initial["spec"] or "token_projection" in initial or "attention" in initial:
            raise ValueError("Start decoder recovery from an acoustic checkpoint")
        frozen["frozen_encoder"] = initial["vectors"]
        if "gains" in initial:
            frozen["gains"] = initial["gains"]
        spec["from_encoder"] = "/".join(args.from_encoder.parts[-2:])
        del initial
        layers = list(range(len(guide.decoder.layer_stack)))
        if args.plan:
            layers = json.loads(args.plan.read_text())[str(args.depth)]["keep"]
            retain_decoder_layers(guide.decoder, layers)
        spec["decoder_layers"] = layers
    if args.attention_only:
        initial = restore_aed_vectors(guide.model, args.init_encoder, args.calibration)
        if ("attention" in initial or "decoder_layers" in initial["spec"] or
                "token_projection" in initial or not initial.get("gains")):
            raise ValueError("Use a calibrated acoustic checkpoint without a decoder or attention update")
        # Preserve the trained W4 scales exactly. Re-estimating them from
        # rounded weights would change unmodified Mandarin recognition.
        frozen.update(frozen_encoder=initial["vectors"], gains=initial["gains"])
        spec.update(attention_only=True, gain_projections=len(initial["gains"]), lr=args.attention_lr)
        del initial
        enable_aed_activation8(guide.model)
        vectors, gains = {}, {}
    elif decoder_codes and not args.joint_decoder_lr:
        # The original checkpoint slot stores packed decoder weights by full path.
        frozen["cross_projections"] = decoder_codes
        spec["cross_scales" if args.cross_scales else "decoder_scales"] = True
        if args.activation:
            enable_aed_activation8(guide.model)
        vectors = {}
        gains = train_scales(guide.model, args.calibration, cross=decoder_codes)
    else:
        vectors = attach(guide, args.activation, "decoder" if args.from_encoder else "encoder",
                         temporal=args.temporal_kernels)
        if args.temporal_kernels:
            if not any(temporal_kernel(k, v) for k, v in vectors.items()):
                raise ValueError("No mobile depthwise filters in this encoder")
            spec["temporal_kernels"] = True
        gains = train_scales(guide.model, args.calibration, args.group_scale_layers) if args.train_scales else {}
    if gains:
        spec["gain_projections"] = len(gains)
    joint = {}
    if args.joint_decoder_lr:
        # Keep acoustic gains separate so an encoder-only starting point
        # never overwrites the new decoder gains or its calibration.
        frozen["cross_projections"] = decoder_codes
        joint = train_scales(guide.model, args.calibration, cross=decoder_codes)
        spec.update(joint_decoder_lr=args.joint_decoder_lr, decoder_layers=list(range(len(guide.decoder.layer_stack))))
    if token is not None:
        frozen["token_projection"] = token
        spec["token_lr"] = args.token_lr
        vectors.update(attach(guide, False, "decoder"))
        gains[TOKEN_WEIGHT] = train_token_scales(guide.model, token)
    if args.group_scale_layers:
        spec.update(group_scale_layers=args.group_scale_layers, group_scale_lr=args.group_scale_lr)
    parameters = [*vectors.values(), *gains.values()]
    if args.switch_tail:
        tail = switch_tail_parameters(vectors, gains)
        parameters = list(tail.values())
        spec["switch_tail"] = True
    adapter = None
    if args.attention_lr is not None:
        adapter = MobileSpeechAdapter(guide.model, layout=args.residual_layout)
        if args.residual_layout != "attention":
            spec["residual_layout"] = args.residual_layout
        spec.update(attention_rank=8, attention_lr=args.attention_lr)
    if ambient:
        spec.update(noise=args.noise.name, noise_count=args.noise_count)
    if args.extension:
        spec.update(extension=args.extension.name, records=len(recordings.train))
    if args.supplement:
        spec.update(supplement=args.supplement.name, records=len(recordings.train))
    if args.replay_archive:
        spec.update(replay_archive=args.replay_archive.name, records=len(recordings.train))
    if args.conversation:
        names = [p.name for p in args.conversation]
        spec.update(conversation=names[0] if len(names) == 1 else names, records=len(recordings.train))
    if args.switch_batches:
        spec["switch_batches"] = args.switch_batches.name
    if args.extension_index:
        spec["extension_index"] = args.extension_index.name
    if args.microphones:
        spec.update(microphones=args.microphones.name, records=len(recordings.train))
    if args.refresh_channel:
        spec["refresh_channel"] = True
    if args.paired_channel:
        spec["paired_channel"] = True
    if args.csw_share is not None:
        spec["csw_share"] = args.csw_share
    if args.ctc_weight:
        spec["ctc_weight"] = args.ctc_weight
    switch_contrast = None
    if args.switch_contrast:
        switch_contrast = SwitchContrast(guide.tokenizer, guide.device)
        spec["switch_contrast"] = args.switch_contrast
    if args.support_power:
        spec["support_power"] = args.support_power
    online = None
    if args.online_beam:
        from songyan_omni.aed_online import OnlineRisk
        online = OnlineRisk(args.online_beam, args.risk_weight, args.beam_contrast)
        spec["online_risk"] = vars(online)
    starts = None
    if args.onset_pairs:
        starts = SpeechStarts(args.onset_pairs, args.extension_index, guide.tokenizer, args.seed)
        spec.update(onset_pairs=args.onset_pairs.name, onset_weight=args.onset_weight)
    if args.init_encoder:
        spec["init_encoder"] = "/".join(args.init_encoder.parts[-2:])
    if scenes:
        spec["transit"] = args.transit.name
    choices = Alternatives(args, recordings) if args.risk else None
    if choices:
        spec["risk"] = choices.spec
    contrasts = None
    if args.word_contrasts:
        contrasts = word_contrasts(args.word_contrasts, recordings, args.switch_batches, guide.tokenizer)
        spec.update(word_contrasts=args.word_contrasts.name, contrast_weight=args.contrast_weight)
        print("Word contrasts", len(contrasts), flush=True)
    groups = [{"params": list(parameters)}] if parameters else []
    if adapter is not None:
        groups.append({"params": list(adapter.parameters())})
        parameters.extend(groups[-1]["params"])
        print("Attention residuals", sum(p.numel() for p in groups[-1]["params"]), flush=True)
    if token is not None:
        groups[0]["params"] = [p for p in parameters if p is not gains[TOKEN_WEIGHT]]
        groups.append({"params": [gains[TOKEN_WEIGHT]]})
    elif args.group_scale_layers and not args.switch_tail:
        groups[0]["params"] = [p for p in parameters if p.ndim != 2]
        groups.append({"params": [p for p in parameters if p.ndim == 2]})
    if joint:
        groups.append({"params": list(joint.values())})
        parameters.extend(joint.values())
    print("Plan", spec, len(parameters), "tensors", sum(p.numel() for p in parameters),
          "microbatch", args.microbatch or "full", "memory", torch.cuda.mem_get_info(), flush=True)
    opt = torch.optim.AdamW(groups, lr=spec["lr"], betas=(.9, .98), weight_decay=0., fused=True)
    stream = recordings.batches(args)
    first = 0
    if args.resume or args.init_encoder:
        state = torch.load(args.resume or args.init_encoder, map_location="cpu", weights_only=True)
        if args.resume and state["spec"] != spec:
            raise ValueError("Schedule or projection pack changed")
        if not args.resume:
            fields = ("architecture", "bits", "activation8", "calibration", "gain_projections")
            if ("decoder_layers" in state["spec"] or ("token_projection" in state and token is None) or
                    (state["spec"].get("temporal_kernels") and not args.temporal_kernels) or
                    any(state["spec"].get(k) != spec.get(k) for k in fields)):
                raise ValueError("Use acoustic weights with the same quantization and calibration")
            print("Starting new acoustic schedule from", args.init_encoder, state["step"], flush=True)
        with torch.no_grad():
            new_decoder = token is not None and "token_projection" not in state and not args.resume
            new_filters = args.temporal_kernels and not state["spec"].get("temporal_kernels") and not args.resume
            for key, v in vectors.items():
                if new_decoder and key.startswith("decoder."):
                    continue
                if new_filters and temporal_kernel(key, v):
                    continue
                v.copy_(state["vectors"][key])
            if gains:
                restored = {k:v for k,v in gains.items() if k != TOKEN_WEIGHT} if new_decoder else gains
                initialize_gains(restored, state["gains"])
            if args.switch_tail:
                # Preserve the base gains once, before training expands the
                # row gains into independent per-group multipliers.
                base = state["base_tail"] if args.resume else state["gains"]
                frozen["base_tail"] = {k: base[k] for k in tail}
            if joint and args.resume:
                initialize_gains(joint, state["gains"])
        if args.switch_tail:
            fold_frozen_encoder(guide.model, vectors, gains)
        if "attention" in state:
            if adapter is None:
                raise ValueError("Restoring this encoder requires --attention-lr")
            adapter.load_state_dict(state["attention"])
        elif adapter is not None:
            initialize_attention(adapter, guide, recordings, args, switch_contrast=switch_contrast,
                                 contrasts=contrasts)
            opt.zero_grad(set_to_none=True)
    if args.resume:
        opt.load_state_dict(state["optimizer"])
        first = state["step"]
        for _ in range(first):
            next(stream)
        print("Resuming", first, "optimizer vectors", len(opt.state), flush=True)
    if not args.preflight:
        args.out.mkdir(parents=True, exist_ok=True)
    else:
        args.validation = min(args.validation, args.batch*2)
    evaluate(guide, recordings, args, first)
    start = monotonic()
    totals = torch.zeros(3, device=guide.device)
    # A partial run must follow the same learning rate curve as the full schedule.
    last = args.stop_after if args.stop_after is not None else args.steps
    if not first < last <= args.steps:
        raise ValueError("Stop after the restored step and within the training schedule")
    if args.preflight:
        last = min(last, first+3)
    training = (recordings.refreshed_batches(args.train, stream, args.seed, first, last,
                                              paired=args.paired_channel, extension_index=args.extension_index)
                if args.refresh_channel or args.paired_channel else ((ids, None) for ids in stream))
    logged = first
    for step in range(first+1, last+1):
        opt.zero_grad(set_to_none=True)
        factor = cosine_warmup_lr_scale(step, args.steps, args.warmup)
        opt.param_groups[0]["lr"] = spec["lr"]*factor
        if token is not None:
            opt.param_groups[1]["lr"] = args.token_lr*factor
        elif args.group_scale_layers and not args.switch_tail:
            opt.param_groups[1]["lr"] = (args.group_scale_lr or args.lr)*factor
        elif adapter is not None and not args.attention_only:
            opt.param_groups[1]["lr"] = args.attention_lr*factor
        if joint:
            opt.param_groups[-1]["lr"] = args.joint_decoder_lr*factor
        ids, waves = next(training)
        negatives = []
        if ambient:
            seconds = len(recordings.pcm[ids[len(ids)//2]])/16000
            negatives = background(ambient, seconds, args.noise_count, args.seed, step)
        if scenes:
            target, mixed, scene = foreground_pair(ids, waves, scenes, args.seed, step)
            ids = np.append(ids, target)
            waves.append(mixed)
            negatives.append(scene)
        if choices:
            stats = choices.backward(guide, recordings, ids, args.microbatch, waves, args.microbatch_seconds)
        else:
            mixed = recordings.labels[ids[0]][2] == "csw"
            stats = recordings.score(guide, ids, negatives, waves, microbatch=args.microbatch,
                                     microbatch_seconds=args.microbatch_seconds, ctc_weight=args.ctc_weight,
                                     backward=True, contrasts=contrasts, contrast_weight=args.contrast_weight,
                                     switch_contrast=switch_contrast, switch_weight=args.switch_contrast,
                                     support_power=args.support_power if mixed else 0.,
                                     online=online if mixed else None)
        # Run the paired clips separately so a long main batch cannot pad them.
        if starts and (step-1) % 4 == 0:
            pair_loss = starts.loss(guide, (step-1)//4)
            (args.onset_weight*pair_loss).backward()
            if step == first+1 or (step-1) % 100 == 0:
                print("Onset", step, round(float(pair_loss.detach()), 5), flush=True)
        grad = nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        opt.step()
        totals += stats
        if step == first+1 or step % 25 == 0 or step == last:
            if choices:
                ce, risk, mass = (totals/(step-logged)).tolist()
                measured = ("ce", round(ce,5), "risk", round(risk,5), "p_ref", round(mass,5))
            else:
                ce, err, n = totals.tolist()
                measured = ("ce", round(ce/n,5), "err", round(err/n,5))
            logged = step
            totals.zero_()
            print("Adapted", step, *measured,
                  "grad", round(float(grad), 4), "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                  "seconds", round(monotonic()-start, 1), flush=True)
        if step % args.save_every == 0 or step == last:
            if not args.preflight:
                path = args.out/f"step_{step:06d}.pt"
                tmp = path.with_suffix(".partial")
                state = dict(step=step, spec=spec, vectors={k:p.detach() for k,p in vectors.items()},
                             optimizer=opt.state_dict(), **frozen)
                if gains:
                    state["gains"] = frozen.get("gains", {}) | {k:p.detach() for k,p in (gains | joint).items()}
                if adapter is not None:
                    state["attention"] = adapter.state_dict()
                torch.save(state, tmp)
                tmp.replace(path)
                print("Saved", path, path.stat().st_size, flush=True)
            evaluate(guide, recordings, args, step)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("train", "source", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--extension-index", type=Path, help="Shard selection for additional recording IDs only")
    p.add_argument("--supplement", type=Path, help="Additional disjoint training parents")
    p.add_argument("--replay-archive", type=Path, help="Additional monolingual recordings in training shards")
    p.add_argument("--conversation", type=Path, nargs="+", help="Additional mixed dialogue training panels")
    p.add_argument("--switch-batches", type=Path, help="Use a planned sequence of mixed training batches")
    p.add_argument("--microphones", type=Path, help="Simultaneous close and distant training microphones")
    p.add_argument("--train-scales", action="store_true", help="Tune the acoustic W4G32 scales during QAT")
    p.add_argument("--attention-lr", type=float,
                   help="Also fit rank-8 Q8 residuals on encoder Q/V and decoder cross-attention K/V")
    p.add_argument("--attention-only", action="store_true",
                   help="Keep the original acoustic vectors and W4 scales fixed")
    p.add_argument("--residual-layout", choices=("attention", "acoustic", "audio_context"), default="attention",
                   help="Choose attention updates, a compact acoustic subset, or all audio cross-attention caches")
    p.add_argument("--temporal-kernels", action="store_true", help="Also train acoustic depthwise time filters")
    decoder = p.add_mutually_exclusive_group()
    decoder.add_argument("--cross-scales", action="store_true", help="Tune only the decoder's speech attention scales")
    decoder.add_argument("--decoder-scales", action="store_true", help="Tune W4G32 scales in all decoder blocks")
    decoder.add_argument("--joint-decoder-lr", type=float,
                         help="Peak decoder scale rate during joint encoder and decoder QAT")
    p.add_argument("--joint-token-scales", action="store_true", help="Jointly adapt the encoder and tied decoder tokens")
    p.add_argument("--token-lr", type=float, default=3e-4, help="Peak learning rate for tied token group scales")
    p.add_argument("--group-scale-layers", type=int, default=0,
                   help="Use independent 32-weight scale updates in the final N encoder blocks")
    p.add_argument("--group-scale-lr", type=float, help="Peak learning rate for independent scale updates")
    p.add_argument("--switch-tail", action="store_true",
                   help="Train only the last four encoder blocks and decoder scales for language routing")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--from-encoder", type=Path, help="Freeze the encoder and train the decoder")
    start.add_argument("--init-encoder", type=Path, help="Update a trained encoder with a new optimizer and schedule")
    p.add_argument("--csw-share", type=float, help="Proportion of updates dedicated to code-switched examples")
    p.add_argument("--ctc-weight", type=float, default=0., help="Fraction of the encoder objective for CTC")
    p.add_argument("--onset-pairs", type=Path, help="Pairs of supervised starts cut from one training recording")
    p.add_argument("--onset-weight", type=float, default=.04, help="Amount of additional first-word supervision")
    p.add_argument("--plan", type=Path)
    p.add_argument("--depth", type=int)
    p.add_argument("--resume", type=Path)
    p.add_argument("--risk", type=Path, help="Competing hypotheses from prepare_aed_risk.py")
    p.add_argument("--online-beam", type=int, default=0,
                   help="Search for competing transcripts on each paired mixed training batch")
    p.add_argument("--risk-weight", type=float, default=1.0)
    p.add_argument("--word-contrasts", type=Path, help="One acoustically checked competing word per training clip")
    p.add_argument("--contrast-weight", type=float, default=1.)
    p.add_argument("--switch-contrast", type=float, default=0.,
                   help="Fraction of mixed speech loss using script-relative supervision")
    p.add_argument("--support-power", type=float, default=0.,
                   help="Weight mixed targets by their better supervised channel probability to this power")
    p.add_argument("--beam-contrast", action="store_true",
                   help="Rank the transcript above beam errors using mobile length and token smoothing")
    p.add_argument("--temperature", type=float, default=1.25)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--microbatch", type=int, default=0, help="Waveforms per forward pass (0 uses the whole batch)")
    p.add_argument("--microbatch-seconds", type=float, default=0,
                   help="Padded audio seconds per forward pass (0 disables duration limits)")
    p.add_argument("--gpu-memory-fraction", type=float, help="Limit the CUDA allocator on a shared GPU")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--stop-after", type=int, help="Save and stop at this step using the full --steps schedule")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--seed", type=int, default=89413)
    p.add_argument("--validation", type=int, default=384)
    p.add_argument("--lr", type=float, default=9.e-5)
    p.add_argument("--activation", action="store_true")
    channel = p.add_mutually_exclusive_group()
    channel.add_argument("--refresh-channel", action="store_true",
                         help="Resample training-room, interfering voice and codec at each visit")
    channel.add_argument("--paired-channel", action="store_true",
                         help="Supervise the original and a new corrupted copy together")
    p.add_argument("--noise", type=Path)
    p.add_argument("--transit", type=Path, help="Pair each background with a labeled utterance in the same scene")
    p.add_argument("--noise-count", type=int, default=2)
    p.add_argument("--preflight", action="store_true")
    opts = p.parse_args()
    if opts.microbatch < 0 or opts.batch < 1 or not 0 <= opts.microbatch_seconds < float("inf"):
        p.error("Use a positive batch and nonnegative microbatch limits")
    if opts.extension_index and not (opts.refresh_channel or opts.paired_channel):
        p.error("A source shard index is only used when refreshing the audio channel")
    if opts.gpu_memory_fraction is not None and not 0 < opts.gpu_memory_fraction <= 1:
        p.error("GPU memory fraction must be in (0, 1]")
    if opts.csw_share is not None and not 0 < opts.csw_share < 1:
        p.error("The code-switching share must be strictly between zero and one")
    if (opts.conversation or opts.switch_batches) and opts.csw_share is None:
        p.error("Mixed recordings and scheduled batches need --csw-share")
    if not 0 <= opts.ctc_weight < 1 or (opts.ctc_weight and opts.from_encoder):
        p.error("CTC requires a trainable encoder and a weight in [0, 1)")
    if opts.microphones and not opts.paired_channel:
        p.error("Matched microphones require --paired-channel")
    if opts.temporal_kernels and (opts.from_encoder or opts.cross_scales):
        p.error("Temporal filters require a trainable encoder")
    if opts.transit and not opts.paired_channel:
        p.error("Transit examples need paired originals and perturbed speech")
    if opts.train_scales and (not opts.calibration or opts.from_encoder):
        p.error("Acoustic scale training needs a calibrated, trainable encoder")
    if opts.residual_layout in ("acoustic", "audio_context") and not opts.attention_only:
        p.error("Acoustic residuals require a frozen speech model. Use --attention-only")
    if opts.attention_only and (opts.attention_lr is None or opts.train_scales or opts.temporal_kernels):
        p.error("Use --attention-only with --attention-lr and without acoustic updates")
    if opts.attention_lr is not None and (
            not 0 < opts.attention_lr < float("inf") or not (opts.train_scales or opts.attention_only)
            or not opts.activation or not opts.calibration
            or not opts.init_encoder or not opts.csw_share or min(72, opts.steps)*opts.csw_share <= .5
            or opts.group_scale_layers or opts.joint_token_scales):
        p.error("Use a positive attention rate, a calibrated W4A8 encoder, mixed batches and a training mode")
    if opts.onset_pairs and (not opts.extension_index or opts.from_encoder or not 0 < opts.onset_weight < float("inf")):
        p.error("Paired starts need the training shard index, trainable encoder and a positive weight")
    if (opts.cross_scales or opts.decoder_scales) and (not opts.from_encoder or not opts.calibration or opts.plan):
        p.error("Decoder scales require a calibrated frozen encoder and the full decoder")
    if opts.joint_decoder_lr is not None and (
            not 0 < opts.joint_decoder_lr < float("inf") or not opts.train_scales or not opts.init_encoder
            or not opts.activation or opts.joint_token_scales or opts.attention_lr is not None):
        p.error("Joint decoder training needs a positive rate and a calibrated W4A8 encoder with trainable scales")
    if opts.switch_tail and (not opts.joint_decoder_lr or opts.group_scale_layers != 4
                             or opts.temporal_kernels or opts.group_scale_lr is not None):
        p.error("Use --switch-tail with --joint-decoder-lr, --group-scale-layers 4 and --lr for the acoustic tail")
    if opts.joint_token_scales and (not opts.train_scales or opts.group_scale_layers or not 0 < opts.token_lr < float("inf")):
        p.error("Joint token training needs acoustic row scales and a positive token learning rate")
    if opts.group_scale_layers and not opts.train_scales:
        p.error("Group scales require --train-scales")
    if opts.group_scale_lr is not None and (not opts.group_scale_layers or not 0 < opts.group_scale_lr < float("inf")):
        p.error("Use a positive learning rate with --group-scale-layers")
    if opts.online_beam and (opts.online_beam < 2 or not opts.paired_channel or not opts.csw_share
                             or opts.microbatch == 1 or opts.risk or opts.noise or opts.transit
                             or not 0 < opts.risk_weight < float("inf")):
        p.error("Online risk needs paired mixed training, at least two paths and a positive risk weight")
    if opts.beam_contrast and not (opts.online_beam or (opts.risk and opts.switch_batches)):
        p.error("Beam contrast needs competing paths with utterance-normalized error rates")
    if opts.word_contrasts and (not opts.switch_batches or opts.risk or not 0 < opts.contrast_weight < float("inf")):
        p.error("Word contrasts require a mixed training schedule, a positive weight and no sequence risk")
    if not 0 <= opts.switch_contrast <= 1 or (opts.switch_contrast and opts.risk):
        p.error("Switch contrast needs a weight between zero and one and no sequence risk")
    if opts.support_power and (not 0 < opts.support_power <= 1 or not opts.paired_channel
                               or not opts.csw_share or opts.microbatch == 1 or opts.risk
                               or opts.noise or opts.transit or opts.switch_contrast):
        p.error("Use a power in (0, 1] with paired mixed batches, at least two slots and no extra paths")
    if opts.risk and (opts.conversation or opts.supplement or opts.replay_archive or opts.refresh_channel or opts.paired_channel
                      or opts.attention_only) and not opts.switch_batches:
        p.error("Extended or paired speech risk needs a mixed training schedule")
    if (opts.plan is None) != (opts.depth is None) or (opts.plan and not opts.from_encoder):
        p.error("Provide --plan and --depth together with --from-encoder")
    if opts.risk and (not (opts.from_encoder or ((opts.attention_only or opts.joint_decoder_lr) and opts.init_encoder))
                      or not opts.calibration or opts.noise or opts.plan or opts.transit or opts.ctc_weight
                      or opts.temperature <= 0 or opts.risk_weight <= 0):
        p.error("Risk training requires a calibrated acoustic checkpoint, full decoder and positive risk settings")
    run(opts)
