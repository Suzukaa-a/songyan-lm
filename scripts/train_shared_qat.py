#!/usr/bin/env python3
"""Recover the mixed-precision shared speech tower from labelled multilingual audio.

Usage: python scripts/train_shared_qat.py --experiment lectureTransfer --out sharedQat \
    --eligible expandedSpeech/eligible.jsonl.gz --validate-every 0 --preflight
"""
from argparse import ArgumentParser, Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
import struct
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.nn.utils import parametrize

from calibrate_transfer_encoder import calibrate
from export_acoustic_transfer import export
from export_ctc_mobile import BLOCK_PROJECTIONS
from export_mandarin_reader import write_style_weights
from export_mobile import Writer
from songyan_omni.acoustic_blend import layer_index
from songyan_omni.acoustic_quant import pack_group32
from songyan_omni.attention_adaptation import LowRank
from songyan_omni.mobile_qat import MergedLinear, group_codes, learned_scales, row8, scale_key
from songyan_omni.surface_ctc import SurfaceCTC
from songyan_omni.unified_batches import bucket
from train_bilingual_transfer import AudioBatches, microphone_batch, optimize, reading_contrast, supervised_audio, training_audio
from train_shared_readout import fixed_speech
from train_switch_density import setup


SPAN = (10, 50)


class GroupedWeight(nn.Module):
    def __init__(self, codes, scales):
        super().__init__()
        self.register_buffer("codes", group_codes(codes), persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.delta = nn.Parameter(torch.zeros_like(scales, dtype=torch.float32))

    def forward(self, weight):
        scales = learned_scales(self.scales, self.delta)
        return (self.codes * scales.float().unsqueeze(-1)).flatten(1).to(weight.dtype)


@torch.no_grad()
def grid_for(speech, args, eligible=None):
    if args.grid:
        return torch.load(args.grid, map_location="cpu", weights_only=True)
    path = args.out/"grid.pt"
    if not path.exists():
        if args.resume:
            raise ValueError("Restore the original calibrated grid before resuming")
        table = calibrate(speech, args.speech, args.calibration, eligible=eligible)
        grid = {name: (pack_group32(codes).cpu(), scales.cpu().clone())
                for name, (codes, scales) in table.items() if SPAN[0] <= layer_index(name) < SPAN[1]}
        torch.save(grid, path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)
        print("Calibrated grid", path, len(grid), path.stat().st_size, flush=True)
        return grid
    return torch.load(path, map_location="cpu", weights_only=True)


class RoundedAttention(nn.Module):
    """Fold a low-rank update into each Q8 row before the simulated dot product."""

    def __init__(self, change):
        super().__init__()
        self.change = change

    def forward(self, weight):
        with torch.autocast(device_type=weight.device.type, enabled=False):
            return row8(torch.addmm(weight.float(), self.change.b, self.change.a)).to(weight.dtype)


def attach(speech, grid, *, attention_rank=0):
    # Keep the existing attention hooks and time-dependent residuals active.
    encoder = speech.encoder.requires_grad_(False)
    changes = nn.ParameterDict()
    late = {}
    if attention_rank:
        from songyan_omni.attention_adaptation import AttentionAdapters
        names = {key for key, op in encoder.named_modules() if isinstance(op, nn.Linear)
                 and key.startswith("tp_encoders.") and ".self_attn." in key}
        changes = AttentionAdapters(encoder, attention_rank, False, paths=names, attach=False)
        changes.to(next(encoder.parameters()).device)
        late = dict(zip(changes.paths, changes.updates, strict=True))
    for key, op in list(encoder.named_modules()):
        if not isinstance(op, nn.Linear):
            continue
        if SPAN[0] <= layer_index(key) < SPAN[1]:
            codes, scales = grid[key]
            device = op.weight.device
            weight = GroupedWeight(codes.to(device), scales.to(device))
            weight.delta.requires_grad_(not attention_rank)
            parametrize.register_parametrization(op, "weight", weight)
            if not attention_rank:
                changes[scale_key(key)] = weight.delta
        elif key+".weight" in late:
            parametrize.register_parametrization(op, "weight", RoundedAttention(late[key+".weight"]))
        else:
            with torch.no_grad():
                op.weight.copy_(row8(op.weight))
        op.register_forward_pre_hook(lambda _, x: (row8(x[0]),))
    if not attention_rank:
        changes.paths = list(grid)
        changes.n = sum(v.numel() for v in changes.values())
    return changes


def fit_readout(speech, rank):
    # Quantize the complete projection after folding. A separate floating-point
    # residual here would learn changes too small to survive the mobile export.
    out, dim = speech.weight.shape
    layer = nn.Linear(dim, out, device="meta")
    layer.weight = nn.Parameter(speech.weight.float(), requires_grad=False)
    layer.bias = nn.Parameter(speech.bias.float(), requires_grad=False)
    changes = LowRank(layer, rank, False).to(speech.weight.device)
    changes.n = sum(p.numel() for p in changes.parameters())
    speech.logits = MergedLinear(layer, changes)
    return changes


def routed_scales(grid, adjustment, gate, short=None, interference=None):
    # All decisions reuse the same packed nibbles. The read/dialect route
    # takes precedence so a short recording can still benefit from it.
    with io.BytesIO() as extra:
        dst = Writer(extra, {}, 8)
        write_style_weights(dst, gate)
        for bank in (adjustment, short, interference):
            if bank is None:
                continue
            for index in range(*SPAN):
                for suffix in BLOCK_PROJECTIONS:
                    key = f"encoders.{index-1}.{suffix}"
                    _, scales = grid[key]
                    tuned = learned_scales(scales, bank[scale_key(key)])
                    dst.raw(tuned.contiguous().numpy().astype("<f2", copy=False).tobytes())
        return extra.getvalue()[128:]


def package(args, trained, packed, destination, gate=None, short_scales=None, readout=None, *,
            written=False, conversation_scales=None, attention=None, interference_gate=None,
            interference_scales=None):
    grid = torch.load(args.grid or args.out/"grid.pt", map_location="cpu", weights_only=True)
    adjustment = None
    if trained:
        state = torch.load(trained, map_location="cpu", weights_only=True)
        if state["spec"]["quantization"] != "shared_w4g32_a8" or tuple(state["spec"]["span"]) != SPAN:
            raise ValueError("The snapshot and encoder span must match")
        if state["spec"].get("attention_rank"):
            raise ValueError("Supply the attention factors with --attention-update")
        if state["spec"].get("readout_rank"):
            raise ValueError("Pass a CTC projection with --readout, and encoder scales with --resume")
        adjustment = state["model"]
    if gate and adjustment is None:
        raise ValueError("Select a QAT checkpoint for the second set of scales")
    def extra_bank(path, *, replies):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        spec = saved["spec"]
        if not gate or spec.get("readout_rank") or spec.get("attention_rank") or bool(spec.get("replies")) != replies or any(
                spec[key] != state["spec"][key]
                for key in ("experiment", "quantization", "span", "source", "parent")):
            raise ValueError("Use the matching speech checkpoint for each reading, short or conversation scale bank")
        if Path(spec.get("grid") or path.parent/"grid.pt") != (args.grid or args.out/"grid.pt"):
            raise ValueError("Use the original W4 grid for every scale bank")
        return saved["model"]

    short = extra_bank(short_scales, replies=True) if short_scales else None
    base = extra_bank(conversation_scales, replies=False) if conversation_scales else None
    competing = extra_bank(interference_scales, replies=False) if interference_scales else None
    extra = routed_scales(grid, adjustment, gate, short, competing) if gate else None
    # Conversational audio reads the scales already stored alongside the W4 codes.
    # Replacing these leaves both the file size and the other banks unchanged.
    primary = base if gate else adjustment
    projections = {}
    for name, (codes, scales) in grid.items():
        if primary is not None:
            scales = learned_scales(scales, primary[scale_key(name)])
        projections["encoder."+name+".weight"] = group_codes(codes).flatten(1), scales
    options = Namespace(pool=args.pool, base=args.acoustic, source=args.source, packed=packed,
                        range=(1,50), mix=.25, update=None, learned=None, english=None, out=destination)
    if attention:
        spec = torch.load(attention, map_location="cpu", weights_only=True, mmap=True)["spec"]
        if (not spec.get("attention_rank") or spec["quantization"] != "shared_w4g32_a8"
                or Path(spec["grid"]) != args.grid or Path(spec["source"]) != args.source
                or Path(spec["parent"]) != args.base):
            raise ValueError("Choose late attention from the same W4 grid and acoustic transfer")
        options.update = attention
    output = None
    if readout:
        checkpoint = torch.load(readout, map_location="cpu", weights_only=True)
        spec = checkpoint["spec"]
        if (not spec.get("readout_rank") or spec["quantization"] != "shared_w4g32_a8"
                or Path(spec["grid"]) != (args.grid or args.out/"grid.pt")
                or Path(spec["source"]) != args.source or Path(spec["parent"]) != args.base):
            raise ValueError("Use a CTC projection trained with the same acoustic transfer and W4 grid")
        output = checkpoint["model"]
    export(options, span=SPAN, projections=projections, readout=output)
    if extra:
        with (destination/"audio.syma").open("r+b") as f:
            f.seek(128+12)
            mode, = struct.unpack("<I", f.read(4))
            f.seek(0, 2)
            f.write(extra)
            if written:
                embeddings = torch.load(args.acoustic/"model.pt", map_location="cpu",
                                        weights_only=True, mmap=True)["embed.weight"]
                f.write(embeddings[14].float().numpy().astype("<f4", copy=False).tobytes())
                mode |= 65536
            if interference_gate:
                with io.BytesIO() as buf:
                    dst = Writer(buf, {}, 8)
                    write_style_weights(dst, interference_gate, interference=True)
                    f.write(buf.getbuffer()[128:])
                mode |= 131072
                if competing is not None:
                    mode |= 262144
            total = f.tell()
            f.seek(64)
            f.write(struct.pack("<Q", total))
            f.seek(128+12)
            f.write(struct.pack("<I", mode | 16384 | (32768 if short is not None else 0)))
        print("Routed scale bytes", len(extra), "speech bundle", total, flush=True)


def use_read_batches(batches, numbers=None):
    from pack_mandarin_readings import SOURCES

    # The second set of W4 scales is used for reading and dialect speech.
    # Replay switches and English as well, since the style gate is imperfect.
    groups = batches.samples
    voices = groups.pop("cmn")
    for key, language in (("voice_cn", "zh-CN"), ("voice_tw", "zh-TW")):
        groups[key] = [p for p in voices if p[1]["source"] == "fsicoli/common_voice_22_0:"+language]
    readings = groups.pop("mandarin")
    for key, source in SOURCES.items():
        groups[key] = sorted((p for p in readings if p[1]["source"] == source),
                             key=lambda p: p[1]["duration"])
    batches.sequence = (
        "voice_cn", "aishell1", "yue", "read", "voice_tw", "thchs30", "voice_cn", "switch",
        "aishell1", "voice_cn", "regional_cmn", "aishell1", "voice_tw", "yue", "voice_cn", "en",
        "aishell1", "read", "voice_cn", "thchs30", "yue", "aishell1", "voice_cn", "continuous",
    )
    if numbers:
        from train_mandarin_reader import written_samples
        groups["numbers"] = [(numbers, r) for r in sorted(written_samples(numbers), key=lambda r: r["duration"])]
        # Retain the replay schedule for the other 22 batches, including switches.
        batches.sequence = tuple("numbers" if i in (5, 17) else group
                                 for i, group in enumerate(batches.sequence, 1))
    batches.samples = {k: groups[k] for k in dict.fromkeys(batches.sequence)}
    counts = {k: len(v) for k, v in batches.samples.items()}
    if min(counts.values()) < batches.batch:
        raise ValueError(f"Missing screened reading batches: {counts}")
    print("Read and dialect pools", counts, flush=True)


def use_reply_batches(batches, path, *, balanced=False, exchanges=None):
    from train_mandarin_reader import indexed_replies
    from songyan_omni.mandarin import DISCOURSE_MARKERS

    # Keep complete short utterances from every language. Crops are selected
    # only from the same screened parents as the Mandarin reader.
    pairs = [pair for group in batches.samples.values() for pair in group]
    groups = {key: [] for key in ("cmn", "csw", "regional_cmn", "yue", "en", "reply", "marker", "tiny")}
    for root, r in pairs:
        if r["duration"] < 4:
            groups[bucket(r)].append((root, r))
    def parents():
        return ((r["duration"], [(root, r)]) for root, r in pairs)

    if exchanges:
        counts = Counter()
        for _, (example,) in indexed_replies(parents(), exchanges, switches=True):
            lang = bucket(example[1])
            groups[lang].append(example)
            counts[lang] += 1
        print("Short English and mixed turns", dict(counts), flush=True)
    for _, (example,) in indexed_replies(parents(), path):
        r = example[1]
        groups["reply"].append(example)
        if len(r["text"]) <= 2:
            groups["tiny"].append(example)
        if not DISCOURSE_MARKERS.isdisjoint(r["text"]):
            groups["marker"].append(example)
    for name, items in groups.items():
        if len(items) < batches.batch:
            raise ValueError(f"Need a full batch of short recordings in {name}")
        items.sort(key=lambda x: x[1]["duration"])
    # Ten percent each of isolated syllables, discourse markers and
    # ordinary short replies. Keep one quarter of the batches bilingual.
    batches.samples = groups
    batches.sequence = (
        "cmn", "csw", "tiny", "en", "reply", "yue", "marker", "csw", "cmn", "regional_cmn",
        "csw", "marker", "cmn", "tiny", "en", "csw", "reply", "cmn", "csw", "yue",
    )
    if balanced:
        # Let short English and code-switches compete with the new Mandarin crops.
        batches.sequence = (
            "cmn", "csw", "tiny", "en", "reply", "yue", "marker", "csw", "en", "regional_cmn",
            "csw", "en", "cmn", "tiny", "en", "csw", "csw", "en", "csw", "yue",
        )
    print("Short speech pools", {k:len(v) for k,v in groups.items()}, flush=True)


def run(cli):
    args = setup(cli.experiment)
    for key in ("out", "dev", "golden", "fleurs", "data", "steps", "lr", "batch", "risk",
                "calibration", "resume", "save_every", "validate_every", "seed", "grid"):
        setattr(args, key, getattr(cli, key))
    args.course_dev = args.until = args.clip_recording = None
    args.dev_limit = 320
    args.after = SPAN[0]-1
    args.mask = .10
    args.switch_weight = cli.switch_weight
    args.warmup = 160
    if cli.beam:
        args.beam, args.beam_temperature = cli.beam, cli.beam_temperature
    if cli.export:
        if not cli.packed:
            raise ValueError("Supply an unmodified speech bundle to export its quantized copy")
        return package(args, cli.resume, cli.packed, cli.export, cli.scale_gate, cli.short_scales, cli.readout,
                       written=cli.written_numbers, conversation_scales=cli.conversation_scales,
                       attention=cli.attention_update, interference_gate=cli.interference_gate,
                       interference_scales=cli.interference_scales)

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(.14 if cli.calibrate_only else .36)
    args.out.mkdir(exist_ok=True, parents=True)
    ids = None
    if cli.eligible:
        from select_training_speech import selected_ids
        ids = selected_ids(cli.eligible)
    recovered = None
    if cli.training_shards:
        from songyan_omni.speech_curriculum import caption_changes
        from train_bilingual_transfer import packed_speech_pools
        selected_shards = json.loads(cli.training_shards.read_text())
        recovered = packed_speech_pools(cli.training_shards.parent, selected_shards,
                                        ids, caption_changes(args.switch_additions))
    batches = AudioBatches(args, recovered=recovered)
    batches.meeting = cli.meeting
    batches.peer_speech = cli.peer_speech
    foreground = None
    if cli.acoustic_bank:
        from songyan_omni.acoustic_channel import MobileChannel
        bank = MobileChannel.load(cli.acoustic_bank, "train")
        if cli.foreground:
            foreground = bank
        else:
            batches.channel = bank
        print("Acoustic training", len(bank.rooms), "rooms,", len(bank.ambient),
              "backgrounds,", len(bank.competing), "speech clips", flush=True)
    if cli.aishell:
        batches.include_public_audio([cli.aishell])
    if ids is not None and recovered is None:
        for name, rows in batches.samples.items():
            batches.samples[name] = [(root,r) for root,r in rows if (r["source"],r["id"]) in ids]
    if cli.eligible:
        print("Screened pools", {k:len(v) for k,v in batches.samples.items()}, flush=True)
    if cli.aishell:
        use_read_batches(batches, cli.numbers)
    if cli.replies:
        use_reply_batches(batches, cli.replies, balanced=cli.balanced, exchanges=cli.exchanges)
    counts = Counter()
    seconds = Counter()
    largest = largest_written = longest_joined = (0., 0)
    combined = 0
    for i in range(1, args.steps+1):
        clips = batches.select(i)
        for root, row in clips:
            lang = bucket(row)
            counts[lang] += 1
            seconds[lang] += row["duration"]
        candidate = (max(row["duration"] for root, row in clips), i)
        largest = max(largest, candidate)
        if batches.combine_turns(i, clips):
            combined += 1
            longest_joined = max(longest_joined, candidate)
        if batches.sequence[(i-1) % len(batches.sequence)] == "numbers":
            largest_written = max(largest_written, candidate)
    print("Planned targets", dict(counts), "hours", {k:round(v/3600,2) for k,v in seconds.items()},
          "longest batch", largest, "GPU", torch.cuda.mem_get_info(), flush=True)
    spec = dict(layers=70, encoder_window_mode="full", encoder_lora_active=True, speech_text_ffn_dim=0,
                transfer=(1,50,.25), span=SPAN, quantization="shared_w4g32_a8", calibration=args.calibration,
                experiment=cli.experiment.name, mask=args.mask, source=str(args.source), parent=str(args.base))
    if cli.acoustic_bank:
        spec["acoustic_bank"] = str(cli.acoustic_bank)
    if cli.foreground:
        spec["foreground"] = True
    if cli.peer_speech:
        spec["peer_speech"] = True
    if cli.meeting:
        if not combined:
            raise ValueError("No complete turns to join in this schedule")
        spec["meeting"] = True
        print("Batches with near and far speakers", combined, "of", args.steps, flush=True)
    if cli.eligible:
        spec["eligible"] = cli.eligible.name
    if cli.training_shards:
        spec["training_shards"] = selected_shards
    if cli.grid:
        spec["grid"] = str(cli.grid)
    if cli.aishell:
        spec["aishell"] = str(cli.aishell)
    if cli.replies:
        spec["replies"] = str(cli.replies)
        if cli.exchanges:
            spec["exchanges"] = str(cli.exchanges)
        if cli.balanced:
            spec["balanced"] = True
    with fixed_speech(args) as draft, ThreadPoolExecutor(3) as pool:
        grid = grid_for(draft.speech, args, ids)
        if cli.calibrate_only:
            return
        changes = attach(draft.speech, grid, attention_rank=cli.attention_rank)
        if cli.attention_rank:
            spec.update(attention_rank=cli.attention_rank, rank=cli.attention_rank, paths=changes.paths)
        if cli.initial:
            state = torch.load(cli.initial, map_location="cpu", weights_only=True, mmap=True)
            original = state["spec"]
            if (original.get("readout_rank") or original.get("attention_rank") or original.get("replies")
                    or Path(original.get("grid") or cli.initial.parent/"grid.pt") != cli.grid
                    or any(original[k] != spec[k] for k in ("experiment", "quantization", "span", "source", "parent"))):
                raise ValueError("Select encoder scales from the same experiment and W4 grid")
            changes.load_state_dict(state["model"])
            spec["initial"] = str(cli.initial)
            print("Initialize scales", state["step"], original, flush=True)
        if cli.numbers:
            spec["numbers"] = str(cli.numbers)
            embeddings = torch.load(args.acoustic/"model.pt", weights_only=True, map_location="cpu", mmap=True)
            batches.normalization_prompts = embeddings["embed.weight"][[15, 14]].to(draft.speech.query)
        if cli.homophone_weight:
            from songyan_omni.ctc_teacher import HanContrast
            args.homophone_weight = cli.homophone_weight
            batches.homophones = HanContrast(draft.speech.pieces, draft.speech.query.device)
            print("Same-tone coverage", len(batches.homophones.slots), flush=True)
        if cli.readout_rank:
            changes.requires_grad_(False)
            changes = fit_readout(draft.speech, cli.readout_rank)
            spec.update(readout_rank=cli.readout_rank)
        teacher = None
        if cli.speech_aed:
            from clean_and_distill_phase1 import assert_allowed_teacher_model
            from songyan_omni.ctc_teacher import SurfaceTeacher
            assert_allowed_teacher_model(str(cli.speech_aed))
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                teacher = SurfaceTeacher(cli.speech_aed, draft.speech.pieces, torch.device("cuda"))
            print("Shared Han characters", teacher.alphabet.classes-1, flush=True)
            args.speech_aed = cli.speech_aed
            args.aed_weight = cli.aed_weight
        print("Shared calibration", spec, "parameters", changes.n, flush=True)
        if cli.preflight:
            graph = SurfaceCTC(draft.speech.pieces, partial_han=True)
            if cli.meeting:
                j = longest_joined[1]
                waves, texts, seen = batches.read(j)
                z, sizes, _, _ = training_audio(draft, batches, j, waves)
                sample, valid, *_ = supervised_audio(graph, z, sizes, texts, None, waves, 0.)
                sample.backward()
                print("Conversation batch", j, seen, "recordings", len(waves), "longest",
                      max(map(len, waves))/16000., "loss", sample.item(), "valid", valid.item(), flush=True)
                changes.zero_grad(set_to_none=True)
                del z, sample
            if cli.numbers:
                j = largest_written[1]
                waves, texts, seen = batches.read(j)
                z, sizes, _, _ = training_audio(draft, batches, j, waves)
                sample, valid, _, _, tone = supervised_audio(
                    graph, z, sizes, texts, None, waves, 0., reading_contrast(batches, j))
                if tone is not None:
                    print("Same-tone loss", tone.item(), flush=True)
                    sample = sample + cli.homophone_weight*tone
                sample.backward()
                print("Written batch", j, seen, sample.item(), valid.item(), flush=True)
                changes.zero_grad(set_to_none=True)
                del z, sample
            waves, texts, _, original = microphone_batch(batches, largest[1], foreground)
            if foreground is not None:
                print("Foreground", sum(a is not b for a, b in zip(waves, original, strict=True)),
                      "augmented of", len(waves), flush=True)
            z, sizes, _, _ = training_audio(draft, batches, largest[1], waves)
            loss, valid, mixed, guided, tone = supervised_audio(
                graph, z, sizes, texts, teacher, original, cli.switch_weight, reading_contrast(batches, largest[1]))
            if tone is not None:
                loss = loss + cli.homophone_weight*tone
            if guided:
                guidance, trust, matches = guided
                print("AED guidance", guidance.item(), trust.item(), matches.item(), flush=True)
                loss = loss + cli.aed_weight * guidance
            if cli.switch_weight:
                print("Mixed conditional loss", mixed.item(), flush=True)
                loss = loss + cli.switch_weight * mixed
            if cli.beam:
                from songyan_omni.ctc_beam_risk import beam_risk
                risk, spans, useful = beam_risk(z, sizes, texts, draft.speech.pieces, cli.beam, cli.beam_temperature)
                print("Mobile beam risk", risk.item(), spans.item(), useful.item(), flush=True)
                loss = loss + args.risk*risk
            loss.backward()
            norm = nn.utils.clip_grad_norm_(changes.parameters(), 1., error_if_nonfinite=True)
            print("Calibration step", loss.item(), valid.item(), norm.item(), "gradients",
                  sum(p.grad is not None for p in changes.parameters()), "peak GiB",
                  round(torch.cuda.max_memory_allocated()/2**30, 3), flush=True)
            return
        config = {k: v for k, v in vars(cli).items() if k not in ("dev","golden","data","fleurs","resume","preflight","calibrate_only","scale_gate","short_scales","conversation_scales","written_numbers","interference_gate","interference_scales")}
        if not cli.homophone_weight:
            config.pop("homophone_weight")
        if not cli.switch_weight:
            config.pop("switch_weight")
        if not cli.speech_aed:
            config.pop("speech_aed")
            config.pop("aed_weight")
        if not cli.beam:
            config.pop("beam")
            config.pop("beam_temperature")
        if not cli.readout_rank:
            config.pop("readout_rank")
        config.pop("readout")
        config.pop("attention_update")
        if not cli.attention_rank:
            config.pop("attention_rank")
        if not cli.foreground:
            config.pop("foreground")
        if not cli.peer_speech:
            config.pop("peer_speech")
        if not cli.balanced:
            config.pop("balanced")
        if not cli.meeting:
            config.pop("meeting")
        for key in ("eligible", "grid", "replies", "exchanges", "aishell", "numbers", "initial", "acoustic_bank", "training_shards"):
            if config[key] is None:
                config.pop(key)
        config.update(spec=spec, schedule=list(batches.sequence))
        conf = args.out/"config.json"
        encoded = json.dumps(config, default=str)
        if cli.resume:
            if json.loads(conf.read_text()) != json.loads(encoded):
                raise ValueError("Restore the saved training configuration")
        else:
            with conf.open("x") as f:
                f.write(encoded)
        optimize(args, draft, batches, changes, spec, pool, monotonic(), teacher=teacher, foreground=foreground)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("experiment", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("data","dev","fleurs","golden","resume","packed","export"):
        p.add_argument("--"+key, type=Path)
    for name, value in (("calibration", 48), ("steps", 6400), ("seed", 73419), ("batch", 16),
                        ("save-every", 800), ("validate-every", 800)):
        p.add_argument("--"+name, type=int, default=value)
    p.add_argument("--readout-rank", type=int, default=0,
                   help="Fit only a foldable W8A8 CTC projection on the frozen W4 encoder")
    p.add_argument("--readout", type=Path, help="Fold a trained CTC projection into the speech export")
    p.add_argument("--written-numbers", action="store_true",
                   help="Include the written-number query for longer read speech")
    p.add_argument("--scale-gate", type=Path, help="Export a learned second scale bank for read and dialect speech")
    p.add_argument("--interference-gate", type=Path,
                   help="Detect competing voices and switch the encoder's W4 scales")
    p.add_argument("--interference-scales", type=Path,
                   help="Keep clean reading separate from the W4 scales for overlapping speech")
    p.add_argument("--conversation-scales", type=Path, help="Replace the default W4 scales outside the read and short routes")
    p.add_argument("--short-scales", type=Path, help="Use a short-turn QAT checkpoint outside read and dialect speech")
    p.add_argument("--eligible", type=Path, help="Training IDs from select_training_speech.py")
    p.add_argument("--training-shards", type=Path, help="Packed training audio selection for multilingual adaptation")
    p.add_argument("--grid", type=Path, help="Reuse calibrated W4 codes and scales from another run")
    p.add_argument("--initial", type=Path, help="Adapt compatible W4 scales for reading or competing speech")
    p.add_argument("--numbers", type=Path, help="Replay screened number readings with the written query")
    p.add_argument("--aishell", type=Path, help="Train the read and dialect scales with screened AISHELL-1 audio")
    p.add_argument("--replies", type=Path, help="Specialize group scales on screened short speech and replies")
    p.add_argument("--exchanges", type=Path, help="Include short switches and English crops from mine_short_replies")
    p.add_argument("--balanced", action="store_true",
                   help="Give English and code-switches 25 and 30 percent of short batches")
    p.add_argument("--lr", type=float, default=.0005)
    p.add_argument("--risk", type=float, default=.4)
    p.add_argument("--acoustic-bank", type=Path,
                   help="Mix room responses and ambient or competing speech into half the audio")
    p.add_argument("--attention-rank", type=int, default=0,
                   help="Train Q8 attention factors after the shared W4 layers")
    p.add_argument("--attention-update", type=Path, help="Fold the trained attention into the existing Q8 rows")
    p.add_argument("--foreground", action="store_true",
                   help="Add interfering speech to the student and keep the teacher audio clean")
    p.add_argument("--peer-speech", action="store_true",
                   help="Draw competing voices from other screened turns in the same batch")
    p.add_argument("--meeting", action="store_true",
                   help="Combine complete foreground turns at different distances on a shared microphone")
    p.add_argument("--homophone-weight", type=float, default=0.,
                   help="Contrast same-tone spellings at aligned Mandarin reading positions")
    p.add_argument("--switch-weight", type=float, default=0.,
                   help="Balance conditional Han and English losses within each mixed recording")
    p.add_argument("--speech-aed", type=Path, help="Use frozen FireRed AED scores at aligned Han positions")
    p.add_argument("--aed-weight", type=float, default=.1)
    p.add_argument("--beam", type=int, default=0, help="Train against edit costs within mobile CTC candidates")
    p.add_argument("--beam-temperature", type=float, default=1.35)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--calibrate-only", action="store_true")
    args = p.parse_args()
    if args.training_shards and (not args.eligible or not args.grid or args.aishell or args.replies or
                                args.export or args.calibrate_only or args.validate_every):
        p.error("Use --training-shards with --eligible, --grid and --validate-every 0")
    if args.attention_rank and (not 1 <= args.attention_rank <= 32 or args.readout_rank or args.initial
                                or args.export or args.calibrate_only or not args.grid or not args.eligible):
        p.error("Select a rank in 1..32 with the frozen --grid and screened training IDs")
    if args.attention_update and not (args.export and args.grid):
        p.error("Use --attention-update with --export and its original --grid")
    if args.foreground and (not args.acoustic_bank or not args.eligible or args.meeting or args.export):
        p.error("Foreground training requires screened recordings and an acoustic bank")
    if args.peer_speech and (not args.foreground or args.batch < 2):
        p.error("Use --peer-speech with --foreground and at least two recordings per batch")
    if args.meeting and (not args.acoustic_bank or not args.eligible or args.replies or args.export):
        p.error("Use --meeting with screened speech and a training acoustic bank")
    if args.homophone_weight and (not args.aishell or not 0 < args.homophone_weight <= 1):
        p.error("Set a positive --homophone-weight up to one for reading batches with --aishell")
    if args.switch_weight and (not args.eligible or not 0 < args.switch_weight <= 1):
        p.error("Supply --eligible and a positive --switch-weight up to one")
    if args.speech_aed and (not args.eligible or not 0 < args.aed_weight <= 1):
        p.error("Supply --eligible with a positive --aed-weight up to one for speech guidance")
    if args.beam and (not 2 <= args.beam <= 32 or args.beam_temperature <= 0):
        p.error("Use a beam between 2 and 32 with a positive temperature")
    if args.readout and not args.export:
        p.error("--readout applies to a speech export")
    if args.readout_rank and (args.export or args.calibrate_only or args.readout_rank < 1
                              or not args.grid or not args.eligible):
        p.error("Fit a positive readout rank using --eligible and the original --grid")
    if args.initial and (not args.grid or not (args.aishell or args.foreground or args.training_shards) or args.replies
                         or args.readout_rank or args.calibrate_only or args.export):
        p.error("Use --initial with --grid and a reading or foreground schedule")
    if args.numbers and (not args.initial or not args.aishell or args.steps < 5 or args.validate_every):
        p.error("Use --numbers with --initial, at least five steps and --validate-every 0")
    if args.aishell and (args.replies or not args.eligible):
        p.error("Reading adaptation needs --eligible and a separate run from --replies")
    if (args.balanced or args.exchanges) and not args.replies:
        p.error("Use --balanced or --exchanges with the short training index in --replies")
    if args.replies and not args.eligible:
        p.error("Supply --eligible to select the original recordings for short speech")
    if args.interference_scales and not args.interference_gate:
        p.error("Use --interference-gate to select the scales for overlapping speech")
    if args.interference_gate and not args.scale_gate:
        p.error("Choose the primary --scale-gate for speech without interference")
    if args.written_numbers and not args.scale_gate:
        p.error("Written numbers require a read-speech gate at export")
    if args.conversation_scales and not args.scale_gate:
        p.error("Use --resume for a single scale bank or --scale-gate for several banks")
    if args.short_scales and not args.scale_gate:
        p.error("Short scales need --scale-gate to preserve the read and dialect routes")
    if args.scale_gate and not args.export:
        p.error("--scale-gate applies to an export")
    if args.validate_every < 0:
        p.error("Use --validate-every 0 for training without a validation panel")
    if not (args.export or args.preflight or args.calibrate_only or
            args.validate_every == 0 or all((args.data, args.dev, args.fleurs, args.golden))):
        p.error("Supply the validation directories or use --validate-every 0 for separate scoring")
    run(args)

