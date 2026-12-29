#!/usr/bin/env python3
"""Package a shared keyboard, a SenseVoiceSmall encoder and an optional trained CTC residual.

Usage: PYTHONPATH=src python scripts/export_ctc_mobile.py --keyboard FILE --tokenizer FILE \
  --acoustic DIR --labels JSON --out DIR [--refiner FILE | --detector FILE] [--model-license MODEL_LICENSE]
Acoustic source: SenseVoiceSmall, FunASR team, Alibaba Group.
https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE
"""

import argparse
import json
import math
from pathlib import Path
import re
import struct
import uuid

import torch

from export_mobile import Writer, write_keyboard
from songyan_omni.acoustic_vocabulary import readout_rows, source_pieces
from songyan_omni.tokenizer import SongyanUnifiedTokenizer
from songyan_omni.unified_moe import UnifiedMoEConfig


def filterbank():
    # Kaldi features use triangular weights in mel space and exclude the Nyquist bin.
    low, high = [1127.*torch.log1p(torch.tensor(f/700.)) for f in (20., 8000.)]
    df = (high-low)/81
    freqs = 1127.*torch.log1p(torch.arange(256)*(16000./512./700.))
    center = low + df*torch.arange(1, 81)
    return (1.-(freqs[None]-center[:, None]).abs()/df).clamp_min(0.)


BLOCK_PROJECTIONS = ("self_attn.linear_q_k_v", "self_attn.linear_out",
                     "feed_forward.w_1", "feed_forward.w_2")


def write_encoder(writer, source, rows, itn=True, calibrated=None):
    cmvn = re.findall(r"\[ ([^\]]+) \]", (source/"am.mvn").read_text())
    for line in cmvn[-2:]:
        v = torch.tensor(list(map(float, line.split())))
        if len(v) != 560:
            raise ValueError("SenseVoiceSmall expects 7 stacked frames of 80 log mel bins")
        writer.array(v)
    writer.array(filterbank())
    writer.array(writer.weights["embed.weight"][[0, 1, 2, 14 if itn else 15]])
    for group, n in (("encoders0", 1), ("encoders", 49), ("tp_encoders", 20)):
        for i in range(n):
            prefix = f"encoder.{group}.{i}."
            for norm in ("norm1", "norm2"):
                writer.array(prefix+norm+".weight")
                writer.array(prefix+norm+".bias")
            for layer in BLOCK_PROJECTIONS:
                key = prefix+layer+".weight"
                if calibrated is None:
                    writer.matrix(key)
                else:
                    codes, scale = calibrated[key]
                    if (codes.dtype != torch.int8 or codes.shape != writer.weights[key].shape
                            or scale.shape != (codes.size(0),)):
                        raise ValueError(f"Expected per-row INT8 projection for {key}")
                    writer.raw(codes.contiguous().numpy().tobytes())
                    writer.array(scale)
                writer.array(prefix+layer+".bias")
            taps = writer.weights[prefix+"self_attn.fsmn_block.weight"]
            writer.array(taps[:, 0].T.contiguous())
    for norm in ("encoder.after_norm", "encoder.tp_norm"):
        writer.array(norm+".weight")
        writer.array(norm+".bias")
    source_ids, output_ids = zip(*rows)
    writer.raw(torch.tensor(output_ids, dtype=torch.int32).numpy().astype("<u4").tobytes())
    ids = torch.tensor(source_ids)
    writer.matrix(writer.weights["ctc.ctc_lo.weight"].index_select(0, ids))
    writer.array(writer.weights["ctc.ctc_lo.bias"].index_select(0, ids))


def write_detector(writer, state, threshold=.5):
    # Bake the operating point into the last affine bias. The runtime compares logits to zero.
    for part in ("voice.0", "voice.1", "voice.3"):
        writer.array(state[part+".weight"])
        bias = state[part+".bias"]
        if part == "voice.3":
            bias = bias - math.log(threshold/(1.-threshold))
        writer.array(bias)


def write_refiner(writer, module):
    state = module["model"]
    write_detector(writer, state)
    writer.array(state["norm.weight"])
    writer.array(state["norm.bias"])
    writer.matrix(state["project.weight"])
    writer.array(state["language.weight"])
    writer.array(state["language.bias"])
    for part in ("up", "down"):
        writer.matrix(state[part+".weight"])


def write_frame_route(writer, route, tok, rows):
    from songyan_omni.language_routing import token_languages
    if route["spec"]["middle"] != {"depths": (16, 32, 50), "width": 128}:
        raise ValueError("Select a 128-wide route trained on speech layers 16, 32 and 50")
    state = route["model"]
    # Zero leaves blank, punctuation and digits unchanged.
    kinds = token_languages(tok, "cpu")[torch.tensor([dst for _, dst in rows])]
    writer.raw((kinds+1).byte().numpy().tobytes())
    for i in range(3):
        prefix = f"middle.inputs.{i}."
        writer.array(state[prefix+"0.weight"])
        writer.array(state[prefix+"0.bias"])
        writer.matrix(state[prefix+"1.weight"])
        writer.array(state[prefix+"1.bias"])
    for i in (0, 2):
        prefix = f"middle.mix.{i}."
        writer.matrix(state[prefix+"weight"].transpose(1, 2).flatten(1))
        writer.array(state[prefix+"bias"])
    for layer in (0, 1):
        writer.array(state[f"middle.output.{layer}.weight"])
        writer.array(state[f"middle.output.{layer}.bias"])


def load_speech_experts(path):
    from songyan_omni.routed_acoustic import SpeechExperts

    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = payload["spec"]
    layers = spec["layers"]
    if (not spec["routed"] or spec["dim"] != 512 or not 0 < spec["width"] <= 1024
            or spec["width"] % 16 or not layers or len(set(layers)) != len(layers)
            or min(layers) < 1 or max(layers) > 70):
        raise ValueError("Unsupported acoustic routing layout")
    branch = SpeechExperts(**spec)
    branch.load_state_dict(payload["model"])
    return branch.eval().requires_grad_(False)


def write_speech_experts(writer, branch):
    writer.raw(struct.pack(f"<{len(branch.blocks)}I", *branch.spec["layers"]))
    for block in branch.blocks:
        writer.array(block.gate.weight)
        writer.array(block.gate.bias)
        writer.matrix(block.up.weight)
        writer.matrix(block.down.weight)


def compatible_update(path, base, route):
    settings = json.loads((path.parent/"config.json").read_text())
    if settings.get("fit_expert"):
        raise ValueError("A routed expert must be exported with its gate, not folded into every utterance")
    if Path(settings["base"]) != base:
        raise ValueError("Use the speech experts paired with the full-depth update")
    expected = list(map(str, route)) if route else None
    if settings.get("frozen_route") != expected:
        raise ValueError("Export the same speech router and expert used during shared training")


def fold_updates(acoustic, files, base, *, frozen_route=None):
    from songyan_omni.attention_adaptation import fold_acoustic

    # LoRA factors are not identifiable. Average the induced matrix differences,
    # then quantize once, so the device still runs a single encoder.
    for path in files:
        delta = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if "paths" in delta.get("spec", {}):
            compatible_update(path, base, frozen_route)
            delta = dict(paths=delta["spec"]["paths"], adapter=delta["model"])
        elif len(files) > 1 or frozen_route:
            raise ValueError("Weight averaging requires shared-encoder checkpoints")
        fold_acoustic(acoustic, delta, prefix="encoder.", scale=1./len(files))


def subtract_update(routed, shared):
    """Represent (A - B) as one low-rank projection so W+B+p(A-B) uses the same gate."""
    locations = {key: i for i, key in enumerate(shared["spec"]["paths"])}
    rank = shared["spec"]["rank"]
    values = {}
    for i, key in enumerate(routed["spec"]["paths"]):
        a, b = (routed["model"][f"updates.{i}.{part}"] for part in ("a", "b"))
        j = locations.pop(key, None)
        if j is None:
            left, right = b.new_zeros(b.size(0), rank), a.new_zeros(rank, a.size(1))
        else:
            left = -shared["model"][f"updates.{j}.b"]
            right = shared["model"][f"updates.{j}.a"]
        values[f"updates.{i}.a"] = torch.cat((a, right), 0)
        values[f"updates.{i}.b"] = torch.cat((b, left), 1)
    if locations:
        raise ValueError("The transfer would change the shared stem before the conversation gate")
    return dict(model=values, spec=dict(routed["spec"], rank=routed["spec"]["rank"] + rank))


def write_conversation_expert(writer, probe, path, base, sustained=None, duration=None, *, subtract=None):
    """All routed projections share one activation workspace."""
    temporal = "probe" not in probe
    if temporal:
        from songyan_omni.speech_mode import EarlySpeechMode

        gate = EarlySpeechMode.restore(probe)
        if gate.spec != dict(depth=10, hidden=128, dim=512):
            raise ValueError("Expected the block 10 temporal routing model")
        depth = gate.depth
    else:
        depth = probe["depth"]
        if probe["probe"].shape != (1025,4):
            raise ValueError("Expected four speech routing scores")
    settings = json.loads((path.parent/"config.json").read_text())
    if Path(settings["base"]) != base or not 0 < depth < 36:
        raise ValueError("The probe must use the speech trunk before its first routed layer")
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if subtract is not None:
        data = subtract_update(data, subtract)
    rank = data["spec"]["rank"]
    if data["spec"].get("after", depth) != depth:
        raise ValueError("Use the same number of shared layers in training and in the language router")
    if not 0 < rank <= 128 or rank % 8:
        raise ValueError("The speech expert rank must be a multiple of 8 up to 128")
    writer.raw(struct.pack("<II", depth, rank))
    if temporal:
        params = gate.state_dict()
        for key in ("norm", "frame", "context", "head.0", "head.2"):
            w = params[key+".weight"]
            writer.array(w[:,0].T.contiguous() if key=="context" else w)
            writer.array(params[key+".bias"])
    else:
        writer.array(probe["probe"].T.contiguous())
    write_upper_factors(writer, data, depth, rank)
    if sustained:
        from songyan_omni.speech_mode import SUSTAINED_FRAMES
        options = json.loads((sustained.parent/"config.json").read_text())
        reading = torch.load(sustained, map_location="cpu", weights_only=True, mmap=True)
        if (not options.get("sustained") or Path(options["base"]) != base or
                reading["spec"].get("after") != depth or reading["spec"]["rank"] != rank):
            raise ValueError("The long-form and conversation projections must use the same shared stem and rank")
        writer.raw(struct.pack("<I", SUSTAINED_FRAMES))
        write_upper_factors(writer, reading, depth, rank)
    if duration:
        extra = torch.load(duration, map_location="cpu", weights_only=True, mmap=True)
        width = extra["spec"]["rank"]
        if extra["spec"].get("after") != depth or not 0 < width <= 128 or width % 8:
            raise ValueError("Use a compatible duration update above the speech router")
        writer.raw(struct.pack("<I", width))
        write_upper_factors(writer, extra, depth, width)


def write_upper_factors(writer, data, depth, rank):
    positions = {key: i for i, key in enumerate(data["spec"]["paths"])}
    for number in range(depth, 70):
        block = f"encoders.{number-1}" if number < 50 else f"tp_encoders.{number-50}"
        for key in ("self_attn.linear_q_k_v", "self_attn.linear_out", "feed_forward.w_1", "feed_forward.w_2"):
            name = f"{block}.{key}.weight"
            idx = positions[name]
            a, b = (data["model"][f"updates.{idx}.{part}"] for part in ("a", "b"))
            rows, cols = writer.weights["encoder."+name].shape
            if a.shape != (rank, cols) or b.shape != (rows, rank):
                raise ValueError("The conversation expert must match the base speech projection")
            writer.matrix(a)
            writer.matrix(b)


def export(args):
    license_text = args.model_license.read_bytes() if args.model_license else None
    checkpoint = torch.load(args.keyboard, map_location="cpu", weights_only=True, mmap=True)
    if getattr(args, "keyboard_adapter", None):
        from songyan_omni.ctc_ranking import merge_keyboard
        update = torch.load(args.keyboard_adapter, map_location="cpu", weights_only=True)
        merge_keyboard(checkpoint, update)
    tok = SongyanUnifiedTokenizer.load(args.tokenizer)
    acoustic = torch.load(args.acoustic/"model.pt", map_location="cpu", weights_only=True, mmap=True)
    if getattr(args, "adapter", None):
        files = args.adapter if isinstance(args.adapter, list) else [args.adapter]
        route = getattr(args, "conversation_expert", None)
        if route and not getattr(args, "local_routing", False):
            raise ValueError("Shared training with a fixed route requires frame-local inference")
        fold_updates(acoustic, files, getattr(args, "speech_experts", None), frozen_route=route)
    pieces = source_pieces(json.loads(args.labels.read_text()))
    rows = readout_rows(tok, pieces)
    cfg = UnifiedMoEConfig(**checkpoint["spec"]["decoder"])
    cfg.audio_in_dim = 512
    cfg.audio_fusion_layers = (0, 0, 0, 0)
    refiner, rank, experts, mode = None, 0, 0, 0
    if args.detector:
        detector = torch.load(args.detector, map_location="cpu", weights_only=True)
        mode = 4
    if args.refiner:
        refiner = torch.load(args.refiner, map_location="cpu", weights_only=True)
        spec = refiner["spec"]
        if spec["width"] != cfg.d_model or refiner["step"] != checkpoint["step"]:
            raise ValueError("Select the paired keyboard and CTC refiner checkpoints")
        rank, experts = spec["rank"], spec["experts"]
        if not args.raw or refiner["model"]["down.weight"].count_nonzero():
            mode = 1 | (2 if spec["use_keyboard"] else 0) | (0 if args.raw else 4)
        if mode & 1 and spec.get("shortlist"):
            mode |= 16
        if spec.get("prompt"):
            mode |= 8

    if args.frame_route:
        route = torch.load(args.frame_route, map_location="cpu", weights_only=True)
        mode |= 32
        if args.short_review:
            mode |= 64
    speech_experts = None
    if getattr(args, "speech_experts", None):
        if not args.frame_route or args.refiner:
            raise ValueError("Acoustic experts require frame routing and a literal CTC decoder")
        speech_experts = load_speech_experts(args.speech_experts)
        rank = speech_experts.spec["width"]
        experts = len(speech_experts.blocks)
        mode |= 128
    words = getattr(args, "word_counts", None)
    if words:
        if not args.frame_route or args.refiner:
            raise ValueError("Word counts require frame routing and a literal CTC decoder")
        mode |= 256
    conditional = getattr(args, "conversation_expert", None)
    sustained = getattr(args, "sustained_expert", None)
    if sustained:
        if not conditional:
            raise ValueError("Select a conversation probe before adding long-form speech")
        mode |= 1024
    if conditional:
        if not speech_experts or args.calibrated:
            raise ValueError("The conditional speech expert needs the original frame-routed acoustic model")
        probe = torch.load(conditional[0], weights_only=True, map_location="cpu")
        mode |= 512
        if "probe" not in probe:
            mode |= 2048
    if getattr(args, "local_routing", False):
        if not mode & 2048 or sustained:
            raise ValueError("Local routing needs a temporal probe and one conversation expert")
        mode |= 4096
    duration = getattr(args, "duration_adapter", None)
    if duration:
        if not mode & 4096 or getattr(args, "adapter", None):
            raise ValueError("Duration routing needs the original weights and a frame-local conversation expert")
        compatible_update(duration, args.speech_experts, conditional)
        mode |= 8192
    pair = uuid.uuid4().bytes
    args.out.mkdir(exist_ok=True, parents=True)
    key, sound = args.out/"keyboard.sym", args.out/"audio.syma"
    # Keep the keyboard independently loadable and free of speech-specific matrices.
    with key.with_suffix(".partial").open("wb") as f:
        dst = Writer(f, checkpoint["model"], args.bits)
        write_keyboard(dst, cfg, tok)
        dst.finish(b"SYNM", cfg, checkpoint["step"], pair, 70)
    with sound.with_suffix(".partial").open("wb") as f:
        dst = Writer(f, acoustic, 8)
        dst.raw(struct.pack("<4I", len(rows), rank, experts, mode))
        itn = not args.no_itn and (not refiner or refiner.get("itn", True))
        calibrated = (torch.load(args.calibrated, map_location="cpu", weights_only=True, mmap=True)
                      if args.calibrated else None)
        write_encoder(dst, args.acoustic, rows, itn=itn, calibrated=calibrated)
        if mode & 1:
            write_refiner(dst, refiner)
        elif mode & 4:
            write_detector(dst, detector["model"], args.min_voice)
        if mode & 8:
            dst.array(acoustic["embed.weight"][[0, 3, 4, 7]])
            for layer in ("project", "context"):
                prefix = "prompt." + layer
                dst.matrix(refiner["model"][prefix+".weight"])
                dst.array(refiner["model"][prefix+".bias"])
            dst.array(refiner["model"]["prompt.predict.weight"])
            dst.array(refiner["model"]["prompt.predict.bias"])
        if mode & 32:
            write_frame_route(dst, route, tok, rows)
        if mode & 64:
            # A second view needs only one acoustic prompt, not a second encoder.
            dst.array(acoustic["embed.weight"][[0, 3]].float().mean(0))
        if speech_experts:
            write_speech_experts(dst, speech_experts)
        if words:
            from songyan_omni.word_inventory import write_words
            write_words(dst, words)
        if conditional:
            write_conversation_expert(dst, probe, conditional[1], args.speech_experts, sustained, duration)
        dst.weights = checkpoint["model"]
        dst.finish(b"SYNA", cfg, checkpoint["step"], pair, 70, frame_ctc=True)
    key.with_suffix(".partial").replace(key)
    sound.with_suffix(".partial").replace(sound)
    attribute(args.out, license_text)


def attribute(directory, license_text):
    (directory / "NOTICE").write_text(
        "Acoustic model adapted from SenseVoiceSmall by the FunASR team at Alibaba Group.\n"
        "https://huggingface.co/FunAudioLLM/SenseVoiceSmall\n"
        "https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE\n"
    )
    if license_text:
        (directory / "MODEL_LICENSE").write_bytes(license_text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("keyboard", "tokenizer", "acoustic", "labels", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    branch = p.add_mutually_exclusive_group()
    branch.add_argument("--refiner", type=Path)
    branch.add_argument("--detector", type=Path, help="Use only the acoustic speech detector from a refiner.")
    projections = p.add_mutually_exclusive_group()
    projections.add_argument("--calibrated", type=Path, help="Per-row INT8 projections calibrated on training speech")
    projections.add_argument("--adapter", type=Path, nargs="+", help="Fold one update or average several before INT8 quantization")
    projections.add_argument("--duration-adapter", type=Path, help="Ramp in an acoustic update between 10 and 20 seconds")
    p.add_argument("--keyboard-adapter", type=Path, help="Merge a shared typing and speech update into the keyboard")
    p.add_argument("--frame-route", type=Path, help="Optional language gate for literal CTC decoding")
    p.add_argument("--speech-experts", type=Path, help="Frame-routed bilingual encoder updates")
    p.add_argument("--conversation-expert", type=Path, nargs=2, metavar=("PROBE", "CHECKPOINT"),
                   help="Apply the upper projections only when the training probe selects conversation")
    p.add_argument("--local-routing", action="store_true",
                   help="Scale the conversation expert using neighbouring acoustic frames")
    p.add_argument("--sustained-expert", type=Path, help="Use a separate upper projection for long monolingual speech")
    p.add_argument("--word-counts", type=Path, help="Pack English word counts from the speech training directory")
    p.add_argument("--short-review", action="store_true", help="Include a second prompt for short utterances")
    p.add_argument("--min-voice", type=float, default=.0001)
    p.add_argument("--model-license", type=Path)
    p.add_argument("--no-itn", action="store_true", help="Use the acoustic prompt for literal word sequences.")
    p.add_argument("--raw", action="store_true", help="Report the raw CTC path before voice rejection")
    p.add_argument("--bits", type=int, choices=(4, 8), default=8)
    opts = p.parse_args()
    if opts.short_review and not opts.frame_route:
        p.error("Choose --frame-route for short utterance review")
    if opts.frame_route and (opts.refiner or not opts.no_itn):
        p.error("Choose --no-itn and omit --refiner with --frame-route")
    if opts.detector and (opts.raw or not 0 < opts.min_voice < 1):
        p.error("Choose a voice threshold between zero and one and omit --raw with --detector")
    export(opts)
