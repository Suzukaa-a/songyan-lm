#!/usr/bin/env python3
"""Compare unaided English acoustic references on the same unsegmented inputs.

Usage: python scripts/compare_english_acoustics.py --parakeet DIR --parliament DIR --golden DIR \
    [--fastconformer MODEL.nemo] [--books DIR]
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import tarfile

import torch

from songyan_omni.data_utils import compute_normalized_mer, tokenize_for_mer
from songyan_omni.golden import load_clips
from validate_parliament_speech import examples, report


def conformer_layout(enc, target):
    target.num_mel_bins = enc["feat_in"]
    target.hidden_size = enc["d_model"]
    target.num_hidden_layers = enc["n_layers"]
    target.intermediate_size = enc["ff_expansion_factor"]*target.hidden_size
    target.num_attention_heads = target.num_key_value_heads = enc["n_heads"]
    target.conv_kernel_size = enc["conv_kernel_size"]
    target.scale_input = enc["xscaling"]
    target.subsampling_conv_channels = enc["subsampling_conv_channels"]
    return {
        "pre_encode.conv.": "subsampling.layers.", "pre_encode.out.": "subsampling.linear.",
        "conv.batch_norm.": "conv.norm.", "self_attn.pos_bias_": "self_attn.bias_",
        "self_attn.linear_out.": "self_attn.o_proj.", "self_attn.linear_pos.": "self_attn.relative_k_proj.",
        "self_attn.linear_q.": "self_attn.q_proj.", "self_attn.linear_v.": "self_attn.v_proj.",
        "self_attn.linear_k.": "self_attn.k_proj.",
    }


class CanaryEnglish:
    """Compare the upstream Canary 180M readout without a NeMo runtime or a text prompt."""

    def __init__(self, path, processor):
        import sentencepiece as spm
        import yaml
        from transformers import AutoConfig, CanaryConfig, CanaryForConditionalGeneration, ParakeetFeatureExtractor

        with tarfile.open(path) as pack:
            cfg = yaml.safe_load(pack.extractfile("./model_config.yaml"))
            raw = torch.load(pack.extractfile("./model_weights.ckpt"), map_location="cpu", weights_only=True)
            vocab = []
            for lang in cfg["tokenizer"]["langs"].values():
                file = "./"+lang["model_path"].removeprefix("nemo:")
                sp = spm.SentencePieceProcessor(model_proto=pack.extractfile(file).read())
                vocab.append(sp)
        if cfg["prompt_format"] != "canary2" or list(cfg["tokenizer"]["langs"])[:2] != ["spl_tokens", "en"]:
            raise ValueError("Expected the English-first Canary 180M tokenizer")
        self.offset = len(vocab[0])
        self.english = vocab[1]
        slot = cfg["prompt_defaults"][0]["slots"]
        symbols = ["<|startofcontext|>", "<|startoftranscript|>"]
        symbols.extend(slot[k] for k in ("emotion", "source_lang", "target_lang", "pnc", "itn", "timestamp", "diarize"))
        ids = [vocab[0].piece_to_id(s) for s in symbols]
        if any(i == vocab[0].unk_id() for i in ids) or slot["source_lang"] != slot["target_lang"] or slot["source_lang"] != "<|en|>":
            raise ValueError("Expected ordinary English transcription")
        self.prompt = torch.tensor([ids], device="cuda")
        fe = cfg["preprocessor"]
        self.extractor = ParakeetFeatureExtractor(feature_size=fe["features"], sampling_rate=fe["sample_rate"],
                                                 n_fft=fe["n_fft"], win_length=round(fe["sample_rate"]*fe["window_size"]),
                                                 hop_length=round(fe["sample_rate"]*fe["window_stride"]))
        self.extractor.mel_filters = raw["preprocessor.featurizer.fb"].squeeze(0)
        enc = AutoConfig.from_pretrained(processor, local_files_only=True).encoder_config
        names = conformer_layout(cfg["encoder"], enc)
        tr = cfg["transf_decoder"]["config_dict"]
        size = cfg["head"]["num_classes"]
        heads = tr["num_attention_heads"]
        config = CanaryConfig(encoder_config=enc, vocab_size=size, decoder_start_token_id=ids[0],
                              decoder_config=dict(vocab_size=size, num_hidden_layers=tr["num_layers"],
                                                  hidden_size=tr["hidden_size"], intermediate_size=tr["inner_size"],
                                                  hidden_act=tr["hidden_act"], num_attention_heads=heads,
                                                  num_key_value_heads=heads, head_dim=tr["hidden_size"]//heads))
        model = CanaryForConditionalGeneration(config)
        names.update({
            "transf_decoder._embedding.token_embedding.": "model.decoder.embed_tokens.",
            "transf_decoder._embedding.layer_norm.": "model.decoder.embedding_layernorm.",
            "transf_decoder._decoder.final_layer_norm.": "model.decoder.norm.",
            "transf_decoder._decoder.layers.": "model.decoder.layers.",
            "layer_norm_1.": "input_layernorm.", "layer_norm_2.": "post_attention_layernorm.",
            "layer_norm_3.": "final_layernorm.", "first_sub_layer.": "self_attn.",
            "second_sub_layer.": "encoder_attn.", "third_sub_layer.dense_in.": "mlp.fc1.",
            "third_sub_layer.dense_out.": "mlp.fc2.", "query_net.": "q_proj.",
            "key_net.": "k_proj.", "value_net.": "v_proj.", "out_projection.": "o_proj.",
            "log_softmax.mlp.layer0.": "proj_out.",
        })
        # This NeMo release uses a 512-to-1024 projection absent from the larger HF model.
        projection = torch.nn.Linear(enc.hidden_size, tr["hidden_size"])
        projection.load_state_dict({k: raw.pop("encoder_decoder_proj."+k) for k in ("weight", "bias")})
        self.projection = projection.cuda().eval()
        table = raw.pop("transf_decoder._embedding.position_embedding.pos_enc")
        model.model.decoder.pos_emb.positional_embedding.copy_(table*(tr["hidden_size"]**.5))
        state = {}
        for key, tensor in raw.items():
            if key.startswith("preprocessor."):
                continue
            if key.startswith("encoder."):
                key = "model."+key
            for src, dst in names.items():
                key = key.replace(src, dst)
            state[key] = tensor
        model.load_state_dict(state, strict=True)
        self.model = model.cuda().eval()
        count = sum(p.numel() for m in (self.model, self.projection) for p in m.parameters())
        print("Canary reference", count, "prompt", ids, "trainable", False, flush=True)

    @torch.inference_mode()
    def __call__(self, waves):
        features = self.extractor(waves, sampling_rate=16000, padding=True, return_attention_mask=True,
                                  return_tensors="pt").to("cuda")
        z = self.model.model.encoder(**features, output_attention_mask=True)
        z.last_hidden_state = self.projection(z.last_hidden_state)
        prefix = self.prompt.expand(len(waves), -1).contiguous()
        cap = min(1024-prefix.size(1), z.last_hidden_state.size(1)+50)
        outputs = self.model.generate(encoder_outputs=z, decoder_input_ids=prefix,
                                      max_new_tokens=cap, num_beams=1, do_sample=False)
        for row in outputs[:, prefix.size(1):].tolist():
            tokens = [i-self.offset for i in row if self.offset <= i < self.offset+len(self.english)]
            yield self.english.decode(tokens).strip()


def compact_weights(path, config, *, durations=False):
    """Read the original NeMo FastConformer file without extracting executable code."""
    import yaml
    from transformers import ParakeetForCTC

    with tarfile.open(path) as pack:
        cfg = yaml.safe_load(pack.extractfile("./model_config.yaml"))
        raw = torch.load(pack.extractfile("./model_weights.ckpt"), map_location="cpu", weights_only=True)
    target = config.encoder_config
    names = conformer_layout(cfg["encoder"], target)
    names["decoder.decoder_layers.0."] = "ctc_head."
    hybrid = "aux_ctc" in cfg
    words = (cfg["aux_ctc"] if hybrid else cfg)["decoder"]["vocabulary"]
    if durations:
        from transformers import ParakeetForTDT, ParakeetTDTConfig

        decoder = cfg["decoder"]["prednet"]
        transducer = ParakeetTDTConfig(
            encoder_config=target, vocab_size=len(words)+1,
            blank_token_id=len(words), pad_token_id=len(words), decoder_start_token_id=len(words),
            num_decoder_layers=decoder["pred_rnn_layers"], decoder_hidden_size=decoder["pred_hidden"],
            hidden_act=cfg["joint"]["jointnet"]["activation"], durations=cfg["decoding"]["durations"],
            max_symbols_per_step=cfg["decoding"]["greedy"]["max_symbols"])
        model = ParakeetForTDT(transducer)
        names.update({"decoder.prediction.embed.": "decoder.embedding.",
                      "decoder.prediction.dec_rnn.lstm.": "decoder.lstm.",
                      "joint.pred.": "decoder.decoder_projector.", "joint.enc.": "encoder_projector.",
                      "joint.joint_net.2.": "joint.head."})
    else:
        model = ParakeetForCTC(config)
    state = {}
    for key, tensor in raw.items():
        if key.startswith("preprocessor.") or (durations and key.startswith("ctc_decoder.")):
            continue
        if hybrid and not durations:
            if key.startswith(("joint.", "decoder.")):
                continue
            key = key.removeprefix("ctc_")
        for src, dest in names.items():
            key = key.replace(src, dest)
        state[key] = tensor
    model.load_state_dict(state, strict=True)
    return model, words


def load(parakeet, fastconformer=None, *, durations=False):
    from transformers import AutoConfig, AutoProcessor, ParakeetForCTC

    proc = AutoProcessor.from_pretrained(parakeet, local_files_only=True, trust_remote_code=False)
    if fastconformer:
        model, words = compact_weights(fastconformer, AutoConfig.from_pretrained(parakeet, local_files_only=True),
                                       durations=durations)
    else:
        model = ParakeetForCTC.from_pretrained(parakeet, local_files_only=True, dtype=torch.float32)
        words = proc.tokenizer.convert_ids_to_tokens(list(range(model.config.vocab_size-1)))
    print("English reference", sum(p.numel() for p in model.parameters()), "units", len(words), flush=True)
    return model.cuda().eval(), proc.feature_extractor, words


@torch.inference_mode()
def decode(bundle, waves):
    model, prep, words = bundle
    features = prep(waves, sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors="pt")
    features = features.to(model.device)
    if hasattr(model, "joint"):
        steps = model.generate(**features, return_dict_in_generate=True)
        for seq in steps.sequences.tolist():
            yield "".join(words[i] for i in seq if i != model.config.blank_token_id).replace("▁", " ").strip()
        return
    out = model.encoder(**features, output_attention_mask=True)
    ids = model.ctc_head(out.last_hidden_state).argmax(-1).cpu()
    lengths = out.attention_mask.sum(-1).tolist()
    for row, size in zip(ids, lengths, strict=True):
        pieces = [words[i] for i in row[:size].unique_consecutive().tolist() if i != model.config.pad_token_id]
        yield "".join(pieces).replace("▁", " ").strip()


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12)
    if args.canary:
        transcribe = CanaryEnglish(args.canary, args.parakeet)
    else:
        bundle = load(args.parakeet, args.fastconformer, durations=args.durations)

        def transcribe(waves):
            return decode(bundle, waves)

    stats = defaultdict(list)
    cases = []
    if args.golden:
        cases.extend((c.load(), c.text, "en", c.split) for c in load_clips(args.golden)
                     if c.split in ("contextasr_en", "ascend_en"))
    if args.narration:
        from validate_shared_speech import narration
        cases.extend(row for row in narration(args.narration) if row[2] == "en")
    if args.books:
        from validate_source_speech import readings
        cases.extend(item for item, _ in readings(args.books))
    items = sorted(examples(args.parliament), key=lambda x: -len(x[0][0]))
    cases.sort(key=lambda item: -len(item[0]))
    cases.extend(item for item, _ in items)
    rows = []
    for i in range(0, len(cases), args.batch):
        batch = cases[i:i+args.batch]
        results = list(transcribe([v[0] for v in batch]))
        if not i:
            print("Independent first batch", len(batch), "nonempty", sum(bool(x) for x in results), flush=True)
        for (wave, text, _, key), hyp in zip(batch, results, strict=True):
            mer = 100*compute_normalized_mer(text, hyp, lang="en")
            stats[key].append(mer)
            if key == "parliament":
                count = len(tokenize_for_mer(text, lang="en"))
                rows.append(dict(uid=items[len(rows)][1], count=count, samples=len(wave), mer=mer))
    print("English independent", {k: (len(v), round(sum(v)/len(v), 3)) for k, v in stats.items()}, flush=True)
    report(rows, "mer")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("parakeet", "parliament"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--golden", type=Path)
    p.add_argument("--narration", type=Path)
    model = p.add_mutually_exclusive_group()
    model.add_argument("--fastconformer", type=Path)
    model.add_argument("--canary", type=Path, help="Original canary-180m-flash.nemo archive")
    p.add_argument("--durations", action="store_true", help="Use a hybrid checkpoint’s duration decoder")
    p.add_argument("--books", type=Path)
    p.add_argument("--batch", type=int, default=12)
    run(p.parse_args())

