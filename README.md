<div align="center">

# songyan-lm

**On-device dictation, Chinese/English language models (`.sylm`), grammar models (`.sygr`), C++ `mmap` runtimes, and a `librime` plugin.**

[![Models on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Suzukaa--a%2Fsongyan--lm-yellow)](https://huggingface.co/Suzukaa-a/songyan-lm)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

English · [简体中文](README.zh-CN.md)

<br>

<img src=".github/screenshots/demo.png" width="820" alt="SongyanLM live demo — whole-sentence reranking for hotwords, niche tech terms, and literary phrases">

</div>

Powers whole-sentence reranking, broken-keystroke typo repair, and next-word prediction in [Songyan for Android](https://github.com/Suzukaa-a/songyan-android), [Songyan for iOS](https://github.com/Suzukaa-a/songyan-ios), and desktop `librime`.

## Highlights

- **Offline dictation** shows a live draft and offers word alternatives after release. Long utterances finish faster on ARM64.
- **Zero-dependency C++17/20 `mmap` runtimes:** Single-file engines (`sylm_engine.cc`, `sygr_engine.cc`) with read-only `mmap`, ARM64 NEON / i8mm acceleration, prefix KV-cache sharing across candidates, and fast memory trim for mobile keyboard extensions.
- **Whole-sentence reranking & post-commit prediction:** Joint `.sygr` character n-gram scoring (including CJK Ext-A/B & unified Mandarin/Cantonese overlay support) + `.sylm` causal GQA Transformer reranking, KV-cached surgical Tier-3 completion, and chained next-word prediction.
- **Noisy-channel typo repair (with or without `.sylm`):** Combines Gaussian touch-coordinate probabilities with syllable/phonetic repair (broken syllables, double-taps, omissions, `-ian`/`-ain` transpositions, `t`/`y` slips) across Full Pinyin and Xiaohe / Ziranma / Microsoft Double Pinyin — keeping exact matches intact and never hijacking accurate input.
- **Engine-side privacy:** Controlled via `RimeSetProperty` (`songyan_lm.enabled`), bypassing inference and clearing cached context immediately in password and private fields.

## Repository Layout

- `runtime/` — C++ typing and grammar engines (`sylm_engine.cc`, `sygr_engine.cc`), the [dictation API](runtime/include/songyan_dictation.h) in `songyan_speech`, and tests
- `rime-plugin/` — `librime` plugin (`songyan_lm_filter`, `songyan_lm_predictor`, `songyan_lm_predict_translator`, `songyan_grammar`) and real-`librime` E2E tests
- `src/songyan_lm/` — training, export, and `.sygr` build scripts
- `eval/` — IME evaluation benchmarks (`typo_benchmark_v1.json`)
- `scripts/` — end-to-end harness runner (`run_e2e_benchmark.py`) and evaluation utilities

## RIME Integration

1. Clone or symlink this repo into `librime/plugins/songyan-lm` and build `librime`.
2. Download prebuilt models from [huggingface.co/Suzukaa-a/songyan-lm](https://huggingface.co/Suzukaa-a/songyan-lm) into your RIME user data directory.
3. Patch `<schema>.custom.yaml`:

```yaml
patch:
  engine/processors/@before 0: songyan_lm_predictor
  engine/translators/@before 0: songyan_lm_predict_translator
  engine/filters/@after last: songyan_lm_filter
  songyan_lm/model: songyan_lm_30m_q4.sylm
  songyan_lm/prediction: true
  songyan_lm/tier3: true
  songyan_lm/tier3_on_demand: true   # mobile: pause trigger; false = desktop sync with margin gate
  songyan_grammar/model: songyan_gram_12m.sygr
  translator/max_homophones: 8
  # Optional per-schema edge penalties (in [-30, 0], independent of each other):
  # songyan_grammar/edge_penalty: -8.0            # applies only when a .sygr model is active
  # songyan_grammar/no_model_edge_penalty: -5.0   # applies only when no grammar model is loaded (default: -13.8155)
```

Frontends can pass cursor context, privacy flags, and on-demand Tier-3 triggers via `RimeSetProperty`:

- `songyan_lm.context`: UTF-8 text before cursor
- `songyan_lm.enabled`: `"1"` or `"0"` (disables and clears cache in password/private fields)
- `songyan_lm.prediction`: `"1"` or `"0"`
- `songyan_lm.tier3_trigger`: `"1"` after a short typing pause (~100 ms) when `songyan_lm/tier3_on_demand: true`

## Building & Testing

### Runtime tests

```bash
cmake -B runtime/build -S runtime -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build -j
ctest --test-dir runtime/build --output-on-failure
./runtime/build/test_runtime path/to/songyan_lm_30m_q4.sylm
./runtime/build/test_grammar path/to/songyan_gram_12m.sygr
./runtime/build/test_mobile --review path/to/mandarin.syad path/to/voice.syav < mono-16k-s16le.pcm
```

### Plugin E2E tests (real `librime`)

`rime-plugin/tests/e2e/` drives a real `librime` instance with the plugin linked in (reranking, privacy pass-through, typo repair):

```bash
cmake -S rime-plugin -B build/rime-plugin -DCMAKE_BUILD_TYPE=Release \
  -DSONGYAN_LM_LIBRIME_PREFIX=<librime prefix or songyan-ios engine dir> \
  -DSONGYAN_LM_TEST_MODEL=path/to/songyan_lm_30m_q4.sylm
cmake --build build/rime-plugin -j
ctest --test-dir build/rime-plugin --output-on-failure
```

`SONGYAN_LM_LIBRIME_PREFIX` can be an install prefix (`include/rime_api.h`, `lib/lib{rime,glog,leveldb,marisa,opencc,yaml-cpp}`) or a `songyan-ios` `.local/engine` tree. Set `SONGYAN_LM_LIBRIME_SOURCE`, `SONGYAN_LM_LIBRIME_GEN_DIR`, and `SONGYAN_LM_BOOST_ROOT` if not auto-detected.

### Python lint and tests

```bash
# Syntax and lint checks (matches CI python-lint)
python3 -m pip install ruff==0.17.6
find src scripts tests -name '*.py' -print0 | xargs -0 python3 -m py_compile
ruff check --select E9,F63,F7,F82 src scripts tests

# CPU unit tests (matches CI python-test)
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install -e ".[test]"
pytest
```

Tests that depend on gitignored `artifacts/v10/` files, CUDA, optional native runtimes, or `ffmpeg` skip automatically when absent and run automatically when present locally.

### Typo benchmark

Replays `eval/typo_benchmark_v1.json` through `librime` and the plugin in three touch modes (`none`, `full`, `holes`) and prints accuracy and latency tables:

```bash
python3 scripts/run_e2e_benchmark.py --librime-prefix <prefix> \
  --model path/to/songyan_lm_30m_q4.sylm --grammar path/to/songyan_gram_12m.sygr \
  --scheme-zip path/to/songyan-pinyin.zip [--baseline <git-ref>]
```

## Songyan Ecosystem

| Repository | Description |
| --- | --- |
| **songyan-lm** (this repo) | On-device `.sylm` language models, `.sygr` grammar models, C++ `mmap` runtimes & `librime` plugin |
| [songyan-android](https://github.com/Suzukaa-a/songyan-android) | Customizable RIME keyboard for Android |
| [songyan-ios](https://github.com/Suzukaa-a/songyan-ios) | Customizable RIME keyboard for iPhone and iPad |
| [songyan-pinyin](https://github.com/Suzukaa-a/songyan-pinyin) | Modern Simplified Chinese Pinyin & Double Pinyin RIME scheme, lexicon, Cantonese table & hotwords |
| [songyan-asr](https://github.com/Suzukaa-a/songyan-asr) | On-device cleanup, punctuation and number formatting for Songyan dictation |
| [songyan-themes](https://github.com/Suzukaa-a/songyan-themes) | Static web appearance editor ([open online](https://suzukaa-a.github.io/songyan-themes/)) shared by Android & iOS |

## License

Copyright © 2026 Suzukaa-a. Both the source code in this repository and the prebuilt model weights on Hugging Face (`Suzukaa-a/songyan-lm`) are licensed under [GPL-3.0-only](LICENSE).
