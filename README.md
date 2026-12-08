# songyan-lm

[中文](README.zh-CN.md)

On-device Chinese/English language model (`.sylm`), character n-gram grammar model (`.sygr`), C++ `mmap` runtimes, `librime` plugin, and training scripts for [Songyan IME](https://github.com/Suzukaa-a/songyan-android) ([iOS](https://github.com/Suzukaa-a/songyan-ios)).

- **Prebuilt models**: [huggingface.co/Suzukaa-a/songyan-lm](https://huggingface.co/Suzukaa-a/songyan-lm)

## Layout

- `runtime/` — standalone C++17/20 `mmap` runtimes (`sylm_engine.cc`, `sygr_engine.cc`) and tests
- `rime-plugin/` — `librime` plugin (`songyan_lm_filter`, `songyan_lm_predictor`, `songyan_lm_predict_translator`, `songyan_grammar`)
- `src/songyan_lm/` — training, export, and `.sygr` build scripts
- `eval/` — IME evaluation benchmarks

## Rime integration

1. Clone or symlink this repo into `librime/plugins/songyan-lm` and build `librime`.
2. Download models from [huggingface.co/Suzukaa-a/songyan-lm](https://huggingface.co/Suzukaa-a/songyan-lm) into your Rime user data directory.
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

## Building runtime tests

```bash
cmake -B runtime/build -S runtime -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build -j
./runtime/build/test_runtime path/to/songyan_lm_30m_q4.sylm
./runtime/build/test_grammar path/to/songyan_gram_12m.sygr
```

## Plugin tests with real librime

`rime-plugin/tests/e2e/` drives a real librime with the plugin linked in (reranking, privacy pass-through, typo repair). Run it from the plugin directory, with a librime build and a `.sylm` model:

```bash
cmake -S rime-plugin -B build/rime-plugin -DCMAKE_BUILD_TYPE=Release \
  -DSONGYAN_LM_LIBRIME_PREFIX=<librime prefix or songyan-ios engine dir> \
  -DSONGYAN_LM_TEST_MODEL=path/to/songyan_lm_30m_q4.sylm
cmake --build build/rime-plugin -j
ctest --test-dir build/rime-plugin --output-on-failure
```

`SONGYAN_LM_LIBRIME_PREFIX` is an install prefix (`include/rime_api.h`, `lib/lib{rime,glog,leveldb,marisa,opencc,yaml-cpp}`) or a songyan-ios `.local/engine` tree. The plugin also needs librime's source headers and Boost; set `SONGYAN_LM_LIBRIME_SOURCE`, `SONGYAN_LM_LIBRIME_GEN_DIR` (holds `rime/build_config.h`) and `SONGYAN_LM_BOOST_ROOT` if they are not found automatically. Without the prefix or the model, the `e2e_*` tests are reported as skipped. The runtime tests use `-DSONGYAN_LM_TEST_MODEL` / `-DSONGYAN_LM_TEST_GRAMMAR` the same way (`cmake -S runtime -B runtime/build`, then `ctest --test-dir runtime/build`).

## Typo benchmark

Replays `eval/typo_benchmark_v1.json` through librime and the plugin in three touch modes (none, full, holes) and prints accuracy and latency tables:

```bash
python3 scripts/run_e2e_benchmark.py --librime-prefix <prefix> \
  --model path/to/songyan_lm_30m_q4.sylm --grammar path/to/songyan_gram_12m.sygr \
  --scheme-zip path/to/songyan-pinyin.zip [--baseline <git-ref>]
```

Work files go to `.scratch/e2e_benchmark/`. `--baseline` builds a second harness from that git ref for a before/after comparison. `scripts/eval_typo_benchmark.py` is a separate, Python-side comparison of several correction strategies that needs Squirrel's librime.

## License

Both the source code in this repository and the prebuilt model weights published on Hugging Face (`Suzukaa-a/songyan-lm`) are licensed under GNU General Public License v3.0 (`GPL-3.0-only`). See [LICENSE](LICENSE).
