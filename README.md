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
  songyan_lm/model: songyan_lm_18m_q4.sylm
  songyan_lm/prediction: true
  songyan_grammar/model: songyan_gram_2m.sygr
```

Frontends can pass cursor context and privacy flags via `RimeSetProperty`:

- `songyan_lm.context`: UTF-8 text before cursor
- `songyan_lm.enabled`: `"1"` or `"0"` (disables and clears cache in password/private fields)
- `songyan_lm.prediction`: `"1"` or `"0"`

## Building runtime tests

```bash
cmake -B runtime/build -S runtime -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build -j
./runtime/build/test_runtime path/to/songyan_lm_18m_q4.sylm
./runtime/build/test_grammar path/to/songyan_gram_2m.sygr
```

## License

MIT. See [LICENSE](LICENSE).
